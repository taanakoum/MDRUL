"""One MDRUL fit on one role. Follows wp09.train.fit_and_forecast: same views, optimizer, stopping rule and order of
random draws, so an arm that changes nothing reproduces WP09's weights exactly (tests/test_training.py)."""
import copy
import hashlib
import math
import time
from collections import OrderedDict
from dataclasses import dataclass

import data.source  # noqa: F401
import numpy as np
import torch
from wp04.adapters import CoordinateScale
from wp05.observation import fit_map
from wp05.pilot import suites
from wp05.replay import View, training_view
from wp06.model import quantiles
from wp09 import train as wp09
from wp09.reference import fallback, prefix_reference

from data import endpoints
from data.batch import fit_assets, pack
from data.events import deliver
from models.fusion import Evidence
from models.mdrul import MDRUL, QUANTILES
from models.observation import fit_standard
from models.prognostics import fit_lifetime
from objectives.survival import EXACT
from training import robust, stages
from training.monitor import Monitor

NATURAL = View("physical")
LAG = 4  # passes between two readings of the same place on a Nonastreda tool (PLAN.md section 2)
WARN = wp09.WARN
FAR = 100  # standard deviations; clean data and correctly scaled damage stay below 15


@dataclass
class Example:
    """One training batch: inputs, then everything derived from labels."""
    batch: dict
    outcome: dict
    tail: dict
    exact: bool
    wear: torch.Tensor | None
    classes: torch.Tensor | None
    clean: dict | None = None      # the undamaged version of the same events
    damaged: torch.Tensor | None = None


class Fit:
    def __init__(self, arm, cohort, labels, roles, seed=0, ceilings=None, epochs=None, log=print, init=None):
        self.arm, self.cohort, self.roles, self.seed = arm, cohort, roles, seed
        self.fit_tools, self.monitor_tools = roles["fit"], roles["monitor"]
        train = set(self.fit_tools) | set(self.monitor_tools)
        if train & set(roles["predict"]):
            raise ValueError("fit or monitor tools overlap the prediction tools")
        self.labels = labels.only(sorted(train), cohort.events)  # labels of any other tool are dropped here
        self.rates = dict(wp09.P["learning_rates"])
        self.ceilings = dict(ceilings or wp09.P["phase_ceilings"])
        self.ceilings.setdefault("tune", self.ceilings["joint"])
        self.epochs, self.log, self.init = epochs, log, init
        self.device = wp09.run_device()
        self.history, self.warnings, self.model = {}, [], None
        self.kept, self.recent = {}, OrderedDict()
        self.digests = wp09.digest(cohort.fold["train"]), wp09.digest(self.fit_tools)

    def warn(self, message):
        self.warnings.append(message)
        self.log("WARNING " + message)

    # ---- inputs -------------------------------------------------------------------------------------------------
    def replay(self, u, view, sampler=None, train=False, events=None):
        events = self.cohort.events[u] if events is None else events
        if train:
            events = endpoints.before_end(events, self.labels.tails[u])
        return deliver(events, view, sampler)

    @staticmethod
    def key(trace):
        return tuple((p.event, p.time, tuple((k, r.key, id(r.payload)) for k, r in p.readings.items()), p.interaction)
                     for p in trace)

    def contexts(self, units, epoch=None):
        """Operating settings; one arm hides them for some tools and epochs (WP09's A1c)."""
        p = self.arm.condition_dropout if epoch is not None else 0.0
        return [wp09.UNKNOWN_CONTEXT if wp09.condition_hidden(self.seed, epoch, u, p) else self.cohort.context(u)
                for u in units]

    def batch(self, units, traces, keep=False, contexts=None):
        """Packing depends on the events only, so it is reused; settings are embedded again on every call."""
        key = tuple(units), tuple(map(self.key, traces))
        if key in self.kept:
            b = self.kept[key]
        elif key in self.recent:
            b = self.recent[key]
            self.recent.move_to_end(key)
        else:
            b = pack(traces, self.assets)
            if self.arm.architecture.reference:
                r = prefix_reference(traces)
                b["ref"] = {k: {q: torch.from_numpy(v) for q, v in r[k].items()} for k in ("x", "mask")}
                b["ref"]["status"] = torch.from_numpy(r["status"])
            if self.arm.architecture.location == "baseline":
                age = b["times"].numpy()
                b["location"] = torch.from_numpy(np.log(np.maximum(self.lifetime.remaining_quantile(0.5, age), 1.0) / 100))
            b = wp09.to_device(b, self.device)
            if keep:
                self.kept[key] = b
            else:
                self.recent[key] = b
                if len(self.recent) > 16:
                    self.recent.popitem(last=False)
        b = dict(b)
        c = self.conditions(self.contexts(units) if contexts is None else contexts)
        b["c_event"] = b["c_interval"] = c[:, None].expand(-1, b["times"].shape[1], -1)
        return b

    # ---- outcomes, joined after the inputs are built ------------------------------------------------------------
    def outcome(self, units, traces, b):
        rows = []
        for u, trace in zip(units, traces):
            r = endpoints.join(trace, self.labels.tails[u], self.labels.eligible)
            for i in np.flatnonzero(r["kind"] == EXACT):  # the released number itself, not a recomputed one
                r["exact"][i] = self.labels.eligible[trace[i].event]
            rows.append(r)
        return endpoints.stack(rows, b["times"].shape[1], self.device)

    def tail(self, units, traces):
        rows = [endpoints.tail(t, self.labels.tails[u]) for u, t in zip(units, traces)]
        return {k: torch.tensor([r[k] for r in rows], dtype=torch.long if k == "kind" else torch.float64,
                                device=self.device) for k in rows[0]}

    def gap(self, units, traces):
        return self.tail(units, traces)["gap"]

    def wear_target(self, traces, length):
        head = self.evidence.wear_head
        if head is None:
            return None
        out = torch.full((len(traces), length, len(head.center)), torch.nan)
        for i, trace in enumerate(traces):
            passes = {p.op: self.labels.wear.get(p.event, math.nan) for p in trace if p.query}
            for j, p in enumerate(trace):
                if p.query:
                    out[i, j, 0] = passes[p.op]
                    if out.shape[-1] == 2:
                        out[i, j, 1] = passes[p.op] - passes.get(p.op - LAG, math.nan)
        return out.to(self.device)

    def example(self, units, traces, clean=None, contexts=None):
        b = self.batch(units, traces, contexts=contexts)
        n = b["times"].shape[1]
        classes = None
        if self.arm.w("classes"):
            classes = torch.full((len(units), n), -1)
            for i, t in enumerate(traces):
                classes[i, : len(t)] = torch.tensor([self.labels.classes.get(p.event, -1) if p.query else -1 for p in t])
            classes = classes.to(self.device)
        x = Example(b, self.outcome(units, traces, b), self.tail(units, traces),
                    all(self.labels.tails[u][0] == EXACT for u in units), self.wear_target(traces, n), classes)
        if clean is not None:
            x.clean = self.batch(units, clean, contexts=contexts)
            x.damaged = robust.damaged_flags(traces, clean, n, self.device)
        return x

    def training_batches(self, epoch):
        order = list(np.random.default_rng([self.seed, epoch]).permutation(self.fit_tools))
        size = wp09.P["tools_per_update"]
        for i in range(0, len(order), size):
            units, traces, clean = order[i: i + size], [], []
            for u in units:
                if self.arm.damaged:
                    trace, plain = robust.draw(self, epoch, u)
                else:
                    trace = plain = self.replay(u, *training_view(self.seed, *self.digests, epoch, u), train=True)
                traces.append(trace)
                clean.append(plain)
            differs = any(a is not c for a, c in zip(traces, clean))
            yield units, self.example(units, traces, clean if differs else None, self.contexts(units, epoch))

    # ---- training -----------------------------------------------------------------------------------------------
    def run_stage(self, stage):
        fusing = stage == "fusion"
        trained = [self.evidence, self.conditions] if fusing else [self.model]
        if not fusing:
            self.model.zero_grad(set_to_none=True)
        groups = stages.modules(self, stage)
        steps = math.ceil(len(self.fit_tools) / wp09.P["tools_per_update"])
        opt, schedule = wp09.optimizer(groups, self.ceilings[stage] * steps)
        limit = self.ceilings[stage] if self.epochs is None else self.epochs[stage]
        best, saved, since, curve, scores, norms = math.inf, None, 0, [], [], []
        start = time.monotonic()
        for epoch in range(limit):
            for m in trained:
                m.train() if fusing else m.train(True, evidence=stage == "tune")
            values, sizes = [], []
            for units, x in self.training_batches(epoch):
                try:
                    loss = stages.fusion(self, x) if fusing else stages.state(self, x, stage)
                    values.append(wp09.update(opt, schedule, loss, [("all", [])], sizes))
                except (RuntimeError, ArithmeticError) as error:
                    raise RuntimeError(f"stage {stage}, epoch {epoch}, tools {units}: {error}") from error
            curve.append(float(np.mean(values)))
            norms.append(float(np.mean([s["total"] for s in sizes])))
            for m in trained:
                m.eval()
            if not math.isfinite(curve[-1]):
                raise ArithmeticError(f"non-finite training loss in stage {stage}, epoch {epoch}")
            stop = False
            if self.monitor_tools:
                scores.append(self.monitor.score(stage))
                if not math.isfinite(scores[-1]):
                    raise ArithmeticError(f"non-finite monitor score in stage {stage}, epoch {epoch}")
                if scores[-1] < best - 1e-12:
                    best, saved, since = scores[-1], [copy.deepcopy(m.state_dict()) for m in trained], 0
                else:
                    since += 1
                    stop = since >= wp09.P["patience"]
            if epoch % 10 == 0 or stop or epoch == limit - 1:
                self.log(f"{stage} {epoch + 1}/{limit}: train {curve[-1]:.4f}"
                         + (f", monitor {scores[-1]:.4f} (best {best:.4f})" if scores else "") + f", grad {norms[-1]:.3g}")
            if stop:
                break
        if self.monitor_tools:
            for m, state in zip(trained, saved, strict=True):
                m.load_state_dict(state)
        done = int(np.argmin(scores)) + 1 if scores else limit
        self.history[stage] = dict(best_epoch=done, epochs_run=len(curve), curve=curve, monitor=scores, grad_norm=norms,
                                   wall_s=time.monotonic() - start)
        if scores and done == limit:
            self.warn(f"{stage}: still improving at the {limit}-epoch ceiling")
        if scores and best > 0 and scores[-1] > best * (1 + WARN["overfit_rise"]):
            self.warn(f"{stage}: monitor rose {scores[-1] / best - 1:.0%} after its best epoch {done}")

    def prepare(self):
        """Everything fitted before training: fallbacks, scales, start values. Uses fit tools only."""
        torch.manual_seed(self.seed)
        tails = {u: self.labels.tails[u] for u in self.fit_tools}
        exact = all(t[0] == EXACT for t in tails.values())
        self.lifetime = fit_lifetime(list(tails.values()))
        life = float(np.mean([t[1] for t in tails.values()])) if exact else \
            100 * math.exp(self.lifetime.mu + self.lifetime.sigma**2 / 2)  # censored records have no mean of their own
        self.assets = fit_assets(self.cohort.series, self.fit_tools, life)
        self.conditions = wp09.device_conditions([self.cohort.context(u) for u in self.fit_tools]).to(self.device)
        self.evidence = Evidence(self.arm.architecture, self.typical_gap()).to(self.device)
        natural = {u: self.replay(u, NATURAL, train=True) for u in self.fit_tools}
        with torch.no_grad():
            self.evidence.fit_scales({u: self.batch([u], [t]) for u, t in natural.items()}, self.fit_tools)
        if self.arm.architecture.reference:
            self.evidence.adapters.set_fallback(fallback(natural))
        if self.init is not None:  # pretrained adapters of the same role; scales stay those of this fit
            self.init(self)
        if self.evidence.wear_head is not None:
            self.evidence.wear_head.fit({u: self.wear_target([t], len(t))[0].cpu() for u, t in natural.items()})
        if exact:  # as WP09: over every eligible query, before the endpoint filter
            logs = [np.mean([np.log(self.labels.eligible[e] / 100) for e in self.cohort.series[u].ids
                             if e in self.labels.eligible]) for u in self.fit_tools]
            self.start = float(np.mean(logs))
        else:
            self.start = endpoints.mean_log_life({u: endpoints.join(t, tails[u], self.labels.eligible)
                                                  for u, t in natural.items()})
        if self.arm.architecture.location == "baseline":
            self.start = 0.0  # the heads predict a change relative to the age-only forecast
        self.evidence.direct[-1].bias.data[0] = self.start
        self.monitor = Monitor(self, self.monitor_tools)

    def typical_gap(self):
        gaps = np.concatenate([np.diff(self.cohort.series[u].tau) for u in self.fit_tools])
        return float(np.median(gaps[gaps > 0]))

    @torch.no_grad()
    def fit_observation(self):
        groups = {}
        for u in self.fit_tools:
            seen, groups[u] = {}, {}
            for name, view in suites():
                trace = self.replay(u, view, train=True)
                key = self.key(trace)
                if key not in seen:
                    b = self.batch([u], [trace])
                    o = self.evidence(b, b["c_event"])
                    seen[key] = o["h" if self.arm.architecture.observation == "pca" else "observation"][o["active"]]
                groups[u][name] = seen[key]
        if self.arm.architecture.observation == "pca":
            return fit_map(groups, self.fit_tools)
        return fit_standard(groups, self.fit_tools)

    def train(self):
        """Trains all stages and warns when a scaled input was far outside the range of the clean training data (D-027)."""
        def note(name):
            def hook(module, args, out):
                if out.numel():
                    largest[name] = max(largest.get(name, 0.0), float(out.detach().abs().max()))
            return hook
        largest = {}
        hooks = []
        self.prepare()
        try:
            hooks = [m.register_forward_hook(note(n)) for n, m in self.evidence.named_modules() if isinstance(m, CoordinateScale)]
            model = self.train_stages()
        finally:
            for h in hooks:
                h.remove()
        self.largest_input = largest
        for n, v in largest.items():
            if v > FAR:
                self.warn(f"input {n} reached {v:.0f} standard deviations")
        return model

    def train_stages(self):
        self.run_stage("fusion")
        self.evidence.eval()
        self.conditions.eval()
        observation = self.fit_observation()
        self.conditions.requires_grad_(False)
        self.evidence.requires_grad_(False)
        self.model = MDRUL(self.arm.architecture, self.evidence, observation, self.assets.life_s).to(self.device)
        for head in self.model.experts.heads:
            head.bias.data[0] = self.start
        for stage in self.arm.stages[1:]:
            before = self.spread() if stage == "tune" else None
            self.run_stage(stage)
            if before is not None and self.spread() < 0.5 * before:
                raise ArithmeticError("the observation lost more than half of its effective rank during fine-tuning")
        self.evidence.requires_grad_(False)
        self.model.eval()
        return self.model

    @torch.no_grad()
    def spread(self):
        """Effective rank of the observation on the fit tools' natural views."""
        z = []
        for u in self.fit_tools:
            e = self.model.encode(self.batch([u], [self.replay(u, NATURAL, train=True)]))
            z.append(e["z"][e["evidence"]["active"]])
        z = torch.cat(z)
        v = torch.linalg.eigvalsh(torch.cov(z.T)).clamp_min(0)
        return float(v.sum() ** 2 / v.square().sum().clamp_min(1e-30))

    # ---- forecasts ---------------------------------------------------------------------------------------------
    @torch.no_grad()
    def forecast(self, u, view):
        trace = self.replay(u, view)
        o = self.model(self.batch([u], [trace]))
        i = [j for j, p in enumerate(trace) if p.query]
        q = quantiles(o["filtered"].log_gamma[0, i], o["mu"][0, i], o["sd"][0, i], QUANTILES)
        ev = o["evidence"]
        row = lambda x: x[0, i].double().cpu().numpy().round(10).tolist()  # noqa: E731
        full = lambda x: x[0, i].double().cpu().tolist()  # noqa: E731
        out = dict(events=[trace[j].event for j in i], tau_s=[float(trace[j].time) for j in i], mean=full(o["mean"]),
                   passage=full(o["passage_mean"]), lo=q[:, 0].tolist(), q10=q[:, 1].tolist(), median=q[:, 2].tolist(),
                   hi=q[:, 3].tolist(), realized=["".join(trace[j].readings) for j in i], gamma=full(o["gamma"]),
                   mu=full(o["mu"]), sd=full(o["sd"]), within=full(o["within"]), between=full(o["between"]),
                   stage=row(o["D"]), share=row(ev.get("share", ev["weights"])), trust=row(ev.get("trust", ev["reliability"])))
        for name in ("wear", "used"):
            if name in o:
                out[name] = row(o[name])
        if "eligible" in ev:
            out["interacts"] = ev["eligible"][0, i].tolist()
        wp09.check_forecast(out, f"tool {u} view {view}")
        return out

    def predict(self, large):
        """Forecasts of the prediction tools under 16 (inner) or 88 (refit) views. No label is read."""
        views = dict(suites(large=large))
        views.setdefault("physical/natural", NATURAL)
        return {u: {name: self.forecast(u, v) for name, v in views.items()} for u in self.roles["predict"]}

    def weights_sha256(self):
        parts = [v.cpu().numpy().tobytes() for v in self.model.state_dict().values() if torch.is_tensor(v)]
        return hashlib.sha256(b"".join(parts)).hexdigest()

    @torch.no_grad()
    def diagnostics(self):
        """State use, interaction and fit-tool error on natural views. Reads labels of fit and monitor tools only."""
        out = {}
        for u in self.fit_tools + self.monitor_tools:
            trace = self.replay(u, NATURAL, train=True)
            b = self.batch([u], [trace])
            o = self.model(b)
            y = self.outcome([u], [trace], b)
            keep = b["query"] & (y["kind"] == EXACT)
            ev = o["evidence"]
            out[u] = dict(mae_s=float((o["mean"][keep] - y["exact"][keep]).abs().mean()) if keep.any() else None,
                          occupancy=o["D"][0].mean(0).tolist(), interactions=int((b["interaction"] & ev["active"]).sum()),
                          eligible=int(ev["eligible"].sum()) if "eligible" in ev else None, fresh=ev["fresh"][0].sum(0).tolist())
            if self.evidence.wear_head is not None:
                w = self.wear_target([trace], len(trace))[..., 0]
                known = w.isfinite()
                out[u]["wear_mae_um"] = float((o["wear"][..., 0][known] - w[known]).abs().mean()) if known.any() else None
        params = {n: sum(p.numel() for p in m.parameters()) for n, m in (("all", self.model), ("evidence", self.evidence),
                                                                        ("hmm", self.model.hmm), ("experts", self.model.experts))}
        return dict(tools=out, observation_effective_rank=self.spread(), parameters=params, largest_input=getattr(self, "largest_input", None))
