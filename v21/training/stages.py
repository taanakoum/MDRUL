"""Stages P0 and P4 to P9 of one arm in one role (handbook 10.3, 10.4).

A `Course` trains one network. Parts that are frozen in a stage are computed once per item and reused. No stage reads
anything about a tool outside the role's labels, and the log holds no error of a tool that is not a monitor tool."""
import contextlib
import copy
import math
from dataclasses import dataclass, fields, replace

import numpy as np
import torch

from v21.data import streams
from v21.models import joint_filter, prognosis
from v21.models.network import Design, Network
from v21.models.phase_generator import FLOOR, PhaseGenerator, inverse_softplus
from v21.models.root_attention import diversity
from v21.models.speed_grid import SpeedGrid
from v21.objectives import supervised as loss
from v21.objectives import treatments
from v21.training import crossfit, gradient_audit, loop, pretrain, store, targets
from v21.training.pretrain import Plan
from v21.training.replays import collate, monitor_views

DOMINANT = 0.98  # largest share of passes one state may hold at the end of P5b
CEILING = dict(P4=50, P5a=40, P5b=60, P6=35, P7=50, P8a=25, P8b=25, P9a=15, P9b=15, PA=25, P6w=40)
ORDER = ("P1", "P2", "P3", "P4", "P5a", "P5b", "P6", "P7", "P8a", "P8b", "P9a", "P9b", "PA", "P6w")  # the place gives each stage its random numbers
ADAPT, READ = ("adapters.", "factors."), ("operating.", "bypass.", "chip_numbers.", "gates.integrity", "gates.fast", "gates.age", "attention.")
HEADS = ("experts.", "tilt.", "free_gate.")
WEAR = ("progression.", "state_wear.", "classes.")
CLEAN_SHARE, RAMP_SHARE = 0.10, 0.40  # P4: undamaged only, then a rise to half of the weight on altered replays


@dataclass(frozen=True)
class Weights:
    """Handbook 10.4. Terms that belong to registered comparisons start at zero."""
    progression: float = 0.3
    integrity: float = 0.1
    robust: float = 0.05
    diversity: float = 0.01
    unimodal: float = 0.1
    factors: float = 0.05
    risk: float = 0.2
    tilt: float = 0.01
    revision: float = 0.1
    correction: float = 0.001
    classes: float = 0.1
    state_wear: float = 0.05
    order: float = 0.01
    sequence: float = 0.1
    wider: float = 0.0          # 0.05: lost evidence should not narrow the forecast (6.11)
    late_factors: float = 0.0   # 0.05: L_fact also in P9 (6.11)
    clock: float = 0.0          # 0.02 (9.2)
    monotone: float = 0.0       # 0.02 (9.2)
    late: float = 0.0           # 0.05: overprediction in the last 600 s (9.3)
    brier: float = 0.0          # five-minute Brier score (9.3)
    huber: float = 0.0          # Huber on seconds, the point objective (10.4)
    agreement: float = 0.0      # 0.01: towards the structural forecast (8.10)
    moments: float = 0.0        # 0.1: conditional moments of revisions (9.7)


@dataclass(frozen=True)
class Training:
    pretrain: Plan = Plan()
    weights: Weights = Weights()
    stages: tuple = ORDER[3:]
    revision: str = "withheld"   # withheld; transport: also the retrospective survival term, whose mask 9.7 leaves empty here
    justified: str = "value"     # what excuses a revision: "value", "value_max" (strongest source), "override" (or a large change), "change"
    altered: bool = True         # half of the training weight on altered replays
    select: str = "nll"          # "mae": the raw-MAE selection control
    adapters: str = "gradual"    # "frozen": adapters stay as P3 left them (R9)
    scorer: str = "snapshot"     # "student": usefulness from the features of the network in training (10.5)
    likelihood: str = "composite"  # "exact": the state model's likelihood without division by the number of events (7.6)
    redundant: str = "wording"   # "mild": a mildly damaged capture should not change the forecast either (6.6)
    order: str = "levels"        # "events": rising wear with rising state is asked of every prediction (7.7)
    gains: str = "robust"        # "mean": squared error on untrimmed gains (6.11)
    combine: str = "sum"         # "project": PCGrad on the task gradients of P9 (10.4)
    state_start: str = "age"     # "shuffled": emission means start without the age link (10.4)
    teacher: str = "full"        # how P8a's improvements are estimated: this architecture, or a compact one ("light")


def state_parts(net):
    """The state model's parameters; settings have an effect only where the release measures one (V21-D3)."""
    return ("generator.alpha", "grid.", "emission.", *(("generator.beta",) if net.design.controls == "regime" else ()))


def plain(terms, name):
    return {f"{name}_{k}": None if v is None else float(v) for k, v in terms.items()}


@contextlib.contextmanager
def resting(net):
    """Evaluation mode without gradients; every module's mode comes back afterwards."""
    was = {m: m.training for m in net.modules()}
    net.eval()
    try:
        with torch.no_grad():
            yield
    finally:
        for m, on in was.items():
            m.training = on


class Homogeneous(torch.nn.Module):
    """Four single-phase states and one speed, reading the network's own emission model: the start of P5b."""
    state, summary, moves = Network.state, Network.summary, Network.moves

    def __init__(self, net):
        super().__init__()
        self.generator = PhaseGenerator(net.facts["life_s"], (1, 1, 1, 1), proportional=net.design.proportional)
        self.grid, self.emission, self.design = SpeedGrid(1), net.emission, replace(net.design, controls="none")

    def controls(self, b):
        return torch.zeros((*b["valid"].shape, 3), dtype=torch.float64)


class Reference:
    """The adapters as P1 left them: the fixed target of the reconstruction loss (handbook 5.4)."""

    def __init__(self, net, state=None):
        self.adapters = copy.deepcopy(net.adapters).requires_grad_(False).eval()
        if state is not None:
            self.adapters.load_state_dict(state)

    def pooled(self, net, b):
        own, net.adapters = net.adapters, self.adapters
        try:
            with resting(net):
                return net.tokens(b)[2]
        finally:
            net.adapters = own


def facts(role):
    """Numbers the network starts from, all from the fit tools with equal weight."""
    w = targets.wear_facts(role.labels, role.fit, role.source.series)
    gaps = []
    for u in role.fit:
        g = np.diff(role.source.series[u].tau, prepend=0.0)
        gaps.append(np.median(g[g > 0]))
    return dict(w, gap_s=float(np.median(gaps)), life_s=float(100 * np.exp(role.life.mu)))  # the fitted lifetime counts in 100 s


def build(role, design, seed):
    """P0: a new network with the role's scales. The same seed gives the same start in every arm that has the same parts."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = Network(design, facts(role))
    net.fit_inputs({u: streams.collate([role.item(u).stream]) for u in role.fit})
    with torch.no_grad():  # the direct control and the single-source heads start at the typical remaining life
        y = [np.log([v / 100 for e, v in role.labels.eligible.items() if v > 0 and str(e).split("R")[0] == u]) for u in role.fit]
        net.start_life = float(np.mean([v.mean() for v in y if len(v)])) if any(len(v) for v in y) else math.log(net.facts["life_s"] / 200)
        net.provisional.start.fill_(net.start_life), net.experts.start.fill_(net.start_life)
    return net.eval()


# ---- reuse of frozen parts -------------------------------------------------------------------------------------------
def stored(rows, length):
    """Pads per-item results [1, L, ...] and joins them to one batch; nested dictionaries and filter results included."""
    first = rows[0]
    if first is None:
        return None
    if isinstance(first, dict):
        return {k: stored([r[k] for r in rows], length) for k in first}
    if isinstance(first, joint_filter.Filtered):
        return joint_filter.Filtered(*(torch.cat([getattr(r, f.name) for r in rows]) if f.name == "final" else stored([getattr(r, f.name) for r in rows], length)
                                       for f in fields(first)))
    if not torch.is_tensor(first):
        return first
    out = first.new_zeros((len(rows), length, *first.shape[2:]))
    for i, r in enumerate(rows):
        out[i, : r.shape[1]] = r[0]
    return out


class Course:
    def __init__(self, role, monitor=(), design=None, seed=0, how=Training(), epochs=None, log=print, disk=None):
        """monitor: tools that choose the epochs. epochs {stage: count}: a refit with fixed lengths and no monitor.
        disk: a store.Store for finished stages."""
        self.role, self.monitor, self.how, self.seed, self.epochs, self.log = role, tuple(monitor), how, seed, epochs, log
        self.design = design or Design()
        if self.design.anchor not in ("none", role.kind):
            raise ValueError(f"the network expects the {self.design.anchor} forecast, the role supplies {role.kind}")
        self.net = build(role, self.design, seed)
        self.facts, self.report = self.net.facts, {"facts": dict(self.net.facts)}
        self.reference = self.scorer = None
        self.valued = False  # True from P8b on: predicted usefulness enters the gates
        self.disk, self.code = disk, store.code() if disk else ""
        self.keys = store.keys(self)
        self.done = None

    # ---- the whole course --------------------------------------------------------------------------------------------
    def run(self, until="PA"):
        """Runs what is missing. Continues from the latest finished stage on disk, whichever arm produced it."""
        plan = [s for s in self.keys if store.SEQUENCE.index(s) <= store.SEQUENCE.index(until)]
        first = 0
        if self.disk:
            ready = [i for i, s in enumerate(plan) if self.disk.has(self.keys[s])]
            if ready:
                first = ready[-1] + 1
                self.resume(plan[ready[-1]])
        for s in plan[first:]:
            if not self.disk:
                self.do(s)
                continue
            with self.disk.lock(self.keys[s]):
                if self.disk.has(self.keys[s]):  # finished by another worker in the meantime
                    self.resume(s)
                    continue
                self.do(s)
                self.disk.save(self.keys[s], dict(stage=s, net=self.net.state_dict(), report=self.report, valued=self.valued,
                                                  reference=self.reference.adapters.state_dict(), scorer=None if self.scorer is None else self.scorer.state_dict()))
        return self

    def do(self, s):
        self.pretraining() if s == "P3" else getattr(self, s)()
        self.done = s

    def resume(self, s):
        from v21.training.usefulness import Scorer

        got = self.disk.load(self.keys[s])
        store.adopt(self.net, got["net"], s)
        self.report, self.valued, self.done = got["report"], got["valued"], s
        self.reference = Reference(self.net, got["reference"])
        if got["scorer"] is not None:
            self.scorer = Scorer(self.net)
            self.scorer.restore(got["scorer"])
        self.forget()

    def cached(self, name, make):
        """An expensive intermediate result of the next stage, kept so that an interruption does not lose it."""
        if not self.disk:
            return make()
        key = store.digest([self.keys["P8a"], name])
        if not self.disk.has(key):
            with self.disk.lock(key):
                self.disk.save(key, make())
        return self.disk.load(key)

    # ---- items and batches -------------------------------------------------------------------------------------------
    def batch(self, items, parts=()):
        """parts: results of frozen parts to reuse, from "encoded", "state", "read", "reference". Source values, which come
        from a snapshot that never changes, are always added once the course uses them."""
        x = collate(items)
        n = x["b"]["valid"].shape[1]
        for name in parts:
            rows = [self.frozen(i, name) for i in items]
            if name == "state" and "start" in rows[0]:  # the start distribution has no event axis
                x[name] = dict(stored([{k: v for k, v in r.items() if k != "start"} for r in rows], n), start=torch.cat([r["start"] for r in rows]))
            else:
                x[name] = stored(rows, n)
        if self.valued and self.how.scorer == "student":
            with resting(self.net):
                x.update(self.scorer(x["b"], x["base"], self.net))
        elif self.valued:
            x.update(stored([self.frozen(i, "value") for i in items], n))  # "value", "trust", "surprise"
        return x

    def frozen(self, item, name):
        if name not in item.memo:
            net, x = self.net, collate([item])
            b = x["b"]
            with resting(net):
                if name == "encoded":
                    out = net.encode(b)
                elif name == "reference":
                    out = self.reference.pooled(net, b)
                elif name == "value":
                    out = self.scorer(b, x["base"])
                else:
                    e, now = self.frozen(item, "encoded"), net.direct(b)
                    if name == "state":
                        if net.expects:
                            raise RuntimeError("with this decoder the state follows the reading and cannot be stored apart")
                        out = net.state(net.observe(e, now), now, b) if bool(net.filtering) else net.blind(b["valid"].shape)
                    elif name == "read":
                        s = self.frozen(item, "state")
                        r = net.read(e, b["time"], net.index(b), net.summary(s["filtered"].prior)["gamma"], None, on=b["valid"])
                        out = {k: r[k] for k in ("h", "r", "measured", "available", "context", "value")}
                    else:
                        raise KeyError(name)
            item.memo[name] = out
        return item.memo[name]

    def forget(self, *names):
        for i in self.role.items.values():
            for n in names or tuple(i.memo):
                i.memo.pop(n, None)

    def draw(self, name, epoch, ramp=lambda _: 1.0, natural_only=False):
        """The tool pairs of one epoch and their altered copies: [[items], ...]. A single leftover tool changes with the order."""
        fit, rng = self.role.fit, np.random.default_rng([self.seed, 41, ORDER.index(name), epoch])
        order, per = [fit[i] for i in rng.permutation(len(fit))], math.ceil(len(fit) / 2)
        out = []
        for i in range(per):
            pair, items = order[2 * i: 2 * i + 2], []
            for u in pair:
                items.append(self.role.item(u))
                k, take = int(rng.integers(self.role.size)), rng.random() < ramp(epoch * per + i)
                if self.how.altered and take and not natural_only:
                    items.append(self.role.altered(u, k))
            out.append(items)
        return out

    def stage(self, name, rates, step, monitor=None, ramp=lambda _: 1.0, natural_only=False, extra=(), start=False, accept=None, after=None, root=None, ceiling=None):
        """rates: {name starts: learning rate}; step(x, share) -> (loss, record) on a list of items."""
        root = self.net if root is None else root
        allowed = {n: r for n, _ in root.named_parameters() for starts, r in rates.items() if n.startswith(starts)}
        per, plans = math.ceil(len(self.role.fit) / 2), {}
        ceiling = CEILING[name] if ceiling is None else ceiling

        def go(update, planned):
            epoch, i = divmod(update, per)
            if epoch not in plans:
                plans.clear()
                plans[epoch] = self.draw(name, epoch, lambda u: ramp(u / planned), natural_only)
            return step(plans[epoch][i], update)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(1000 * (1 + ORDER.index(name)) + self.seed)
            fixed = None if self.epochs is None else self.epochs[name]
            out = loop.run(name, root, allowed, go, per, ceiling, monitor if self.monitor and fixed is None else None, epochs=fixed,
                           extra=extra, start=start, accept=accept, after=after, log=self.log)
        self.report[name] = out
        return out

    # ---- monitors ----------------------------------------------------------------------------------------------------
    def watched(self, views=None):
        return [[self.role.item(u, v) for v in (monitor_views() if views is None else views)] for u in self.monitor]

    def predictions(self, items, parts=()):
        """The forecast as deployed: evaluation mode, no gradients."""
        x = self.batch(items, parts)
        with resting(self.net):
            return x, self.net(x["b"], x["base"], x.get("value"), encoded=x.get("encoded"), state=x.get("state"))

    def score(self, parts=()):
        """Equal-tool likelihood: half undamaged, half the mean over the fixed altered views. Also the undamaged MAE."""
        rows, mae, views, seen, shares = [], [], [], [], []
        for items in self.watched():
            each, wrong = [], None
            for part in (items[:5], items[5:]):
                x, o = self.predictions(part, parts)
                keep = loss.usable(x["b"], x["y"])
                nll = loss.observed(o["life"], x["y"], keep)
                each += [float(nll[k][keep[k]].mean()) if keep[k].any() else math.nan for k in range(len(part))]
                seen.append(o["v"][o["now"]["any"]]), shares.append(o["state"]["gamma"][x["b"]["valid"]].mean(0))
                if wrong is None:
                    on = keep[0] & x["y"]["exact"][0].isfinite()
                    wrong = float((o["life"].mean()[0][on] - x["y"]["exact"][0][on]).abs().mean()) if on.any() else math.nan
            rows.append(0.5 * each[0] + 0.5 * float(np.nanmean(each[1:]))), mae.append(wrong), views.append(each)
        record = dict(nll=float(np.mean(rows)), mae=float(np.mean(mae)), natural=float(np.mean([v[0] for v in views])), altered=float(np.nanmean([v[1:] for v in views])),
                      rank=pretrain.loss.effective_rank(torch.cat(seen)), scale=float(torch.cat(seen).abs().mean()), **{f"state_{k}": float(s) for k, s in enumerate(torch.stack(shares).mean(0))})
        return (record["mae"] / 100 if self.how.select == "mae" else record["nll"]), record

    # ---- P1 to P3 ----------------------------------------------------------------------------------------------------
    def pretraining(self):
        if not self.how.pretrain.stages:  # the arm without pretraining: the adapters as they start are the reference
            self.reference = Reference(self.net)
            return
        p = pretrain.Pretraining(self.net, self.role, self.monitor, self.how.pretrain, self.seed, self.epochs)
        self.report.update(p.run(self.log))
        self.reference = Reference(self.net, p.after_first)

    # ---- shared pieces -----------------------------------------------------------------------------------------------
    def wear_loss(self, o, x):
        """L_prog; without the progression model, the wear read from the states plays its part (factor B off)."""
        if self.net.design.progression:
            return loss.progression(o, x["y"], x["b"], x["weight"], self.facts, self.net)
        v = loss.state_wear(o, x["y"], x["b"], x["weight"], self.facts)
        return v, dict(level=v)

    def ordered(self, o, x):
        """L_wo: a worse state may not read as less wear."""
        w = self.net.state_wear
        return loss.reduce(w.order_penalty(o["wear_residual"]).double(), x["b"]["valid"], x["weight"]) if self.how.order == "events" else w.order_penalty()

    def redundant(self, o, x, parts=()):
        """L_rob: a contradicting wording adds nothing measured, so the undamaged copy of the same stream is the target."""
        rows = x["redundant"] | x["mild"] if self.how.redundant == "mild" else x["redundant"]
        if not rows.any():
            return None
        y, clean = self.predictions([self.role.item(i.tool) for i, r in zip(x["items"], rows) if r], parts)
        n = min(y["b"]["valid"].shape[1], x["b"]["valid"].shape[1])
        same = torch.stack([torch.from_numpy(np.r_[i.twin[:n], np.full(max(0, n - len(i.twin)), -1)]) for i, r in zip(x["items"], rows) if r])
        keep = (x["b"]["valid"] & x["b"]["query"])[rows][:, :n] & (same == torch.arange(n)) & y["b"]["valid"][:, :n]
        return loss.robust(loss.bin_masses(clean["life"][:, :n]), o["life"][rows][:, :n], keep, x["weight"][rows])

    def common(self, o, x, keep):
        """Terms of P4 that concern the sources."""
        read = o["read"]
        return dict(integrity=loss.integrity(o, x["b"], x["damage"], x["match"], x["weight"]), diversity=diversity(read["roles"][x["b"]["valid"]], read["role_on"][x["b"]["valid"]]).double(),
                    unimodal=loss.unimodal(o, x["y"], keep, x["weight"], self.net.start_life))

    # ---- P4 ----------------------------------------------------------------------------------------------------------
    def P4(self):
        net, w = self.net, self.how.weights
        if net.design.compress == "pca":
            net.bottleneck.fit_directions([self.measured(u) for u in self.role.fit])
        net.fit_scale([self.rows(u) for u in self.role.fit])  # from the untrained network on the undamaged fit streams
        rates = {("provisional.", "bottleneck.", "bridge.", "unimodal.", "progression.", *READ): 3e-4}
        if not net.design.progression:
            rates[("state_wear.",)] = 3e-4
        if self.how.adapters == "gradual":
            rates[ADAPT] = 1e-4

        def step(items, _):
            x = self.batch(items, ("reference",))
            o = net(x["b"], x["base"])
            keep = loss.usable(x["b"], x["y"])
            terms = dict(self.common(o, x, keep), nll=loss.reduce(loss.observed(o["life"], x["y"], keep), keep, x["weight"]))
            terms["progression"], detail = self.wear_loss(o, x)
            terms["robust"] = self.redundant(o, x)
            terms["factors"], fact = loss.factors(o["encoded"], x["b"], net, x["reference"], x["weight"], x["unit"], self.how.pretrain.covariance)
            value, record = loss.total(terms, dict(nll=1.0, progression=w.progression, integrity=w.integrity, robust=w.robust, diversity=w.diversity, unimodal=w.unimodal, factors=w.factors))
            return value, {**record, **plain(detail, "wear"), **plain(fact, "fact"), "altered": float((~x["natural"]).float().mean())}
        ramp = lambda s: min(1.0, max(0.0, (s - CLEAN_SHARE) / (RAMP_SHARE - CLEAN_SHARE)))  # noqa: E731
        self.stage("P4", rates, step, self.score, ramp=ramp)
        self.forget()

    def measured(self, u):
        """The 83 numbers of every fresh measurement of the undamaged stream of u."""
        x = self.batch([self.role.item(u)])
        with resting(self.net):
            now = self.net.direct(x["b"])
            return self.net.measurement(self.net.encode(x["b"]), now)[now["any"]]

    def rows(self, u, parts=()):
        """The packed 120 numbers of the undamaged stream of u, [events x nodes, 120]."""
        x, o = self.predictions([self.role.item(u)], parts)
        return o["x"][x["b"]["valid"]].flatten(0, -2)

    # ---- P5 ----------------------------------------------------------------------------------------------------------
    def P5a(self):
        """Scales the observation, then fits four single-phase states without speed differences as a start for P5b."""
        net, role, ages = self.net, self.role, []

        def seen():
            out = []
            for u in role.fit:
                x = self.batch([role.item(u)], ("encoded",))
                now = net.direct(x["b"])
                with resting(net):
                    out.append(net.observe(x["encoded"], now)[now["any"]])
                ages.append(x["b"]["time"][now["any"]])
            return out
        net.fit_observation(seen())
        ages.clear()
        scaled = torch.cat(seen())
        net.emission.start_means(scaled, torch.cat(ages), torch.Generator().manual_seed(self.seed) if self.how.state_start == "shuffled" else None)
        simple = Homogeneous(net)
        self.stage("P5a", {("simple.generator.alpha", "simple.emission."): 1e-3}, lambda i, _: self.likelihood(i, simple, simple=True),
                   self.sequence_monitor(simple), natural_only=True, root=torch.nn.ModuleDict(dict(simple=simple)))
        with torch.no_grad():  # the same mean duration of each state, now in several phases
            rate = simple.generator.rates(torch.zeros(3, dtype=torch.float64), torch.tensor(0.0, dtype=torch.float64)) - FLOOR
            net.generator.alpha.copy_(rate.log() if self.design.proportional else inverse_softplus(rate))

    def likelihood(self, items, model=None, simple=False):
        """The sequence likelihood of undamaged streams on frozen observations."""
        x = self.batch(items, ("encoded",))
        net, b = self.net, x["b"]
        now = net.direct(b)
        with resting(net):
            v = net.observe(x["encoded"], now)
        model = net if model is None else model
        s = model.state(v, now, b, self.net.standard(self.net.expected(x["encoded"], v, now, b))) if self.net.expects else model.state(v, now, b)
        value, parts = loss.sequence(s, b, x["end"], model, len(self.role.fit), exact=self.how.likelihood == "exact")
        if simple:  # the weak regularizer of handbook 7.2
            e = model.emission
            value = value + 1e-4 * (e.mean.square().sum() + e.log_sd.square().sum())
        return value, dict(sequence=float(parts["sequence"].detach()), prior=float(parts["prior"].detach()))

    def sequence_monitor(self, model):
        def go():
            each, seen = [], []
            for u in self.monitor:
                x = self.batch([self.role.item(u)], ("encoded",))
                now = self.net.direct(x["b"])
                v = self.net.observe(x["encoded"], now)
                s = model.state(v, now, x["b"], self.net.standard(self.net.expected(x["encoded"], v, now, x["b"]))) if self.net.expects else model.state(v, now, x["b"])
                each.append(float(loss.sequence(s, x["b"], x["end"], model, len(self.role.fit), exact=self.how.likelihood == "exact")[1]["sequence"]))
                seen.append(s["gamma"][x["b"]["valid"]].mean(0))
            share = torch.stack(seen).mean(0)
            return float(np.mean(each)), {f"state_{k}": float(share[k]) for k in range(4)}
        return go

    def P5b(self):
        self.stage("P5b", {state_parts(self.net): 1e-3},
                   lambda i, _: self.likelihood(i), self.sequence_monitor(self.net), natural_only=True)
        self.net.start_filter()
        self.forget("state", "read")
        self.report["P5b"].update(fitted=self.dynamics(), occupancy=self.occupancy())

    @torch.no_grad()
    def occupancy(self):
        """Share of each state over the passes of the fit tools, each tool counting once. P5b ends only if no state holds
        nearly all of them: such a filter says nothing, and later stages cannot repair it (handbook 10.2, 15.5)."""
        rows = []
        for u in self.role.fit:
            x = self.batch([self.role.item(u)], ("encoded", "state"))
            rows.append(x["state"]["gamma"][x["b"]["query"] & x["b"]["valid"]].mean(0))
        share = torch.stack(rows).mean(0)
        if not torch.isfinite(share).all() or share.max() > DOMINANT:
            raise ArithmeticError(f"P5b: one state holds nearly every pass of the fit tools: {[round(v, 4) for v in share.tolist()]}")
        return share.tolist()

    @torch.no_grad()
    def dynamics(self):
        g = self.net.generator
        return dict(rates=g.rates(torch.zeros(3, dtype=torch.float64), torch.tensor(0.0, dtype=torch.float64)).tolist(), speed_sd=float(self.net.grid.spread()),
                    noise=self.net.emission.nu().tolist() if self.net.design.inflate else None)

    # ---- P6 ----------------------------------------------------------------------------------------------------------
    def P6(self):
        """The wear memory over nine speeds, the wear read from states and the class map, everything else frozen."""
        net = self.net

        def step(items, _):
            x = self.batch(items, ("encoded", "state", "read"))
            o = net(x["b"], x["base"], encoded=x["encoded"], state=x["state"], read=x["read"])
            return self.diagnosis(o, x)

        def monitor():
            wrong, ce = [], []
            for u in self.monitor:
                x = self.batch([self.role.item(u)], ("encoded", "state", "read"))
                o = net(x["b"], x["base"], encoded=x["encoded"], state=x["state"], read=x["read"])
                on = x["y"]["wear"].isfinite() & x["b"]["valid"]
                got = o["wear"]["wear"] if net.design.progression else o["state_wear"]
                wrong.append(float((got - x["y"]["wear"])[on].abs().mean()))
                c = loss.classes(o, x["y"], x["b"], torch.ones(1, dtype=torch.float64))
                ce += [] if c is None else [float(c)]
            mae, c = float(np.mean(wrong)), float(np.mean(ce)) if ce else None
            return mae / self.facts["wear_sd"] + 0.2 * (c or 0.0), dict(wear_mae=mae, class_ce=c)
        self.stage("P6", {WEAR if net.design.progression else ("state_wear.", "classes."): 3e-4}, step, monitor)

    def P6w(self):
        """Registered arms of handbook 7.9: the measurement is judged against the state and the wear expected by then. The
        state model is fitted again with that wear, which the memory of P6 supplies and which stays fixed here."""
        net, rows = self.net, []
        for u in self.role.fit:
            x, o = self.predictions([self.role.item(u)], ("encoded", "state", "read"))
            on = o["now"]["any"] & x["b"]["valid"]
            y = net.standard(x["y"]["wear"])
            rows.append(dict(v=o["v"][on], pattern=o["now"]["pattern"][on], gamma=o["state"]["gamma"][on], wear=y[on],
                             level=(o["state"]["node"] * net.standard(o["wear"]["prior_level"])).sum(-1)[on]))
        net.emission.start_decoder(rows)
        net.expecting.fill_(True)
        self.forget("state", "read")
        self.stage("P6w", {state_parts(net): 1e-3}, lambda i, _: self.likelihood(i), self.sequence_monitor(net), natural_only=True, start=True)
        self.report["P6w"]["fitted"] = dict(self.dynamics(), slope=net.emission.slope.tolist())
        self.forget("state", "read")

    @property
    def settled(self):
        """Parts that do not change in P7 and P8. With a decoder that expects wear, the state follows the reading."""
        return ("encoded",) if self.net.expects else ("encoded", "state")

    def diagnosis(self, o, x):
        """L6."""
        wear, detail = self.wear_loss(o, x)
        residual = o["wear_residual"].double().square().mean(-1)
        terms = dict(progression=wear, classes=loss.classes(o, x["y"], x["b"], x["weight"]), state_wear=loss.state_wear(o, x["y"], x["b"], x["weight"], self.facts),
                     order=self.ordered(o, x), residual=loss.reduce(residual, x["b"]["valid"], x["weight"]))
        value, record = loss.total(terms, dict(progression=1.0, classes=0.2, state_wear=0.1, order=0.05, residual=0.001))
        return value, {**record, **plain(detail, "wear")}

    # ---- P7 ----------------------------------------------------------------------------------------------------------
    def P7(self):
        net, parts = self.net, self.settled
        net.start_experts()
        net.fit_scale([self.rows(u, parts) for u in self.role.fit])

        def step(items, _):
            for i in items:
                if "packed" not in i.memo:
                    o = self.predictions([i], parts)[1]
                    i.memo["packed"] = dict(x=o["x"], evidence=o["evidence"], node=o["state"]["node"], macro=o["state"]["macro"])
            x = collate(items)
            p = stored([i.memo["packed"] for i in items], x["b"]["valid"].shape[1])
            o = net.predict(p["x"], p["evidence"], p, x["base"], tilted=False)
            keep = loss.usable(x["b"], x["y"])
            terms = dict(nll=loss.reduce(loss.observed(o["life"], x["y"], keep), keep, x["weight"]), correction=loss.reduce(o["correction"], keep, x["weight"]))
            return loss.total(terms, dict(nll=1.0, correction=self.how.weights.correction))
        self.stage("P7", {("experts.", "free_gate."): 3e-4}, step, lambda: self.score(parts), start=True)
        self.forget("packed", "read")

    # ---- P8 and P9 ---------------------------------------------------------------------------------------------------
    def P8a(self):
        """Trains only the three source-value networks, on improvements measured by teachers that never saw the tool."""
        from v21.training import usefulness
        self.scorer, self.report["P8a"] = usefulness.fit(self)
        self.adopt_scorer()

    def adopt_scorer(self):
        self.net.gates.value.load_state_dict(self.scorer.net.gates.value.state_dict())
        self.net.gates.value_scale.copy_(self.scorer.net.gates.value_scale)

    def forecast_terms(self, x, o, keep):
        """L8b: likelihood, early risk, the price of the tilt, revisions, size of corrections, and registered extras."""
        b, w, net, record = x["b"], self.how.weights, self.net, {}
        terms = dict(nll=loss.reduce(loss.observed(o["life"], x["y"], keep), keep, x["weight"]), risk=loss.risk(o["life"], x["y"], keep, x["weight"]),
                     tilt=loss.tilt_cost(o["life"], keep, x["weight"]), correction=loss.reduce(o["correction"], keep, x["weight"]))
        weights = dict(nll=1.0, risk=w.risk, tilt=w.tilt, correction=w.correction)
        if w.revision:
            empty = net.branch(b, o, (False, False, False), crossfit.transported(x["base"], b), x["value"] * 0 if self.valued else None)
            query = b["valid"] & b["query"]
            # without predicted usefulness every revision costs the same
            info = torch.zeros_like(b["time"])
            if self.valued:
                why = self.how.justified
                info = loss.evidence(x["value"], x["trust"], b["latest"] > b["last_query"][..., None], net.gates.value_scale.double(), why == "value_max")
                info = dict(override=torch.maximum(info, x["surprise"]), change=x["surprise"]).get(why, info)
            gap = b["time"] - streams.take(b["time"], b["last_query"])
            survived = query if self.how.revision == "transport" else None  # retrospective: the release cannot confirm it (9.7)
            terms["revision"], detail = loss.revision(o["life"], empty["life"], info, b["last_query"], gap, query, x["weight"], survived)
            weights["revision"] = w.revision
            record = dict(plain(detail, "revision"), evidence=float(info[query].mean()))
        more, extra = treatments.terms(self, x, o, keep)
        return {**terms, **more}, {**weights, **extra}, record

    def P8b(self):
        net, parts = self.net, self.settled
        self.valued = self.scorer is not None
        # of the two gate networks only the columns that read the prior state are trained here (handbook 10.4)
        columns = [(p, torch.zeros_like(p).index_fill_(1, torch.arange(c.start, c.stop), 1.0), p.detach().clone()) for p, c in net.gates.state_columns()]
        names = tuple(n for n, p in net.named_parameters() if any(p is q for q, _, _ in columns))
        hooks = [p.register_hook(lambda g, m=m: g * m) for p, m, _ in columns]

        def others_stay():
            with torch.no_grad():
                for p, m, was in columns:
                    p.copy_(torch.where(m > 0, p, was))

        def step(items, _):
            x = self.batch(items, parts)
            o = net(x["b"], x["base"], x.get("value"), encoded=x["encoded"], state=x.get("state"))
            terms, weights, record = self.forecast_terms(x, o, loss.usable(x["b"], x["y"]))
            value, log = loss.total(terms, weights)
            return value, {**log, **record}
        try:
            self.stage("P8b", {(*HEADS, "attention.", *names): 1e-4}, step, lambda: self.score(parts), start=True, after=others_stay)
        finally:
            for h in hooks:
                h.remove()

    def joint(self, name, rates, parts):
        """L9. The likelihood of the measurements is evaluated on observations it may not shape."""
        net, w, per = self.net, self.how.weights, math.ceil(len(self.role.fit) / 2)

        def step(items, update):
            x = self.batch(items, (*parts, *(("reference",) if w.late_factors else ())))
            o = net(x["b"], x["base"], x.get("value"), encoded=x.get("encoded"))
            keep = loss.usable(x["b"], x["y"])
            terms, weights, record = self.forecast_terms(x, o, keep)
            common = self.common(o, x, keep)
            wear, detail = self.wear_loss(o, x)
            terms.update(progression=wear, integrity=common["integrity"], diversity=common["diversity"], robust=self.redundant(o, x, parts))
            if bool(net.filtering):  # not in the arm without a state model
                s = net.state(o["v"].detach(), o["now"], x["b"], o["expected"])
                terms.update(classes=loss.classes(o, x["y"], x["b"], x["weight"]), state_wear=loss.state_wear(o, x["y"], x["b"], x["weight"], self.facts),
                             sequence=loss.sequence(s, x["b"], x["end"], net, len(self.role.fit), only=x["natural"], exact=self.how.likelihood == "exact")[0],
                             order=self.ordered(o, x))
            weights.update({k: getattr(w, k) for k in ("progression", "integrity", "diversity", "robust", "classes", "state_wear", "sequence", "order") if k in terms})
            if w.late_factors:
                terms["factors"] = loss.factors(o["encoded"], x["b"], net, x["reference"], x["weight"], x["unit"], self.how.pretrain.covariance)[0]
                weights["factors"] = w.late_factors
            if update % (5 * per) == 0:
                self.report.setdefault("conflicts", []).append(dict(stage=name, update=update, **gradient_audit.conflicts(net, terms, weights)))
            value, log = loss.total(terms, weights)
            if self.how.combine == "project":
                value = value + gradient_audit.projected(net, terms, weights)
            return value, {**log, **record, **plain(detail, "wear")}
        before = next((h["monitor_rank"] for h in self.report.get("P9a", {}).get("history", ()) if "monitor_rank" in h), None) if name == "P9b" else None

        def kept(record):
            """Refuses an epoch whose measurements have collapsed to under half of the directions they had before P9."""
            nonlocal before
            before = record["rank"] if before is None else before
            return record["rank"] >= 0.5 * before
        self.stage(name, rates, step, lambda: self.score(parts), start=True, accept=kept)
        self.report[name]["fitted"] = self.dynamics()

    def P9a(self):
        self.forget("state", "read", "packed")
        self.joint("P9a", {state_parts(self.net): 1e-4, (*WEAR, *HEADS): 3e-4}, ("encoded",))

    def P9b(self):
        gradual = self.how.adapters == "gradual"
        self.forget("encoded", "state")
        self.joint("P9b", {**({ADAPT: 3e-5} if gradual else {}), (*READ, "bottleneck.", "bridge.", *state_parts(self.net)): 1e-4, (*WEAR, *HEADS): 3e-4},
                   () if gradual else ("encoded",))
        self.forget("encoded", "state")

    # ---- the endpoint may already lie behind --------------------------------------------------------------------------
    def PA(self):
        """Registered arm of handbook 9.7: the absolute endpoint, at every pass end including those after it, on a frozen
        network. Only the arm's own heads learn, so the benchmark forecast cannot change."""
        net, role = self.net, self.role
        after = {u: self.later(u) for u in role.fit}
        after = {u: v for u, v in after.items() if len(v)}
        if not after:
            raise ValueError("no fit tool was recorded past its endpoint: this arm has no support")
        net.prospective.begin(net, list(after.values()))

        def step(items, _):
            whole = [role.item(i.tool, i.spec, whole=True) for i in items]
            value, record = self.endpoint_loss(whole)
            return value, record

        def monitor():
            each = [[float(self.endpoint_loss([role.item(u, v, whole=True)], plain=True)[0]) for v in monitor_views()] for u in self.monitor]
            return float(np.mean([0.5 * r[0] + 0.5 * np.mean(r[1:]) for r in each]))
        self.stage("PA", {("prospective.",): 1e-4}, step, monitor)
        self.report["PA"].update(tools_past_endpoint=len(after), measurements_past_endpoint=sum(len(v) for v in after.values()))
        self.forget("absolute")

    def later(self, u):
        """What the fit tool's direct measurements after its endpoint look like, without the shift of their sources."""
        kind, exact, _, _ = self.role.labels.tails[u]
        x = self.batch([self.role.item(u, whole=True)])
        with resting(self.net):
            now = self.net.direct(x["b"])
            v = self.net.unshifted(self.net.observe(self.net.encode(x["b"]), now), now)
            return v[now["any"] & (x["b"]["time"] >= exact)] if kind == targets.EXACT else v[:0].flatten(0, 1)

    def whole(self, item):
        """Frozen inputs of the absolute endpoint for one full recording."""
        if "absolute" not in item.memo:
            x, o = self.predictions([item])
            with resting(self.net):
                s = self.net.eight(o["state"], o["v"], o["now"], x["b"])
            item.memo["absolute"] = dict(x=o["x"], evidence=o["evidence"], **s)
        return item.memo["absolute"]

    def absolute(self, items):
        x = collate(items)
        n = x["b"]["valid"].shape[1]
        p = stored([self.whole(i) for i in items], n)
        return x, p, self.net.absolute(x["b"]["time"], p["x"], p["evidence"], p, x["base"])

    def endpoint_loss(self, items, plain=False):
        x, _, o = self.absolute(items)
        t, on = x["b"]["time"], x["b"]["valid"] & x["b"]["query"]
        ends = [self.role.labels.tails[i.tool] for i in items]
        exact = torch.tensor([e[0] == targets.EXACT for e in ends])[:, None]
        end = torch.tensor([e[1] if e[0] == targets.EXACT else e[2] for e in ends], dtype=torch.float64)[:, None].expand_as(t)
        keep = on & (exact | (t <= end))  # beyond the last sound reading of an unfinished tool nothing is known
        nll = torch.where(exact, prognosis.absolute_nll(o, o["life"], end, t), prognosis.absolute_late(o, o["life"], (end - t).clamp_min(0)))
        value = loss.reduce(nll, keep, x["weight"])
        record = dict(endpoint=float(value.detach()), past=float((on & exact & (t >= end)).double().sum()))
        if plain:
            return value, record
        value = value + self.how.weights.correction * loss.reduce(o["correction"], keep, x["weight"])
        if self.how.weights.moments:
            m = treatments.absolute_moments(o, x, self.facts)
            if m is not None:
                value, record["moments"] = value + self.how.weights.moments * m, float(m.detach())
        return value, record
