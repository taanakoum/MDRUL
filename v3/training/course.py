"""The stages P1 to P9c of one V3 arm in one role (V3 handbook 10).

Streams are kept whole, also after the endpoint of a fit tool, because the prospective law is scored there too; terms that belong to
the time before the endpoint use the mask `inside`. A stage names what learns; everything else is frozen, in evaluation mode, and read
from stored passes where it cannot change. Excluded-tool teachers live in `v3.training.excluded`."""
import copy
import math
from dataclasses import asdict, replace

import numpy as np
import torch

from v21.data import streams
from v21.models.phase_generator import FLOOR, inverse_softplus
from v21.models.root_attention import diversity
from v21.objectives import pretrain as measure
from v21.objectives import supervised as loss
from v21.training import crossfit, targets
from v21.training import stages as reference
from v21.training.replays import collate, monitor_views
from v3 import device
from v3.adapters.stochastic import total_divergence
from v3.dynamics import filtering, structural
from v3.dynamics.stochastic_dynamics import Baseline, WearProcess, energy_all_pairs, noise, path_loss, rollout
from v3.models import routing, selection
from v3.models.mdrul import MDRUL, STATE, Settings
from v3.objectives import forecast
from v3.training import keys, loop, samplers
from v3.training.plan import SEQUENCE, TEACHER, How
from v3.training.pretrain import Pretraining

RAMP = lambda s: min(1.0, max(0.0, (s - 0.10) / 0.30))  # noqa: E731  P4: undamaged only, then a rise to half of the weight
PASS = ("z", "any", "pattern", "quality", "context", "readout", "trust", "prior_gamma", "macro", "gamma", "node", "speed_mean", "speed_var", "entropy", "moved",
        "prior_level", "quiet", "b_slow", "b_faded", "b_context", "b_common", "b_gamma", "direct", "crossed", "surprise", "evidence", "value", "generator")
READ = ("ref.operating.", "ref.bypass.", "ref.gates.integrity", "ref.gates.fast", "ref.gates.age", "ref.attention.")
FUSION = ("ref.bottleneck.", "ref.bridge.", *READ)
ADAPT = ("ref.adapters.", "ref.factors.")
DYNAMICS = ("adjust.net.", "adjust.skip", "emission.", "ref.generator.alpha", "ref.emission.", "ref.grid.")
WEAR = ("ref.progression.", "ref.state_wear.", "ref.classes.")
DIRECT = ("trunk.", "experts.", "routing.", "endpoint.")
MOST = 8, 48   # streams per pass when frozen results are prepared, on a processor and on a card


def build(role, s, how, seed):
    """P0: a new network with the scales of the role. The same seed gives the same start in every part that two arms share, on every device:
    the first values are always drawn on the processor."""
    facts = reference.facts(role)
    with torch.device("cpu"), torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = MDRUL(s, facts)
        if how.encoder != "E0":
            from data.features import encoder
            from v3.encoders.adaptive import AdaptiveEncoders

            net.encoders = AdaptiveEncoders(how.encoder, how.mix, how.adapted, how.ranks,
                                            backbones={k: copy.deepcopy(encoder(k).backbone) for k in ("force", "image")})
    lives = [[v for v in role.anchors.targets(u).values() if v > 0] for u in role.fit]      # what the physical forecast learns from, too
    net.experts.fit_scale(lives)
    logs = [np.log(np.array(v) / 100) for v in lives if len(v)]
    if logs:
        mean = float(np.mean([v.mean() for v in logs]))
        net.early_scale.copy_(torch.tensor([mean, max(0.2, float(np.sqrt(np.mean([np.mean((v - mean) ** 2) for v in logs]))))], dtype=torch.float64))
    net.ref.start_life = float(np.mean([v.mean() for v in logs])) if logs else math.log(facts["life_s"] / 200)
    with torch.no_grad():
        net.ref.provisional.start.fill_(net.ref.start_life), net.ref.experts.start.fill_(net.ref.start_life)
    return net.to(torch.get_default_device())


class Course:
    def __init__(self, role, monitor=(), s=Settings(), how=How(), seed=0, epochs=None, log=print, disk=None, prefix=None, inner=False, held=(), places=None):
        """monitor: tools that choose the epochs. epochs {stage: count}: fixed lengths without a monitor (teachers, refits). disk: where
        finished stages are kept, `keys.Disk` or by default this process. prefix: a releases.Store for adaptive encoders. inner: this is a
        teacher. held: tools kept from every stage, for a router that reads the trunk itself (branch_routing "latent"). places {stage: tag
        of the device it runs on}; by default every stage runs here."""
        role, held = parted(role, monitor, s, seed, held)
        self.role, self.monitor, self.how, self.seed, self.epochs, self.log = role, tuple(monitor), how, seed, epochs, log
        self.settings, self.prefix, self.inner, self.held, self.places = s, prefix, inner, tuple(held), dict(places or {})
        self.net = build(role, s, how, seed).eval()
        if how.encoder != "E0" and prefix is None:
            from v3.encoders.releases import store_of

            self.prefix = store_of(role.source)
        self.facts, self.report = self.net.facts, {"facts": dict(self.net.facts)}
        self.fit_inputs()
        self.after_first = None     # adapters as P1 left them: the fixed target of the reconstruction loss
        kind = "full" if how.trajectory in samplers.KINDS else how.trajectory
        with torch.device("cpu"), torch.random.fork_rng(devices=[]):
            torch.manual_seed(77 + seed)
            self.wear = WearProcess(kind, rate=self.facts["rate"] / self.facts["wear_sd"]) if kind != "none" else None
            self.sampler = samplers.KINDS[how.trajectory]() if how.trajectory in samplers.KINDS else None
        for m in (self.wear, self.sampler):
            if m is not None:
                m.to(torch.get_default_device())
        if how.weights.agreement and self.wear is None:
            raise ValueError("agreement with simulated wear needs wear paths")
        self.baselines = Baseline(), Baseline()   # running means of the sampled costs in L_path
        self.basis = ((0.0, 1.0), (0.0, 1.0))
        self.structural = structural.active(self)
        self.memo, self.weighing, self.disk, self.done, self.paths_ready = {}, {}, keys.Memory() if disk is None else disk, None, False
        self.keys = keys.names(self)

    # ---- the whole course ------------------------------------------------------------------------------------------------
    def run(self, until=SEQUENCE[-1], side=None):
        """Runs what is missing and goes on from the latest finished stage, whichever arm produced it. side: also the wear paths of P6b, which
        nothing reads before P9a; by default every course but a teacher that stops earlier has them."""
        reach = SEQUENCE.index(until)
        side = reach >= SEQUENCE.index("P9a") or (not self.inner or self.structural if side is None else side)
        chain = [k for k in self.keys if k != keys.SIDE and SEQUENCE.index(k) <= reach]
        ready = [i for i, k in enumerate(chain) if self.disk.has(self.keys[k])]
        if ready and (self.done is None or SEQUENCE.index(chain[ready[-1]]) > SEQUENCE.index(self.done)):
            self.resume(chain[ready[-1]])
        for k in chain:
            if self.done is not None and SEQUENCE.index(k) <= SEQUENCE.index(self.done):
                continue
            if side and SEQUENCE.index(k) > SEQUENCE.index(keys.SIDE) or self.structural and SEQUENCE.index(k) >= SEQUENCE.index("P7c") \
                    or self.how.weights.agreement and k == "P8b":
                self.paths()
            self.finish(k)
        if side and reach >= SEQUENCE.index(keys.SIDE):
            self.paths()
        return self

    def finish(self, k):
        if self.places.get(k, device.tag()) != device.tag():
            raise Elsewhere(f"{k} is computed on {self.places[k]}, not on {device.tag()}")
        with self.disk.lock(self.keys[k]):
            if self.disk.has(self.keys[k]):
                return self.resume(k)
            start = copy.deepcopy(self.net.state_dict())
            self.do(k)
            self.disk.save(self.keys[k], self.state(k, start))
            for name in ("", "steps", "P1", "P2", "P3"):  # side files of the stage are of no use any more
                saver = self.disk.saver(self.keys[k], name)
                if saver is not None:
                    saver.clear()

    def paths(self):
        """The wear process belongs to the state model as P6a left it, whatever has been trained since."""
        if self.wear is None or self.paths_ready or keys.SIDE not in self.keys:
            return
        key = self.keys[keys.SIDE]
        if not self.disk.has(key):
            if self.done == "P6a":
                self.finish(keys.SIDE)
            else:
                Course(self.role, self.monitor, self.settings, self.how, self.seed, self.epochs, self.log, self.disk, self.prefix, self.inner, self.held, self.places).run(keys.SIDE)
        got = self.disk.load(key)
        self.wear.load_state_dict(got["wear"])
        if self.sampler is not None:
            self.sampler.load_state_dict(got["sampler"])
        self.report[keys.SIDE], self.paths_ready = got["report"][keys.SIDE], True

    def do(self, stage):
        before = {n: p.detach().clone() for n, p in self.net.named_parameters()}
        getattr(self, stage.replace(".", "_"))()
        self.net.eval()
        if stage in self.report:
            self.report[stage]["moved"] = moved(before, self.net)
        if stage != keys.SIDE:
            self.done = stage

    def state(self, stage, start):
        """What this stage changed and found; `resume` puts the chain together again."""
        found = {k: v for k, v in self.report.items() if k == stage or stage == "P3" and k in ("P1", "P2", "facts")}
        out = dict(stage=stage, net=keys.changes(start, self.net, stage), report=plain(found), basis=self.basis, key=self.keys[stage], fit=self.role.fit,
                   monitor=self.monitor, seed=self.seed, device=device.name(), settings=repr(self.settings), how=repr(self.how))
        if stage == "P3":  # what P1 left, wherever P1, P2 or P3 changed anything; the rest is as it was built
            place = dict(adapters="ref.adapters.", encoders="encoders.")
            out["after_first"] = {k: {n: v for n, v in m.items() if place[k] + n in out["net"] or not keys.same(v, start[place[k] + n])} for k, m in self.after_first.items()}
        if stage == keys.SIDE:
            out.update(wear=self.wear.state_dict(), sampler=None if self.sampler is None else self.sampler.state_dict())
        return out

    def resume(self, stage):
        """Goes on after `stage`, with the changes of every stage of the chain up to it in their order."""
        chain = [k for k in self.keys if k != keys.SIDE and SEQUENCE.index(k) <= SEQUENCE.index(stage)]
        for k in chain:
            if self.done is not None and SEQUENCE.index(k) <= SEQUENCE.index(self.done):
                continue
            got = self.disk.load(self.keys[k])
            if (got["stage"], got["key"]) != (k, self.keys[k]):
                raise ValueError(f"the file of {k} holds {got['stage']} of another chain")
            keys.adopt(self.net, got["net"], k)
            self.report.update(got["report"])
            self.basis = tuple(map(tuple, got["basis"]))
            if "after_first" in got:
                whole = {n: copy.deepcopy(m.state_dict()) for n, m in self.fronts().items()}
                self.after_first = {n: {**whole[n], **v} for n, v in got["after_first"].items()}
        self.done = stage
        self.rest(), self.forget()
        self.net.eval()

    def rest(self, on=True):
        if self.net.encoders is not None:
            self.net.encoders.rest(on)

    # ---- items and batches -----------------------------------------------------------------------------------------------
    def item(self, u, spec=None):
        """A whole stream of a tool with its outcomes, the number of events before the endpoint and what followed the last of them."""
        return self.dress(self.role.item(u, whole=True) if spec is None else self.role.item(u, spec, whole=True))

    def dress(self, i):
        u = i.tool
        if not hasattr(i, "inside"):
            known = self.role.labels is not None and u in self.role.labels.tails
            i.inside = targets.inside(i.stream, self.role.labels.tails[u]) if known else len(i.stream["time"])
            i.record = self.role.labels.tails[u] if known else None
            if known and i.inside:
                i.end = targets.ending(streams.cut(i.stream, i.inside), self.role.labels, u)
        if self.how.encoder != "E0" and "release" not in i.stream:
            from v3.encoders.releases import annotate

            i.stream = annotate(i.stream, self.prefix.places)
        return i

    def altered(self, u, k):
        return self.item(u, self.role.altered(u, k).spec)

    @property
    def choosing(self):
        """Does this arm refuse evidence by now?"""
        return self.settings.rejection != "soft" and bool(self.net.valuing)

    def admitted(self, items):
        """The items without what the network refuses. Choices hold for one epoch and are made anew for the next one and for every monitor."""
        if not self.choosing:
            return items
        made = self.memo.setdefault("choice", {})
        for i in items:
            if (i.tool, i.spec) not in made:
                with reference.resting(self.net):
                    made[i.tool, i.spec] = selection.select(self.net, self.role, i, self.dress, lambda one: self.batch([one], chosen=True)["b"])
        return [made[i.tool, i.spec] for i in items]

    def batch(self, items, chosen=False):
        items = items if chosen else self.admitted(items)
        x = collate(items)
        n = x["b"]["valid"].shape[1]
        x["inside"] = x["b"]["valid"] & (torch.arange(n) < torch.tensor([i.inside for i in items])[:, None])
        x["records"] = [i.record for i in items]
        if "y" in x:
            x["y"] = dict(x["y"], wear=torch.where(x["inside"], x["y"]["wear"], torch.nan), used=torch.where(x["inside"], x["y"]["used"], torch.nan), all_wear=x["y"]["wear"])
        if self.net.encoders is not None:
            x["b"] = self.net.encoders(x["b"], self.prefix)
        return x

    def fit_inputs(self):
        """Input scales from the undamaged streams of the fit tools; with a mixture of depths, on the features it starts with."""
        with torch.no_grad():
            self.net.ref.fit_inputs({u: self.batch([self.item(u)])["b"] for u in self.role.fit})

    def forget(self, *names):
        if not names:
            self.memo.clear()
        for n in names:
            self.memo.pop(n, None)

    def stored(self, items, name="pass"):
        """Outputs of the frozen network for these items, padded to one batch. Computed at most once per item and stage."""
        have = self.memo.setdefault(name, {})
        todo = [i for i in items if (i.tool, i.spec) not in have]
        most = device.batch(*MOST)
        for lo in range(0, len(todo), most):
            part = todo[lo: lo + most]
            for i, row in zip(part, getattr(self, "compute_" + name)(part)):
                have[i.tool, i.spec] = row
        return reference.stored([have[i.tool, i.spec] for i in items], max(len(i.stream["time"]) for i in items))

    def compute_pass(self, items):
        x = self.batch(items)
        with reference.resting(self.net):
            o = self.net(x["b"], keep_tasks=True)
        keep = {k: o[k] for k in PASS if k in o and torch.is_tensor(o[k])}
        keep.update({f"s_{k}": o["state"][k] for k in STATE}, measured=o["read"]["measured"], h=o["read"]["h"])
        if self.net.sampling:
            keep.update({f"who_{k}": v.expand(*x["b"]["valid"].shape, *v.shape[2:]) for k, v in o["who"].items()})
        return [{k: v[j: j + 1, : len(i.stream["time"])] for k, v in keep.items()} for j, i in enumerate(x["items"])]

    def compute_encoded(self, items):
        x = self.batch(items)
        with reference.resting(self.net):
            e = self.net.encode(x["b"])
        return [{k: v[j: j + 1, : len(i.stream["time"])] for k, v in e.items() if v is not None} for j, i in enumerate(x["items"])]

    def compute_first(self, items):
        """Pooled vectors of the adapters, and of the encoders below them, as P1 left them."""
        old, now = self.after_first, {k: copy.deepcopy(m.state_dict()) for k, m in self.fronts().items()}
        try:
            for k, m in self.fronts().items():
                m.load_state_dict(old[k])
            self.rest()
            x = self.batch(items)
            with reference.resting(self.net):
                z = self.net.ref.tokens(x["b"])[2]
        finally:
            for k, m in self.fronts().items():
                m.load_state_dict(now[k])
            self.rest()
        return [z[j: j + 1, : len(i.stream["time"])] for j, i in enumerate(x["items"])]

    def fronts(self):
        out = dict(adapters=self.net.ref.adapters)
        if self.net.encoders is not None:
            out["encoders"] = self.net.encoders
        return out

    def learn(self, items, seed, frozen=False, detach=False):
        """A batch and the pass of the network that learns from it. frozen: the encoded releases are read from storage."""
        x, e = self.batch(items), None
        if frozen and self.choosing:   # the releases themselves depend on what was refused
            with reference.resting(self.net):
                e = self.net.encode(x["b"])
        elif frozen:
            e = self.stored(items, "encoded")
        if e is None and self.net.training and self.settings.adapter in ("private", "stochastic"):
            self.net.noise(x["b"]["valid"].shape, seed)
        o = self.net(x["b"], encoded=e, detach=detach, keep_tasks=True)
        self.net.noise(None, None)
        return x, o

    # ---- the machinery of a stage --------------------------------------------------------------------------------------------
    def draw(self, name, epoch, share=lambda _: 1.0, natural_only=False):
        """The tool pairs of one epoch and their altered copies."""
        fit, rng = self.role.fit, np.random.default_rng([self.seed, 43, SEQUENCE.index(name), epoch])
        order = self.role.deal(rng) if hasattr(self.role, "deal") else [fit[i] for i in rng.permutation(len(fit))]     # several datasets: `domains.Mixed`
        per = math.ceil(len(fit) / 2)
        out = []
        for i in range(per):
            items = []
            for u in order[2 * i: 2 * i + 2]:
                items.append(self.item(u))
                k, take_ = int(rng.integers(self.role.size)), rng.random() < share(epoch * per + i)
                if self.how.altered and take_ and not natural_only:
                    items.append(self.altered(u, k))
            out.append(items)
        return out

    def stage(self, name, rates, step, monitor=None, share=lambda _: 1.0, natural_only=False, extra=(), start=False, accept=None, root=None, new_epoch=None):
        """rates: {name starts: learning rate}. step(items, update) -> (loss, record). new_epoch(epoch) runs before its first update."""
        root = self.net if root is None else root
        allowed = {n: r for n, _ in root.named_parameters() for starts, r in rates.items() if n.startswith(starts) and not self.fixed(n)}
        per, plans, ceiling = math.ceil(len(self.role.fit) / 2), {}, self.how.ceiling(name)
        flags = {n: p.requires_grad for n, p in root.named_parameters()}

        def go(update, planned):
            epoch, i = divmod(update, per)
            if epoch not in plans:
                plans.clear(), self.memo.pop("choice", None)
                if new_epoch is not None:
                    new_epoch(epoch)
                plans[epoch] = self.draw(name, epoch, lambda u: share(u / planned), natural_only)
            return step(plans[epoch][i], update)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(1000 * (1 + SEQUENCE.index(name)) + self.seed)
            fixed = None if self.epochs is None else dict(self.how.ceilings).get(name, self.epochs[name])
            out = loop.run(name, root, allowed, go, per, ceiling, self.judged(monitor) if self.monitor and fixed is None else None, epochs=fixed, extra=extra,
                           start=start, accept=accept, log=self.log, saver=self.disk.saver(self.keys[name]), carry=(self.carried, self.carry))
        for n, p in root.named_parameters():
            p.requires_grad_(flags[n])
        self.report[name] = out
        return out

    def fixed(self, name):
        return name.startswith(tuple(f + "." for f in self.how.frozen))

    def judged(self, monitor):
        """A monitor asks for the same releases many times and trains nothing: meanwhile learning encoders compute each one once."""
        def go():
            e = self.net.encoders
            self.memo.pop("choice", None)
            try:
                if e is None or e.resting:
                    return monitor()
                e.rest()
                try:
                    return monitor()
                finally:
                    e.rest(False)
            finally:
                self.memo.pop("choice", None)
        return go

    def carried(self):
        return dict(memo=self.memo.get("pass", {}), weighing=copy.deepcopy(self.weighing), baselines=[m.state_dict() for m in self.baselines])

    def carry(self, got):
        self.memo["pass"], self.weighing = got["memo"], got["weighing"]
        for m, state in zip(self.baselines, got["baselines"]):
            m.load_state_dict(state)

    # ---- forecasts -----------------------------------------------------------------------------------------------------------
    def laws(self, o, x, on, router=True):
        """The laws of the chosen events: N, P, S where the endpoint is a crossing of wear, their mixture, and the endpoint wrapper. S stays out
        where the endpoint is a threshold fitted afterwards (handbook 8, eligibility)."""
        net = self.net
        r = net.neural(**self.rows(o, on))
        out = dict(r, N=r["law"], part=None if net.endpoint is None else net.endpoint(r["x"], x["b"]["time"][on]))
        if not self.settings.anchored:
            return dict(out, P=None, mix=out["N"], branch=None)
        out["P"] = net.physical({k: x["base"][k][on] for k in ("log_a", "m", "s")})
        if not router:
            return dict(out, mix=out["N"], branch=None)
        if self.structural and self.paths_ready:
            out.update(structural.branch(self, o, on))
        q = self.routing_inputs(out, o, x, on)
        out["branch"] = net.router(q["invariant"], q["quality"], q["summaries"], q["use"], latent=r["x"])
        return dict(out, use=q["use"], mix=routing.combine([out["P"], out["N"], out.get("S", out["N"])], out["branch"]))

    def routing_inputs(self, laws, o, x, on):
        """What the weights of the branches may read. The column of the third branch, a law of threshold crossings, stays closed where the
        endpoint is no such crossing, and for a forecast at which every simulated path is over the limit already. The neural branch answers wherever
        no other one may: in an arm without it, before the wear paths are trained and for a tool that is over the limit."""
        n, router, S = int(on.sum()), self.net.router, laws.get("S")
        use = torch.tensor([laws["P"] is not None and "P" in self.settings.branches, "N" in self.settings.branches, False]).repeat(n, 1)
        if S is not None:
            use[:, 2] = laws["s_use"]
        use[:, 1] |= ~use.any(1)
        zero = torch.zeros(n, 2, dtype=torch.float64)
        summaries = torch.stack([zero if laws["P"] is None else router.describe(laws["P"], use[:, 0]), router.describe(laws["N"], use[:, 1]), zero if S is None else router.describe(S, use[:, 2])], 1)
        return dict(invariant=self.net.invariant(o, x["b"], on), quality=o["quality"][on], summaries=summaries, use=use)

    def rows(self, o, on):
        """Arguments of `MDRUL.neural` from a pass or from stored results."""
        return self.net.rows(dict(o, who=self.who(o, len(on))), on)

    def who(self, o, n):
        if "who" in o:
            return o["who"]
        return {k: o[f"who_{k}"] for k in ("speed", "log_weight", "shift")} if "who_speed" in o else self.net.people(n)

    def nll(self, laws, x, on, which):
        """[Q] scores of one law and which rows count."""
        law = laws[which]
        if laws["part"] is None:
            keep = loss.usable(x["b"], x["y"])[on]
            some = on & loss.usable(x["b"], x["y"])
            value = torch.zeros(int(on.sum()), dtype=torch.float64)
            return (value.index_put((keep,), forecast.positive_nll(law[keep], x["y"], some)) if keep.any() else value), keep
        return forecast.endpoint_nll(laws["part"], law, x["b"]["time"][on], *forecast.ends(x["records"], on))

    def early_risk(self, laws, x, on, which):
        part = laws["part"] or dict(log_pi=torch.full((int(on.sum()),), -math.inf, dtype=torch.float64), log_not=torch.zeros(int(on.sum()), dtype=torch.float64))
        value, known = forecast.early(part, laws[which], x["b"]["time"][on], *forecast.ends(x["records"], on))
        if laws["part"] is None:
            known = known & loss.usable(x["b"], x["y"])[on][:, None]
        return forecast.early_loss(value, known, on, x["weight"])

    def score(self, which="mix", make=None):
        """Monitor: half the undamaged stream, half the mean over the fixed altered ones, equal weight per tool. Also the MAE of the
        positive law on the eligible forecasts of the undamaged stream."""
        rows, mae, seen = [], [], []
        for u in self.monitor:
            items, each = [self.item(u, v) for v in monitor_views()], []
            for part in (items[:5], items[5:]):
                x = self.batch(part)
                on = x["b"]["valid"] & x["b"]["query"]
                with reference.resting(self.net):
                    o = self.net(x["b"]) if make is None else make(part, x)
                    laws = self.laws(o, x, on, router=which == "mix") if which != "early" else dict(early=self.net.provisional(o["direct"][on]), part=None)
                    value, known = self.nll(laws, x, on, which)
                    full, keep = forecast.spread(value, on), forecast.spread(known, on)
                    if not each:
                        some = loss.usable(x["b"], x["y"])[0] & x["y"]["exact"][0].isfinite()
                        mean = forecast.spread(laws[which].mean(), on)[0]
                        mae.append(float((mean - x["y"]["exact"][0])[some].abs().mean()) if some.any() else math.nan)
                    each += [float(full[k][keep[k]].mean()) if keep[k].any() else math.nan for k in range(len(part))]
                    seen.append(o["z"][o["any"]])
            rows.append((0.5 * each[0] + 0.5 * float(np.nanmean(each[1:])), each[0], float(np.nanmean(each[1:]))))
        r = np.mean(rows, 0)
        record = dict(nll=float(r[0]), natural=float(r[1]), altered=float(r[2]), mae=float(np.mean(mae)), rank=measure.effective_rank(torch.cat(seen)))
        return (record["mae"] / 100 if self.how.select == "mae" else record["nll"]), record

    # ---- P1 to P3 ------------------------------------------------------------------------------------------------------------
    def P3(self):
        """P1, P2 and P3 in one stored stage; each of the three can also be interrupted."""
        h = self.how
        self.rest(False)
        if h.pretrain.stages:
            p = Pretraining(self, h.pretrain)
            self.report.update(p.run(self.log))
            self.after_first = p.after_first
        if self.after_first is None:
            self.after_first = {k: copy.deepcopy(m.state_dict()) for k, m in self.fronts().items()}
        self.rest(), self.forget()

    # ---- pieces shared by the supervised stages --------------------------------------------------------------------------------
    def view(self, o, x):
        """The pass in the form that the audited loss functions read."""
        r, b, st = self.net.ref, x["b"], o["state"]
        common, node = st["common"], o["node"]
        w = node.to(common.dtype)
        rate = (w * st["rate"]).sum(-1)
        wear = dict(common=common, wear=r.progression.at_block(common, b["block"]), drift=torch.cumsum(o["moved"], 1), mean_rate=rate)
        gamma = o["gamma"]
        bypass = r.bypass(b, r.adapters.scales["physical"]) * r.design.bypass
        flat = torch.cat((o["readout"], r.bridge(o["z"]) * o["any"][..., None], bypass, gamma.float()), -1)
        state_wear, residual = r.state_wear(flat, gamma)
        return dict(o, wear=wear, state=dict(st, node=node, gamma=gamma), used=r.classes(gamma), state_wear=state_wear, wear_residual=residual, encoded=o["encoded"])

    def source_terms(self, v, x, keep):
        """Terms that concern the sources: soundness, distinct questions, each source alone."""
        read, inside = v["read"], x["inside"]
        b = dict(x["b"], valid=inside)
        return dict(integrity=loss.integrity(v, b, x["damage"], x["match"], x["weight"]), diversity=diversity(read["roles"][inside], read["role_on"][inside]).double(),
                    unimodal=loss.unimodal(v, x["y"], keep, x["weight"], self.net.ref.start_life))

    def unmoved(self, law, on, x, items, which):
        """L_rob: a contradicting wording adds nothing measured, so the undamaged stream of the same tool is the fixed target."""
        rows, items = x["redundant"].nonzero()[:, 0].tolist(), x["items"]
        if not rows:
            return None
        clean = [self.item(items[k].tool) for k in rows]
        y = self.batch(clean)
        where = y["b"]["valid"] & y["b"]["query"]
        with reference.resting(self.net):
            o = self.net(y["b"])
            base = self.laws(o, y, where, router=which == "mix")[which] if which != "early" else self.net.provisional(o["direct"][where])
        p, q = forecast.spread(forecast.masses(base), where), forecast.spread(forecast.masses(law), on)
        out, keep = torch.zeros(x["inside"].shape, dtype=torch.float64), torch.zeros_like(on)
        for j, k in enumerate(rows):
            twin = torch.from_numpy(items[k].twin)
            n = min(len(twin), p.shape[1])
            ok = on[k, :n] & x["inside"][k, :n] & (twin[:n] == torch.arange(n)) & where[j, :n]
            keep[k, :n] = ok
            safe = torch.where(ok[:, None], q[k, :n], 1.0)
            out[k, :n] = torch.where(ok, (p[j, :n] * (torch.where(ok[:, None], p[j, :n], 1.0) / safe).log()).sum(-1), 0.0)
        return loss.reduce(out, keep, x["weight"])

    def spread_cost(self, x):
        """Divergence of the adapter's distributions from a standard normal over the releases of this pass."""
        seen = getattr(self.net.ref.factors, "seen", None)
        if not seen:
            return None
        value = total_divergence(seen)
        seen.clear()
        return value

    # ---- P4 --------------------------------------------------------------------------------------------------------------------
    def P4(self):
        """Fusion, graph, memories and wear memory under provisional heads; the state is the placeholder of handbook 7.4."""
        net, w = self.net, self.how.weights
        if net.ref.design.compress == "pca":
            net.ref.bottleneck.fit_directions([self.measured(u) for u in self.role.fit])
        net.ref.fit_scale([self.packed(u) for u in self.role.fit])

        def step(items, update):
            first = self.stored(items, "first")  # before the pass: it borrows the adapters for a moment
            x, o = self.learn(items, 4 * 10**6 + update)
            v, b, on = self.view(o, x), x["b"], x["b"]["valid"] & x["b"]["query"]
            keep = loss.usable(b, x["y"])
            law = net.provisional(o["direct"][on])
            direct = forecast.spread(torch.zeros(int(on.sum()), dtype=torch.float64), on)
            if keep.any():
                direct = direct.index_put((keep,), forecast.positive_nll(net.provisional(o["direct"][keep]), x["y"], keep))
            terms = dict(self.source_terms(v, x, keep), nll=loss.reduce(direct, keep, x["weight"]))
            if self.settings.anchored:
                p = self.anchored(o, x)
                terms["anchored"] = loss.reduce(loss.observed(p["life"], x["y"], keep), keep, x["weight"])
            terms["progression"], _ = loss.progression(v, x["y"], dict(b, valid=x["inside"]), x["weight"], self.facts, net.ref)
            terms["robust"] = self.unmoved(law, on, x, items, "early") if x["redundant"].any() else None
            terms["factors"], _ = loss.factors(o["encoded"], b, net.ref, first, x["weight"], x["unit"], self.how.pretrain.covariance)
            terms["innovation"] = loss.reduce(o["surprise"].double(), o["any"] & b["valid"], x["weight"])
            terms["divergence"] = self.spread_cost(x)
            half = 0.5 if self.settings.anchored else 1.0
            value, record = loss.total(terms, dict(nll=half, anchored=0.5, progression=w.progression, integrity=w.integrity, robust=w.robust, diversity=w.diversity,
                                                   unimodal=w.unimodal, factors=w.factors, innovation=w.innovation_first, divergence=w.divergence))
            return value, dict(record, altered=float((~x["natural"]).float().mean()))
        rates = {("ref.provisional.", "early.", "ref.unimodal.", "ref.progression."): 3e-4, (*FUSION, "graph.", "memory."): 1e-4, ADAPT: 1e-4}
        self.stage("P4", rates, step, lambda: self.score("early"), share=RAMP)
        self.forget()

    def anchored(self, o, x, part=None):
        """The V2.1 forecast head on this network's state and readout: the reference beside the direct branch."""
        r, b = self.net.ref, x["b"]
        now = r.direct(b)
        node, macro = o["node"], o["macro"]
        if self.net.sampling:
            node, macro = self.gridded(o)
        s = dict(node=node, macro=macro, gamma=o["gamma"], speed_mean=o["speed_mean"], speed_var=o["speed_var"], entropy=o["entropy"])
        d = node.shape[-1]
        read = dict(h=o["readout"], context=o["context"], r=o["trust"], available=b["latest"] >= 0, value=None)
        rate = (o["node"].float() * o["state"]["rate"]).sum(-1)
        wear = dict(common=o["state"]["common"], mean_rate=rate, rate_sd=(o["node"].float() * (o["state"]["rate"] - rate[..., None]).square()).sum(-1).clamp_min(1e-12).sqrt())
        assert d in (1, len(r.grid))
        bypass = r.bypass(b, r.adapters.scales["physical"]) * r.design.bypass
        pack, evidence = r.pack(b["time"], b["gap"], o["z"], now, r.change(o["z"], o["z"], now, b, b["same_pattern"]), read, s, wear, bypass, x["base"], b["pair_seen"])
        return dict(r.predict(pack, evidence, s, x["base"], tilted=False), x=pack, evidence=evidence)

    def gridded(self, o):
        """Posterior mass of sampled speeds at the nearest of the nine fixed ones: the audited head, which stands beside the forecast as its
        reference, knows no others."""
        speeds, own = self.net.ref.grid.speeds(), self.who(o, len(o["node"]))["speed"]
        at = torch.nn.functional.one_hot((own[..., None] - speeds).abs().argmin(-1), len(speeds)).double().expand(*o["node"].shape, -1)
        return (o["node"][..., None] * at).sum(-2), torch.einsum("bldm,bldk->blkm", o["macro"], at)

    def packed(self, u):
        x = self.batch([self.item(u)])
        with reference.resting(self.net):
            return self.anchored(self.net(x["b"]), x)["x"][x["inside"]].flatten(0, -2)

    def measured(self, u):
        x = self.batch([self.item(u)])
        with reference.resting(self.net):
            now = self.net.ref.direct(x["b"])
            return self.net.ref.measurement(self.net.encode(x["b"]), now)[now["any"] & x["inside"]]

    # ---- P5 --------------------------------------------------------------------------------------------------------------------
    def observations(self, items):
        """Batch and the observation z of every event, from the frozen front of the network."""
        x, o = self.batch(items), self.stored(items)
        b = dict(x["b"], valid=x["inside"])
        return x, b, self.net.ref.direct(b), o

    def P5a(self):
        """Scales the observation, then four single-phase states without speeds as a start for the phase model."""
        net, r = self.net, self.net.ref
        seen = lambda: [(lambda x, b, now, o: (o["z"][now["any"]], b["time"][now["any"]]))(*self.observations([self.item(u)])) for u in self.role.fit]  # noqa: E731
        rows = [v for v, _ in seen()]
        old = r.bottleneck.center.clone(), r.bottleneck.scale.clone()
        r.fit_observation(rows)
        net.memory.rescale(r.bottleneck.scale / old[1], (r.bottleneck.center - old[0]) / old[1])
        self.forget()
        rows = seen()
        r.emission.start_means(torch.cat([v for v, _ in rows]), torch.cat([t for _, t in rows]))
        simple = reference.Homogeneous(r)
        self.stage("P5a", {("simple.generator.alpha", "simple.emission."): 1e-3}, lambda i, _: self.likelihood(i, simple, simple=True), self.likelihoods(simple),
                   natural_only=True, root=torch.nn.ModuleDict(dict(simple=simple)))
        with torch.no_grad():
            rate = simple.generator.rates(torch.zeros(3, dtype=torch.float64), torch.tensor(0.0, dtype=torch.float64)) - FLOOR
            r.generator.alpha.copy_(rate.log() if r.design.proportional else inverse_softplus(rate))

    def likelihood(self, items, model, simple=False):
        """The audited sequence likelihood of undamaged streams on frozen observations."""
        x, b, now, o = self.observations(items)
        s = model.state(o["z"], now, b)
        value, parts = loss.sequence(s, b, x["end"], model, len(self.role.fit))
        if simple:
            e = model.emission
            value = value + 1e-4 * (e.mean.square().sum() + e.log_sd.square().sum())
        return value, dict(sequence=float(parts["sequence"].detach()))

    def likelihoods(self, model):
        def go():
            return float(np.mean([self.likelihood([self.item(u)], model)[1]["sequence"] for u in self.monitor])), {}
        return go

    def P5b_0(self):
        """The audited phase and speed model. Its result is the start and the comparison of the learned dynamics."""
        net, r = self.net, self.net.ref
        self.stage("P5b.0", {("ref.generator.alpha", *self.controlled, "ref.grid.", "ref.emission."): 1e-3}, lambda i, _: self.likelihood(i, r), self.likelihoods(r), natural_only=True)
        r.start_filter()
        net.filtering.fill_(True)
        self.forget()
        share = torch.stack([(lambda x, o: o["gamma"][x["inside"] & x["b"]["query"]].mean(0))(self.batch([self.item(u)]), self.stored([self.item(u)]))
                             for u in self.role.fit]).mean(0)
        self.report["P5b.0"]["occupancy"] = share.tolist()
        if share.max() > reference.DOMINANT:
            raise ArithmeticError(f"P5b.0: one state holds nearly every pass of the fit tools: {share.tolist()}")

    def dynamics(self, items):
        """L5 with the learned generator and emission, on memories read at the start of the current group of epochs."""
        x, b, now, o = self.observations(items)
        memory = self.remembered(self.seen(o), b)
        if self.settings.susceptibility in ("gaussian", "flow"):
            return self.sampled(x["end"], b, now, o["z"], memory)
        who = self.net.people(len(items))
        evidence, last, extra = forecast.filtered(self.net, b, o["z"], now, memory, who, filtering.start(who["log_weight"][:, 0]))
        value, parts = forecast.sequence(self.net, b, evidence, last, extra, x["end"], len(self.role.fit))
        return value, {k: v for k, v in parts.items() if k != "each"}

    @staticmethod
    def remembered(o, b):
        """What the rates and the emission read, as fixed numbers: before every event, and after the last one for what follows it."""
        rows, last = torch.arange(len(b["valid"])), b["valid"].sum(1) - 1
        after = {k: o["state"][name][rows, last][:, None].detach() for k, name in (("slow", "a_slow"), ("context", "context"), ("common", "a_common"), ("gamma", "a_gamma"))}
        return dict({k: o[f"b_{k}"].detach() for k in ("slow", "faded", "context", "common", "gamma")}, **{"after_" + k: v for k, v in after.items()})

    def sampled(self, end_of, b, now, z, memory):
        """L_IW: one prefix per tool, replayed from its beginning for every draw; the draws' starting weights are prior / proposal."""
        net, s, lat = self.net, self.settings, self.net.latent
        n, length = b["valid"].shape
        code = net.prefixes(b, z, now["any"]) if s.proposal == "learned" else torch.zeros(n, length, 96)
        count = b["valid"].sum(1)
        cut = torch.stack([torch.randint(1, int(c) + 1, ()) for c in count]) if net.training or self.epochs is not None or torch.is_grad_enabled() else count
        rows = torch.arange(n)
        c0 = net.beginning(b).detach()
        draws = s.draws if torch.is_grad_enabled() else int(net.particles)
        u, ratio = lat.draw(torch.randn(n, draws, s.latent, dtype=torch.float64), code[rows, cut - 1], c0)
        part = dict(b, valid=b["valid"] & (torch.arange(length) < cut[:, None]))
        each, tails = [], []
        speed, shift = lat.effect(u)
        # every draw is one tool of its own: its evidence is not mixed with that of the others
        big = lambda t: t[:, None].expand(n, draws, *t.shape[1:]).flatten(0, 1)  # noqa: E731
        alone = dict(speed=speed.flatten()[:, None, None], shift=shift.flatten(0, 1)[:, None, None])
        evidence, last, extra = forecast.filtered(net, {k: big(v) for k, v in part.items() if k in ("valid", "gap", "regime")}, big(z),
                                                  {k: big(v) for k, v in dict(now, any=now["any"] & part["valid"]).items()}, {k: big(v) for k, v in memory.items()},
                                                  alone, filtering.start(torch.zeros(n * draws, 1, dtype=torch.float64)))
        total = evidence.sum(1).view(n, draws)
        done = cut == count
        end = torch.zeros(n, draws, dtype=torch.float64)
        if done.any():
            pick = big(done[:, None].float())[:, 0] > 0
            e = {k: big(v[:, None])[:, 0][pick] for k, v in end_of.items()}
            end = end.flatten().index_put((pick,), forecast.endpoint_tail(last[pick], extra["tail"][pick], e)).view(n, draws)
        each.append(total), tails.append(end)
        value = forecast.importance_bound(ratio, total, end, (now["any"] & part["valid"]).sum(1).double())
        w = torch.softmax(ratio + total + end, -1)
        return value + lat.cost(u), dict(sequence=float(value.detach()), ess=float((1 / w.square().sum(-1)).median()), prefix=float(cut.double().mean()))

    def learned_dynamics(self, name, rates):
        """P5b.1 and P5c: the same objective with different parts open. Memories are read again every few epochs."""
        net = self.net

        def monitor():
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(7)
                rows = [self.dynamics([self.item(u)])[1] for u in self.monitor]
            return float(np.mean([r["sequence"] for r in rows])), {}

        def new_epoch(epoch):
            if epoch % self.how.refresh == 0:
                self.forget()
            self.centre()
        net.personal.fill_(True)
        self.stage(name, rates, lambda i, _: self.dynamics(i), monitor, natural_only=True, start=True, new_epoch=new_epoch)
        self.forget()
        self.centre()
        self.forget()

    @torch.no_grad()
    def centre(self):
        """The mean effect of the memories on the rates over fixed prefixes of the fit tools goes into the base rates' meaning."""
        rows = []
        for u in self.role.fit:
            x, o = self.batch([self.item(u)]), self.stored([self.item(u)])
            on = x["inside"]
            speed = self.who(o, 1)["speed"]
            speed = speed[on] if self.net.sampling else speed[0, 0]
            rows.append((o["b_slow"][on], o["b_context"][on], o["b_common"][on] / self.facts["wear_sd"], speed, o["b_gamma"][on]))
        self.net.adjust.centre(rows)

    def P5b_1(self):
        more = {("latent.",): 1e-4} if self.settings.susceptibility in ("gaussian", "flow") else {}
        self.learned_dynamics("P5b.1", {("adjust.net.", "adjust.skip", "emission."): 1e-4, ("ref.generator.alpha", *self.controlled, "ref.grid.", "ref.emission."): 3e-5, **more})

    def P5c(self):
        more = {("latent.",): 1e-4} if self.settings.susceptibility in ("gaussian", "flow") else {}
        self.learned_dynamics("P5c", {("ref.grid.", "adjust.personal."): 1e-4, **more})
        if self.net.sampling:
            self.enough()

    @property
    def controlled(self):
        """The effect of recorded settings on the rates, where the source records them."""
        return ("ref.generator.beta",) if self.net.ref.design.controls == "regime" else ()

    def enough(self):
        """Effective draws at the forecasts of the fit tools. Under a fifth of them the forecasts use 512, and what is still missing then is
        written down as unresolved (handbook V3.7b)."""
        def look():
            self.forget()
            rows = []
            for u in self.role.fit:
                x, o = self.frozen([self.item(u)])
                rows.append(1 / o["node"][x["inside"] & x["b"]["query"]].square().sum(-1))
            return float(torch.cat(rows).median()) / int(self.net.particles)
        shares = {int(self.net.particles): look()}
        if min(shares.values()) < 0.2 and int(self.net.particles) < 512:
            self.net.particles.fill_(512)
            shares[512] = look()
        self.report["P5c"]["effective_draws"] = dict(shares=shares, collapsed=shares[int(self.net.particles)] < 0.2)
        self.forget()

    # ---- P6 --------------------------------------------------------------------------------------------------------------------
    def diagnosis(self, items):
        """L6 with everything before the wear memory frozen."""
        net, r = self.net, self.net.ref
        x, b, now, o = self.observations(items)
        p = r.progress(o["z"], dict(h=o["h"], measured=o["measured"]), o["node"], now["any"], b)
        bypass = r.bypass(b, r.adapters.scales["physical"]) * r.design.bypass
        flat = torch.cat((o["h"], r.bridge(o["z"]) * now["any"][..., None], bypass, o["gamma"].float()), -1)
        state_wear, residual = r.state_wear(flat, o["gamma"])
        v = dict(wear=p, state=dict(node=o["node"]), used=r.classes(o["gamma"]), state_wear=state_wear)
        terms = dict(progression=loss.progression(v, x["y"], b, x["weight"], self.facts, r)[0], classes=loss.classes(v, x["y"], b, x["weight"]),
                     state_wear=loss.state_wear(v, x["y"], b, x["weight"], self.facts), order=r.state_wear.order_penalty(),
                     residual=loss.reduce(residual.double().square().mean(-1), b["valid"], x["weight"]))
        value, record = loss.total(terms, dict(progression=1.0, classes=0.2, state_wear=0.1, order=0.05, residual=0.001))
        on = x["y"]["wear"].isfinite() & b["valid"]
        record["wear_mae"] = float((p["wear"] - x["y"]["wear"])[on].abs().mean()) if on.any() else None
        return value, record

    def P6a(self):
        def monitor():
            rows = [self.diagnosis([self.item(u)])[1] for u in self.monitor]
            mae, ce = np.mean([r["wear_mae"] for r in rows if r["wear_mae"] is not None]), [r["classes"] for r in rows if r["classes"] is not None]
            return float(mae) / self.facts["wear_sd"] + 0.2 * (float(np.mean(ce)) if ce else 0.0), dict(wear_mae=float(mae))
        self.stage("P6a", {WEAR: 3e-4}, lambda i, _: self.diagnosis(i), monitor)
        self.forget()

    def windows(self, items, per=8, steps=16, rng=None):
        """Forecast points and the readings that followed: up to `steps` later pass ends, in fit scales of wear.

        Returns inputs of `rollout` without paths, and y, on, offset, block of every step [N, S], the previous reading at the same
        location with its offset removed, and which steps are the first, second and fourth later visit to the location now seen."""
        x, b, now, o = self.observations(items)
        scale, offs = self.facts["wear_sd"], torch.cat((torch.zeros(1), self.net.ref.progression.offsets().detach())) / self.facts["wear_sd"]
        rows = []
        for k, i in enumerate(items):
            ends = (x["b"]["query"][k] & x["b"]["valid"][k]).nonzero()[:, 0]
            starts = ends[: x["inside"][k][ends].sum()][:-1]
            if len(starts) == 0:
                continue
            chosen = starts if rng is None or len(starts) <= per else starts[torch.from_numpy(np.sort(rng.choice(len(starts), per, replace=False)))]
            t, wear, block = x["b"]["time"][k], x["y"]["all_wear"][k], x["b"]["block"][k]
            for j in chosen.tolist():
                later = ends[ends > j][:steps]
                n = len(later)
                times = torch.cat((t[later] - t[j], t[later[-1]] - t[j] + 100.0 * torch.arange(1, steps - n + 1)))
                y, bl = torch.full((steps,), math.nan, dtype=torch.float64), torch.zeros(steps, dtype=torch.long)
                y[:n], bl[:n] = wear[later] / scale, block[later]
                last, at = torch.full((steps,), math.nan, dtype=torch.float64), torch.zeros(steps, dtype=torch.float64)
                same = [(int(e), int(block[e])) for e in ends[ends <= j].tolist()]
                for s in range(n):
                    if bl[s] > 0:
                        seen = [e for e, v in same if v == int(bl[s]) and math.isfinite(float(wear[e]))]
                        if seen:
                            last[s], at[s] = wear[seen[-1]] / scale - offs[bl[s]], o["s_common"][k, seen[-1]] / scale
                visits = [s for s in range(n) if bl[s] == block[j] and bl[s] > 0]
                rows.append(dict(item=k, at=j, times=times / 100, y=y, on=y.isfinite(), offset=offs[bl], last=last, level=at, block=bl,
                                 visit=torch.tensor([visits[v - 1] if len(visits) >= v else -1 for v in (1, 2, 4)])))
        if not rows:
            return None
        stack = {k: torch.stack([r[k] for r in rows]) for k in ("times", "y", "on", "offset", "last", "level", "block", "visit")}
        k, j = torch.tensor([r["item"] for r in rows]), torch.tensor([r["at"] for r in rows])
        who, full = self.who(o, len(items)), x["b"]["valid"].shape
        speed, shift = (who[name].expand(*full, *who[name].shape[2:])[k, j] for name in ("speed", "shift"))
        return dict(stack, k=k, h=o["s_slow"][k, j], context=o["s_context"][k, j], common=o["s_common"][k, j] / scale, log_w=o["s_log_w"][k, j], x=x, speed=speed, shift=shift,
                    controls=self.net.ref.governed(x["b"]["regime"])[0][k, j])

    def simulate(self, w, paths, seed, threshold=None, posterior=False, process=None, common=False):
        """Paths of the wear process from the joint posterior at each forecast; the phase moves with the learned generator, whose memory
        stays at its last value while simulated wear and phase change. common: every forecast uses the same random numbers."""
        net, process = self.net, self.wear if process is None else process
        g, (n, steps) = torch.Generator().manual_seed(int(seed)), w["times"].shape
        p = w["log_w"].exp()
        d, j = p.shape[1:]
        if common:
            u = torch.rand(1, paths, 1, generator=g, dtype=torch.float64) * p.sum((1, 2))[:, None, None]
            drawn = (u > p.flatten(1).cumsum(-1)[:, None]).sum(-1).clamp(max=d * j - 1)
        else:
            drawn = torch.multinomial(p.flatten(1), paths, replacement=True, generator=g)
        node, phase = drawn // j, drawn % j
        speed, shift = w["speed"].gather(1, node), w["shift"].gather(1, node[..., None].expand(-1, -1, 4))
        r = net.ref

        def phase_step(phase, level, delta, _):
            macro = torch.nn.functional.one_hot(torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])[phase], 4).double()
            wide = lambda v: v[:, None].expand(n, paths, *v.shape[1:]).flatten(0, 1)  # noqa: E731
            q = self.path_generator(wide(w["h"]), wide(w["context"]), level.flatten(), speed.flatten(), macro.flatten(0, 1), wide(w["controls"]), shift.flatten(0, 1))
            from v3.dynamics.neural_generator import advance

            row = torch.nn.functional.one_hot(phase.flatten(), 8).double()
            return advance(row, q, delta.flatten() * 100).view(n, paths, 8)
        extra = None
        if posterior:  # the training posterior also sees the next reading and how long it takes
            first = w["on"].float().argmax(1)
            rows = torch.arange(n)
            extra = torch.stack((torch.where(w["on"].any(1), (w["y"] - w["offset"])[rows, first].nan_to_num(0.0), 0.0), w["times"][rows, first]), -1).float()
        draws = noise(1 if common else n, paths, steps, g)
        if common:
            draws["count"] = torch.rand(1, paths, steps, generator=g, dtype=torch.float64)
            draws = {name: v.expand(n, *v.shape[1:]) for name, v in draws.items() if torch.is_tensor(v)}
        return rollout(process, dict(h=w["h"], context=w["context"], wear=w["common"], nodes=speed, phase=phase), None, w["times"], phase_step, draws, extra, threshold)

    def path_generator(self, h, context, wear, speed, macro, controls, shift):
        """Settings stay as they were last recorded: what a tool will cut later is not known."""
        from v3.dynamics.neural_generator import build as chain
        from v3.dynamics.neural_generator import rates

        r = self.net.ref
        g = self.net.adjust(h, context, wear, speed[:, None], macro) if self.settings.generator != "fixed" else 0.0
        lam = rates(r.generator.alpha, r.generator.beta, controls, speed[:, None], g + shift[:, None])
        return chain(lam, tuple(r.design.phases), self.net.adjust.skip if self.settings.generator == "skip" else None)[:, 0]

    def path_terms(self, items, update, evaluate=False, w=None):
        """L_path of handbook V3.7c for forecasts of these items."""
        rng = None if evaluate else np.random.default_rng([self.seed, 61, update])
        w = self.windows(items, rng=rng) if w is None else w
        if w is None or not w["on"].any():
            return None, {}
        if not self.how.locations:  # the arm that never sees which location a reading belongs to
            w = dict(w, offset=torch.zeros_like(w["offset"]), last=torch.full_like(w["last"], math.nan))
        last = dict(reading=w["last"], level=w["level"].float(), scale=max(self.facts["change_scale"] / self.facts["wear_sd"], 1e-3))
        if evaluate:
            o = self.simulate(w, 1024 if self.how.paths >= 64 else self.how.paths * 4, 5 + update)
            return self.path_scores(w, o)
        o = self.simulate(w, self.how.paths, 10**6 + update)
        aux = self.simulate(w, self.how.paths, 2 * 10**6 + update, posterior=True)
        value, record = path_loss(o, w["offset"].float(), w["y"].float().nan_to_num(0.0), w["on"], last, *self.baselines, aux=aux)
        return value, dict(record, jumps=float(o["count"].double().sum(-1).mean()))

    def path_scores(self, w, o):
        draws = o["mean"] + w["offset"][:, None].float() + o["sd"] * o["noise"].float()
        y = w["y"].float().nan_to_num(0.0)
        record, some = {}, w["on"].any(1)
        es = energy_all_pairs(draws[some][:, :256], y[some], w["on"][some])
        from v3.dynamics.stochastic_dynamics import reading_nll

        nll = reading_nll(o, w["offset"].float(), y, w["on"])
        record["energy"], record["reading"] = float(es.mean()), float(nll[some].mean())
        for v, name in enumerate((1, 2, 4)):
            at = w["visit"][:, v]
            on = at >= 0
            on[on.clone()] &= w["on"][on.nonzero()[:, 0], at[on]]
            if on.any():
                rows = on.nonzero()[:, 0]
                got = draws[rows, :, at[rows]]
                record[f"visit_{name}_mae"] = float((got.mean(1) - y[rows, at[rows]]).abs().mean()) * self.facts["wear_sd"]
                record[f"visit_{name}_still"] = float((w["common"][rows] + w["offset"][rows, at[rows]].float() - y[rows, at[rows]]).abs().mean()) * self.facts["wear_sd"]
        return torch.tensor(record["energy"] + 0.2 * record["reading"]), record

    def P6b(self):
        if self.wear is None:
            return
        if self.sampler is not None:  # the wear process itself is that of the default arm
            full = Course(self.role, self.monitor, self.settings, samplers.teacher(self.how), self.seed, self.epochs, self.log, self.disk, self.prefix, self.inner, self.held, self.places)
            self.wear.load_state_dict(full.run(keys.SIDE).wear.state_dict())
            return samplers.train(self)
        steps = lambda i, update: self.path_terms(i, update)  # noqa: E731

        def monitor():
            rows = [self.path_terms([self.item(u)], 0, evaluate=True)[1] for u in self.monitor]
            rows = [r for r in rows if r]
            return float(np.mean([r["energy"] + 0.2 * r["reading"] for r in rows])), loop.average(rows)
        self.stage("P6b", {("wear.",): 1e-4}, steps, monitor, natural_only=True, root=torch.nn.ModuleDict(dict(wear=self.wear)))

    # ---- P7 --------------------------------------------------------------------------------------------------------------------
    def P7a(self):
        """The audited residual experts around the physical forecast, on this network's frozen state: the reference branch."""
        if not self.settings.anchored:
            return
        r = self.net.ref
        r.start_experts()
        r.fit_scale([self.packed(u) for u in self.role.fit])

        def terms(items):
            x, o = self.batch(items), self.stored(items)
            keep = loss.usable(x["b"], x["y"])
            p = self.anchored(self.seen(o), x)
            return x, keep, p

        def step(items, _):
            x, keep, p = terms(items)
            return loss.total(dict(nll=loss.reduce(loss.observed(p["life"], x["y"], keep), keep, x["weight"]), correction=loss.reduce(p["correction"], keep, x["weight"])),
                              dict(nll=1.0, correction=0.001))

        def monitor():
            rows = []
            for u in self.monitor:
                x, keep, p = terms([self.item(u, v) for v in monitor_views()])
                nll = loss.observed(p["life"], x["y"], keep)
                each = [float(nll[k][keep[k]].mean()) for k in range(len(nll)) if keep[k].any()]
                rows.append(0.5 * each[0] + 0.5 * float(np.mean(each[1:])))
            return float(np.mean(rows))
        self.stage("P7a", {("ref.experts.", "ref.free_gate."): 3e-4}, step, monitor, start=True)

    @staticmethod
    def seen(o):
        """Stored results in the form of a pass."""
        out = dict(o, state={k: o[f"s_{k}"] for k in STATE if f"s_{k}" in o})
        return dict(out, who={k: o[f"who_{k}"] for k in ("speed", "log_weight", "shift")}) if "who_speed" in o else out

    def frozen(self, items):
        """Batch and stored pass, for stages that only train what reads the 160 numbers."""
        return self.batch(items), self.seen(self.stored(items))

    def P7b(self):
        """Trunk, four experts and the endpoint status; no physical forecast enters. The posterior alone weights the experts for the
        first ten epochs."""
        w, net = self.how.weights, self.net

        def new_epoch(epoch):
            net.routing.open.fill_(epoch >= min(10, self.how.ceiling("P7b") // 2))

        def step(items, _):
            x, o = self.frozen(items)
            return loss.total(*self.neural_terms(x, o, w))

        def monitor():
            opened = net.routing.open.clone()
            try:
                return self.score("N", lambda items, x: self.frozen(items)[1])
            finally:
                net.routing.open.copy_(opened)
        self.stage("P7b", {DIRECT: 2e-4}, step, monitor, new_epoch=new_epoch)
        net.routing.open.fill_(True)

    def neural_terms(self, x, o, w):
        on = x["b"]["valid"] & x["b"]["query"]
        laws = self.laws(o, x, on, router=False)
        value, known = self.nll(laws, x, on, "N")
        terms = dict(neural=loss.reduce(forecast.spread(value, on), forecast.spread(known, on), x["weight"]), risk=self.early_risk(laws, x, on, "N"))
        if laws["log_omega"] is not None:
            kl = routing.StateRouting.divergence(laws["log_omega"], o["macro"][on])
            terms["routing"] = loss.reduce(forecast.spread(kl, on), on, x["weight"])
        return terms, dict(neural=1.0, risk=w.risk, routing=w.routing)

    def P7c(self):
        from v3.training import excluded

        excluded.fit_router(self, "P7c")

    def P8a(self):
        from v3.training import excluded

        excluded.fit_usefulness(self)
        self.net.valuing.fill_(self.net.utility is not None)
        self.forget()

    # ---- P8b to P9b --------------------------------------------------------------------------------------------------------------
    def forecast_terms(self, x, o):
        """L_new on the completed law and the neural law beside it."""
        w, b = self.how.weights, x["b"]
        on = b["valid"] & b["query"]
        laws = self.laws(o, x, on)
        terms = {}
        for name, which in (("mix", "mix"), ("neural", "N")):
            value, known = self.nll(laws, x, on, which)
            terms[name] = loss.reduce(forecast.spread(value, on), forecast.spread(known, on), x["weight"])
        terms["risk"] = self.early_risk(laws, x, on, "mix")
        if laws["log_omega"] is not None:
            terms["routing"] = loss.reduce(forecast.spread(routing.StateRouting.divergence(laws["log_omega"], o["macro"][on]), on), on, x["weight"])
        if laws["part"] is not None and w.moments:
            d, basis, valid = forecast.consecutive(laws["part"], laws["mix"], b, on, o["gamma"], self.basis)
            terms["moments"] = forecast.moments(d, basis, valid, x["unit"])
        if w.revision:
            empty = self.net.branch(b, o, (False, False, False))
            other = self.laws(dict(empty, who=o["who"]), dict(x, base=crossfit.transported(x["base"], b)), on)
            info = self.justified(o, b)[on]
            terms["revision"] = forecast.withheld(laws["mix"], other["mix"], info, on, b["last_query"], x["weight"])
        weights = dict(mix=1.0, neural=w.neural, risk=w.risk, moments=w.moments, routing=w.routing, revision=w.revision)
        return terms, {k: v for k, v in weights.items() if k in terms}, laws, on

    def justified(self, o, b):
        """I_t: how much of a revision the arrived sources explain, from predicted value and integrity, without gradient."""
        if "value" not in o:
            return torch.zeros_like(b["time"])
        u = self.net.utility.location(o["value"]).detach().double()
        return loss.evidence(u, o["trust"].detach(), b["latest"] > b["last_query"][..., None], 1.0)

    def joint(self, name, rates, everything, frozen=True, start=True, accept=None):
        """P8b, P8c (L_new) and P9a, P9b (L_joint). Two passes with two owners (handbook 10): the forecasts read the state through the
        differentiable filter, so they train the observation; the likelihood reads the same observation and memories as fixed numbers, so
        it trains the state model and nothing before it."""
        def step(items, update):
            return self.combine(*self.joint_terms(items, update, name, everything, frozen), name)
        self.stage(name, rates, step, self.score, start=start, accept=accept)
        self.forget()

    def joint_terms(self, items, update, name="P9b", everything=True, frozen=False):
        """({term: value}, {term: weight}) of one step of these stages."""
        w, net = self.how.weights, self.net
        x, o = self.learn(items, SEQUENCE.index(name) * 10**6 + update, frozen)
        terms, weights, laws, on = self.forecast_terms(x, o)
        if name == "P8b" and w.agreement:
            value, known = structural.disagreement(self, laws, o, on)
            terms["agreement"], weights["agreement"] = loss.reduce(forecast.spread(value, on), forecast.spread(known, on), x["weight"]), w.agreement
        if name == "P8c" or everything:
            terms["innovation"] = loss.reduce(o["surprise"].double(), o["any"] & x["b"]["valid"], x["weight"])
            weights["innovation"] = w.innovation if everything else w.innovation_first
        if everything:
            v = self.view(o, x)
            keep = loss.usable(x["b"], x["y"])
            inside = dict(x["b"], valid=x["inside"])
            source = self.source_terms(v, x, keep)
            terms.update(integrity=source["integrity"], diversity=source["diversity"], progression=loss.progression(v, x["y"], inside, x["weight"], self.facts, net.ref)[0],
                         classes=loss.classes(v, x["y"], inside, x["weight"]), state_wear=loss.state_wear(v, x["y"], inside, x["weight"], self.facts),
                         order=net.ref.state_wear.order_penalty(), robust=self.unmoved(laws["mix"], on, x, items, "mix"), divergence=self.spread_cost(x),
                         sequence=self.sequence_term(x, o), path=self.path_term(items, update))
            weights.update({k: getattr(w, k) for k in ("integrity", "diversity", "progression", "classes", "state_wear", "order", "robust", "divergence", "sequence", "path")})
        return terms, weights

    def combine(self, terms, weights, name):
        value, record = loss.total(terms, weights)
        if self.how.combine == "sum":
            return value, record
        from v3.training import balance

        return balance.combine(self, terms, weights, name, record)

    def sequence_term(self, x, o):
        """L5 of the undamaged streams in the batch, with the memories of this pass as fixed numbers."""
        only = x["natural"].nonzero()[:, 0]
        if len(only) == 0:
            return None
        whole = dict(x["b"], valid=x["inside"])
        memory = {k: v[only] for k, v in self.remembered(o, whole).items()}
        b, end, z = {k: v[only] for k, v in whole.items() if torch.is_tensor(v)}, {k: v[only] for k, v in x["end"].items()}, o["z"][only].detach()
        if self.net.sampling:
            return self.sampled(end, b, self.net.ref.direct(b), z, memory)[0]
        who = self.net.people(len(only))
        evidence, last, extra = forecast.filtered(self.net, b, z, self.net.ref.direct(b), memory, who, filtering.start(who["log_weight"][:, 0]))
        return forecast.sequence(self.net, b, evidence, last, extra, end, len(self.role.fit))[0]

    def path_term(self, items, update):
        """L_path of the frozen wear process: it trains the generator that moves its phases."""
        if self.wear is None:
            return None
        natural = [i for i in items if i.natural]
        flags = [p.requires_grad for p in self.wear.parameters()]
        self.wear.requires_grad_(False)
        try:
            value = self.path_terms(natural, 3 * 10**6 + update)[0]
        finally:
            for p, f in zip(self.wear.parameters(), flags):
                p.requires_grad_(f)
        return value if value is not None and value.requires_grad else None

    def fit_basis(self):
        times, entropies = [], []
        for u in self.role.fit:
            x, o = self.frozen([self.item(u)])
            on = x["b"]["valid"] & x["b"]["query"]
            g = o["gamma"][on]
            times.append(torch.log1p(x["b"]["time"][on] / 100)), entropies.append(-(g * g.clamp_min(1e-300).log()).sum(-1))
        self.basis = forecast.entropy_scale(times, entropies)

    def P8b(self):
        self.fit_basis()
        self.joint("P8b", {("ref.attention.", "memory.gain.", *DIRECT): 1e-4}, everything=False)

    def P8c(self):
        self.joint("P8c", {("memory.",): 1e-4}, everything=False)

    def P9a(self):
        self.joint("P9a", {(*DYNAMICS, *self.controlled, *self.sampler_parts): 1e-4, ("adjust.personal.",): 1e-4, (*WEAR, *DIRECT): 2e-4}, everything=True)

    @property
    def sampler_parts(self):
        return ("latent.",) if self.net.latent is not None else ()

    def P9b(self):
        before = next((h["monitor_rank"] for h in self.report.get("P9a", {}).get("history", ()) if "monitor_rank" in h), None)

        def kept(record):
            """Refuses an epoch whose observations have collapsed to under half of the directions they had before P9."""
            return before is None or record["rank"] >= 0.5 * before
        rates = {ADAPT: 3e-5, (*FUSION, "graph.", "memory."): 1e-4, (*DYNAMICS, *self.controlled, *self.sampler_parts): 1e-4, ("adjust.personal.",): 1e-4, (*WEAR, *DIRECT): 2e-4}
        if self.net.encoders is not None:
            rates[("encoders.mixes.",)] = 3e-5
            rates[tuple(n for n, _ in self.net.named_parameters() if n.startswith("encoders.tails.") and (".a." in n or ".b." in n))] = 2e-6
        self.rest(False)
        self.joint("P9b", rates, everything=True, frozen=False, accept=kept)
        self.rest(), self.forget()

    def P9c(self):
        from v3.training import excluded

        excluded.fit_router(self, "P9c")

    # ---- teachers ------------------------------------------------------------------------------------------------------------------
    def without(self, tools, until):
        """The same recipe on the other fit tools, for fixed numbers of epochs, up to stage `until`."""
        role = apart(self.role, tuple(v for v in self.role.fit if v not in tools))
        return Course(role, (), self.settings, self.how, self.seed, dict(TEACHER), lambda *_: None, self.disk, self.prefix, inner=True, places=self.places).run(until)

    def describe(self):
        return dict(self.net.describe(), how=asdict(replace(self.how, ceilings=tuple(self.how.ceilings))), fit=self.role.fit, monitor=self.monitor, seed=self.seed)


class Elsewhere(RuntimeError):
    """This stage belongs to another kind of device."""


def held_out(fit, seed):
    """The two tools that a latent router learns from: no stage before it sees them."""
    return tuple(sorted(np.random.default_rng([seed, 91]).permutation(fit)[: 2].tolist()))


def parted(role, monitor, s, seed, held=()):
    """(role, held): an arm whose router reads the trunk itself gives up two fit tools for it."""
    if s.branch_routing != "latent" or held:
        return role, tuple(held)
    held = held_out(role.fit, seed)
    return apart(role, tuple(u for u in role.fit if u not in held), monitor), held


def apart(role, tools, monitor=()):
    """The role that knows the outcomes of `tools`, and of the tools that choose its epochs, and of no other."""
    from v21.training.usefulness import restrict

    known = (*tools, *(u for u in monitor if u in role.labels.tails))
    return type(role)(role.source, tools, restrict(role.labels, known, role.source.series), role.kind, role.seed, role.size, role.noise, role.families, role.inputs)


def plain(x):
    """Reports hold only what the strict reader of stored results accepts."""
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    return x.item() if isinstance(x, np.generic) else x.tolist() if isinstance(x, np.ndarray) else x


def moved(before, net):
    """Relative change of every top-level part during a stage, and how many of its numbers changed at all."""
    rows = {}
    for n, p in net.named_parameters():
        k = ".".join(n.split(".")[:2]) if n.startswith("ref.") else n.split(".")[0]
        r = rows.setdefault(k, [0.0, 0.0, 0, 0])
        d = p.detach() - before[n]
        r[0] += float(d.double().square().sum())
        r[1] += float(before[n].double().square().sum())
        r[2] += int((d != 0).sum())
        r[3] += p.numel()
    return {k: dict(relative=math.sqrt(a) / (math.sqrt(b) + 1e-8), updated=c / max(1, n), size=n) for k, (a, b, c, n) in rows.items() if c}
