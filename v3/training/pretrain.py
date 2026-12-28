"""Stages P1 to P3 of V3 (V3 handbook 5 and 10): the V2.1 pretraining with its masks, detrending and pairs, plus reconstruction of one
family from the others, the divergence of the stochastic adapter and a joint forecast of three future representations."""
import copy

import numpy as np
import torch
from torch import nn

from v3 import device
from v3.adapters.stochastic import StochasticFactors, divergence
from v3.objectives.predictive import HORIZONS, JointFuture, LeaveOneOut
from v3.training import loop
from v21.objectives.pretrain import ahead
from v21.training import pretrain as reference

RATES = dict(low_rank=dict(P1=1e-5, P2=5e-6), mix=dict(P1=3e-4, P2=1e-4), opened=dict(P1=2e-6, P2=2e-6))
WARM_EPOCHS, DIVERGENCE = 10, 0.001


class Group(nn.Module):
    """Parameters that live in another module, trained along with a stage at their own rate."""

    def __init__(self, parameters, rate, owner):
        super().__init__()
        self.values, self.rate, self.owner = nn.ParameterList(parameters), rate, [owner]

    def train(self, mode=True):
        self.owner[0].train(mode)
        return super().train(mode)


class Passes(reference.Passes):
    """The table of passes; with adaptive encoders its features are recomputed for the rows of every update."""

    def __init__(self, role, tools, refresh=None, find=None):
        super().__init__(role, tools)
        self.refresh, self.last = refresh, (None, None, None)
        if refresh is not None:
            from v3.encoders.releases import passes

            self.data["release"] = passes(role, self.tools, self.n, find)

    def at(self, index):
        """Two terms of one update that ask for the same rows share one run of the encoders."""
        if self.refresh is None:
            return super().at(index)
        if self.last[0] is not index or self.last[1] != torch.is_grad_enabled():
            self.last = (index, torch.is_grad_enabled(), self.refresh(super().at(index)))
        return self.last[2]


class Pretraining(reference.Pretraining):
    def __init__(self, course, plan):
        """course: owns the network, the role, the encoders' store and the place for unfinished stages."""
        c, h = course, course.how
        self.course, self.model, self.extras = c, c.net, tuple(h.extras)
        self.refresh = None if c.net.encoders is None else lambda x: c.net.encoders.passes(x, c.prefix)
        old = reference.Passes
        reference.Passes = lambda *a: Passes(*a, refresh=self.refresh, find=getattr(c.prefix, "places", None))
        try:
            super().__init__(c.net.ref, c.role, c.monitor, plan, c.seed, c.epochs)
        finally:
            reference.Passes = old
        self.learned_gap, self.diagonal, self.epoch_scores, self.updates = h.learned_gap, h.diagonal, [], 0

    # ---- stages that survive an interruption -----------------------------------------------------------------------------
    def run(self, log=print):
        """P1, P2, P3. What each of them leaves is kept until all three are done, so a restart repeats none of them."""
        saver = self.course.disk.saver(self.course.keys["P3"], "steps")
        done = (saver.load() if saver else None) or dict(report={"facts": self.facts}, stages=[])
        if not done["stages"]:
            done["report"]["before"] = self.probe()
        with torch.random.fork_rng(devices=[]):
            for stage in ("P1", "P2", "P3"):
                if stage == "P2" and "first" not in done:  # after P1, whether or not P1 and P2 run
                    done["first"] = {k: copy.deepcopy(m.state_dict()) for k, m in self.course.fronts().items()}
                if stage not in self.plan.stages or stage in done["stages"]:
                    continue
                if done["stages"]:
                    self.restore(done)
                self.course.rest(stage == "P3")  # the encoders do not learn in P3
                torch.manual_seed(1000 + 10 * self.seed + int(stage[1]))
                self.updates, self.epoch_scores = 0, []
                done["report"][stage] = getattr(self, stage)(log)
                done["report"][stage]["probe"] = self.probe()
                done["stages"].append(stage)
                done["net"] = copy.deepcopy(self.model.state_dict())
                done["parts"] = {k: copy.deepcopy(getattr(self, k).state_dict()) for k in ("decoders", "cross") if hasattr(self, k)}
                if saver:
                    saver.save(done)
        if done["stages"]:
            self.restore(done)
        self.after_first = device.here(done["first"])     # read from the side file after an interruption
        return done["report"]

    def restore(self, done):
        from v21.objectives import pretrain as loss

        self.model.load_state_dict(done["net"])
        for k, make in dict(decoders=loss.Decoders, cross=lambda: LeaveOneOut(self.learned_gap)).items():
            if k in done["parts"]:
                if not hasattr(self, k):
                    setattr(self, k, make())
                getattr(self, k).load_state_dict(done["parts"][k])

    def stage(self, name, allowed, extra, step, monitor, log, after=None):
        """`v21.training.pretrain.Pretraining.stage` on the loop that can be interrupted."""
        c, plans = self.course, {}
        per = self.per_epoch()

        def go(update, planned):
            epoch, i = divmod(update, per)
            if epoch not in plans:
                plans.clear()
                plan = reference.epoch_plan(self.fit.count, self.seed, epoch)
                plans[epoch] = c.role.thin(plan, np.random.default_rng([self.seed, 33, epoch])) if hasattr(c.role, "thin") else plan
            rng = torch.Generator().manual_seed(int(np.random.default_rng([self.seed, 32, int(name[1]), update]).integers(2**31)))
            self.updates = update
            return step(plans[epoch][i], rng, update / max(1, planned))
        allowed = {n: r for n, r in allowed.items() if not c.fixed("ref." + n)}
        fixed = None if self.epochs is None else dict(c.how.ceilings).get(name, self.epochs[name])
        teacher = name == "P3"

        def get():
            return dict(scores=self.epoch_scores, teacher=self.teacher.module.state_dict() if teacher else None)

        def put(got):
            self.epoch_scores = got["scores"]
            if teacher:
                self.teacher.module.load_state_dict(got["teacher"])
        return loop.run(name, self.net, allowed, go, per, c.how.ceiling(name), c.judged(monitor) if self.watch and fixed is None else None, epochs=fixed, extra=extra, after=after,
                        log=log, saver=c.disk.saver(c.keys["P3"], name), carry=(get, put))

    def per_epoch(self):
        return max(-(-c // reference.ANCHORS) for c in self.fit.count)

    def names(self, *starts):
        """The stochastic adapter replaces the linear maps of a family, under its own name."""
        if isinstance(self.net.factors, StochasticFactors):
            starts = tuple(dict.fromkeys(s.replace("factors.shared.", "factors.refine.") for s in starts))
        return [n for n in super().names(*starts) if not n.startswith("factors.refine.2")]  # the report's map stays with its projection

    # ---- added terms ---------------------------------------------------------------------------------------------------
    def crossed(self, x, generator, sample=True):
        """Mean of a family from the shared parts of the others, and the divergence of the adapter's distributions."""
        net, f = self.net, self.net.factors
        stochastic = isinstance(f, StochasticFactors)
        z = reference.encode(net, x)["pooled"]
        shared, kl = [], []
        for m in range(3):
            on = x["fresh"][..., m]
            noise = torch.randn(z[:, :, m].shape, generator=generator) if stochastic and sample else None
            s = (f.parts(m, z[:, :, m], noise) if stochastic else f(m, z[:, :, m]))[0]
            shared.append(f.norm[m](s))
            if stochastic and m < 2:
                kl.append(divergence(*f.refine[m].law(z[:, :, m]), on))
        on = x["fresh"].flatten(0, 1)
        if stochastic:
            f.seen.clear()
        told, known = net.governed(x["regime"].flatten(0, 1))
        context = net.operating.measured(told.float(), known)
        legal = torch.ones(len(on), 3, 3, dtype=torch.bool)  # the report's summary never holds its force clause, so no ancestry is shared
        value = None
        if "cross" in self.extras:
            value = self.cross(torch.stack(shared, 2).flatten(0, 1), on, context, x["gap"].flatten().float(), z.detach().flatten(0, 1), legal)
        return value, torch.stack(kl).mean() if kl and "divergence" in self.extras else None

    def warm(self, update):
        return DIVERGENCE * min(1.0, update / (WARM_EPOCHS * self.per_epoch()))

    def add(self, loss, record, x, generator, weight, kl_weight, sample=True):
        value, kl = self.crossed(x, generator, sample)
        for name, term, w in (("cross_family", value, weight), ("divergence", kl, kl_weight)):
            record[name] = None if term is None else float(term.detach())
            if term is not None:
                loss = w * term if loss is None else loss + w * term
        return loss, record

    def groups(self, stage):
        """Encoder parameters that learn in this stage, as extra parts of the optimizer."""
        e = self.model.encoders
        if e is None or e.level == "E0":
            return []
        got = e.groups()
        if e.level == "E2":
            got["opened"] = [p for t in e.tails.values() if t.adapt for p in t.original(2)]
            for p in got["opened"]:
                p.requires_grad_(True)  # in the optimizer from the start; without a gradient until its epoch, so untouched
        return [(f"encoder_{k}", Group(v, RATES[k][stage], e)) for k, v in got.items() if v]

    def gradual(self, update):
        """E2: the last block opens after ten epochs, the one before after twenty if the monitored error has fallen since then."""
        e = self.model.encoders
        if e is None or e.level != "E2":
            return
        epoch, s = update // self.per_epoch(), self.epoch_scores
        better = len(s) >= 20 and min(s[10:20]) < s[9] if self.watch else False
        for t in e.tails.values():
            if t.adapt:
                last, both = {id(p) for p in t.original(1)}, t.original(2)
                for p in both:
                    p.requires_grad_(epoch >= 10 if id(p) in last else epoch >= 20 and better)

    # ---- stages --------------------------------------------------------------------------------------------------------
    def P1(self, log):
        from v21.objectives import pretrain as loss

        self.decoders, self.cross = loss.Decoders(), LeaveOneOut(self.learned_gap)
        self.cross.rate = 3e-4
        allowed = dict.fromkeys(self.names("adapters.", "factors.shared.0", "factors.shared.1", "factors.norm.0", "factors.norm.1"), 3e-4)

        def step(index, generator, _):
            self.gradual(self.updates)
            value, record = self.first(self.fit, index, generator)
            return self.add(value, record, self.fit.at(index), generator, 0.2, self.warm(self.updates))

        def monitor():
            total, record = zip(*(self.first(self.watch, self.watch.everything(), torch.Generator().manual_seed(k)) for k in range(4)))
            extra, _ = self.crossed(self.watch.at(self.watch.everything()), torch.Generator().manual_seed(9), sample=False)
            score = float(sum(total) / 4) + (0.0 if extra is None else 0.2 * float(extra))
            self.epoch_scores.append(score)
            return score, loop.average(record)
        return self.stage("P1", allowed, [("decoders", self.decoders), ("cross", self.cross), *self.groups("P1")], step, monitor, log)

    def P2(self, log):
        if not hasattr(self, "cross"):
            self.cross = LeaveOneOut(self.learned_gap)
        self.cross.rate = 3e-4
        base = self.stage

        def stage(name, allowed, extra, step, monitor, log):
            def more(index, generator, share):
                value, record = step(index, generator, share)
                return self.add(value, record, self.fit.at(index), generator, 0.1, DIVERGENCE)
            return base(name, allowed, [*extra, ("cross", self.cross), *self.groups("P2")], more, monitor, log)
        self.stage = stage
        try:
            return super().P2(log)
        finally:
            del self.stage

    def futures(self, table, clock):
        """Memory, context and gap at every pass, and what the clock does not explain of the change of the teacher's shared summary
        over the next one, two and four passes."""
        x = table.at(table.everything())
        s, on = reference.summary(reference.encode(self.net, x, (0, 1)), x)
        with torch.no_grad():
            t, still = reference.summary(reference.encode(self.teacher.module, x, (0, 1)), x)[0], clock(x["time"], x["gap"])
            y = torch.stack([t.roll(-h, 1) - t - still[:, :, j] for j, h in enumerate(HORIZONS)], 2)
        ok = torch.stack([ahead(on, h) for h in HORIZONS], 2)
        told, known = self.net.governed(x["regime"])
        return self.predictor.gru(s)[0], self.net.operating.measured(told.float(), known), x["gap"].float(), y, ok, on

    def third(self, table, clock, index, record=True):
        value, row = super().third(table, clock, index)
        if "joint" in self.extras:
            memory, context, gap, y, ok, on = self.futures(table, clock)
            if index is not None:
                on = on & torch.zeros_like(on).scatter_reduce(1, index.clamp_min(0), index >= 0, "amax")
            more = self.joint.loss(memory[on], context[on], gap[on], y[on], ok[on]) if on.any() else None
            if more is not None:
                value, row["joint"] = 0.2 * more if value is None else value + 0.2 * more, float(more.detach())
            if index is None and on.any():
                row.update({f"joint_{k}": v for k, v in self.joint.report(memory[on], context[on], gap[on], y[on], ok[on]).items()})
        for f in (self.net.factors, self.teacher.module.factors if hasattr(self.teacher.module, "factors") else None):
            if isinstance(f, StochasticFactors):
                f.seen.clear()  # no divergence is asked for here
        return value, row

    def P3(self, log):
        self.joint = JointFuture(32, joint=not self.diagonal, learned_gap=self.learned_gap)
        self.joint.rate, base = 1e-4, self.stage

        def stage(name, allowed, extra, step, monitor, log, after=None):
            def watch():
                score, row = monitor()
                return (row["joint"], dict(row, ratio=score)) if row.get("joint") is not None else (score, row)
            return base(name, allowed, [*extra, *([("joint", self.joint)] if "joint" in self.extras else [])], step, watch, log, after=after)
        self.stage = stage
        try:
            return super().P3(log)
        finally:
            del self.stage
