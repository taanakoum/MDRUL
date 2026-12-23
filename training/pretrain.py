"""Pretraining stages S1a, S1b, S2 and S3 inside one role (guide 5). Real runs need the owner's approval.

Called by the trainer after scales are fitted. Only fit tools give gradients; the monitor tool chooses the epoch with fixed
masks and pairs. Temporary heads live here and vanish afterwards, so the model used later is the ordinary one.
"""
import copy
import math

import numpy as np
import torch
from torch import nn
from wp05.replay import View
from wp09 import train as wp09

from models.decomposition import redundancy
from objectives import contrastive, vicreg
from objectives.masked_features import MaskedForce, hide
from objectives.temporal import NextPass, Teacher

CEILING = {"S1a": 50, "S1b": 50, "S2": 40, "S2_same": 40, "S2_wear": 40, "S3": 30, "S3_unordered": 30}
# S2: passes close in time share the target; S2_same: only the same pass; S2_wear: passes close in measured wear
NATURAL = View("physical")
WEAR_WIDTH = 10.0  # um, about the noise of one wear reading


def pool(evidence, kind, tokens, mask):
    """WP05's two-query pooling of one modality, averaged. Events without tokens give zeros."""
    on = mask.any(-1)
    out = tokens.new_zeros((len(tokens), 64))
    if on.any():
        q = evidence.queries[kind].expand(int(on.sum()), -1, -1)
        a = evidence.pool[kind](q, tokens[on], tokens[on], key_padding_mask=~mask[on], need_weights=False)[0]
        out[on] = evidence.pool_norm[kind](q + a).mean(-2)
    return out


def flat(b, keep):
    """Selected events of one packed tool as a flat batch."""
    return {k: ({q: v[0, keep] for q, v in x.items()} if isinstance(x, dict) else x[0, keep]) for k, x in b.items()}


def encode(evidence, b, kinds="FI"):
    """Pooled 64-wide vector and presence per modality of a flat batch."""
    out = evidence.adapters(b["x"]["F"], b["mask"]["F"], b["x"]["I"], b["mask"]["I"], b["x"]["T"], b["mask"]["T"], b["physical"],
                            b["physical"].isfinite(), b["reference"], b["axes"])
    return {k: (pool(evidence, m, *out[name]), out[name][1].any(-1)) for m, (k, name) in
            enumerate((("F", "force"), ("I", "image"), ("T", "text"))) if k in kinds}


class Pretrain:
    def __init__(self, stages, mild=None):
        """mild: {event key: [light variants of the photo tokens, 4 x 9 x 384]} for S1b."""
        if not set(stages) <= set(CEILING):
            raise ValueError(f"unknown stage in {stages}")
        self.stages, self.mild, self.report = stages, mild, {}

    def __call__(self, fit):
        self.fit, self.evidence = fit, fit.evidence
        for stage in self.stages:
            self.run(stage)
        fit.history["pretraining"] = self.report

    # ---- one stage ------------------------------------------------------------------------------------------------
    def run(self, stage):
        fit, e = self.fit, self.evidence
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(1000 + fit.seed)
            self.extra = {"S1a": MaskedForce, "S1b": lambda: nn.Linear(64, 32), "S3": NextPass, "S3_unordered": NextPass}.get(stage, Aligner)().to(fit.device)
        trained = [(m, 3e-4 if stage.startswith("S1") else 1e-4) for m in (e.adapters,)] + \
                  [(Pool(e), 3e-4 if stage.startswith("S1") else 1e-4)]
        if not stage.startswith("S1"):
            if e.parts is None:
                raise ValueError(f"{stage} needs the shared projection (an arm with attention or a private part)")
            trained.append((e.parts, 1e-4 if stage.startswith("S3") else 3e-4))
        trained.append((self.extra, 3e-4))
        self.teacher = Teacher(Student(e)) if stage.startswith("S3") else None
        steps = math.ceil(len(fit.fit_tools) / wp09.P["tools_per_update"])
        opt, schedule = wp09.optimizer(trained, CEILING[stage] * steps)
        epochs = CEILING[stage] if fit.epochs is None else fit.epochs[stage]
        best, state, since, scores, curve = math.inf, None, 0, [], []
        for epoch in range(epochs):
            e.train()
            order = list(np.random.default_rng([fit.seed, epoch, 77]).permutation(fit.fit_tools))
            for i in range(0, len(order), 2):
                losses = [v for u in order[i: i + 2] for v in [self.loss(stage, u, epoch)] if v is not None]
                if losses:
                    curve.append(wp09.update(opt, schedule, torch.stack(losses).mean()))
                    if self.teacher:
                        self.teacher.update(Student(e))
            e.eval()
            if fit.monitor_tools:
                with torch.no_grad():
                    scores.append(float(np.mean([float(self.loss(stage, u, -1)) for u in fit.monitor_tools])))
                if scores[-1] < best - 1e-12:
                    best, state, since = scores[-1], (copy.deepcopy(e.state_dict()), copy.deepcopy(self.extra.state_dict())), 0
                else:
                    since += 1
                    if since >= wp09.P["patience"]:
                        break
        if state:
            e.load_state_dict(state[0])
            self.extra.load_state_dict(state[1])
        self.report[stage] = dict(best_epoch=int(np.argmin(scores)) + 1 if scores else epochs, monitor=scores, curve=curve,
                                  checks=self.checks(stage))
        fit.history[stage] = dict(best_epoch=self.report[stage]["best_epoch"], monitor=scores)
        self.extra = self.teacher = None

    def tool(self, u):
        return self.fit.batch([u], [self.fit.replay(u, NATURAL)])

    def loss(self, stage, u, epoch):
        """One tool, all its passes. epoch -1 is the monitor's fixed version."""
        fit, e, b = self.fit, self.evidence, self.tool(u)
        rng = torch.Generator().manual_seed(abs(hash_int(fit.seed, epoch, u)))
        if stage == "S1a":
            return self.masked(b, rng)[0]
        if stage == "S1b":
            return self.relit(u, b, rng)
        if stage.startswith("S2"):
            out = self.aligned(u, b, stage)
            keep = self.masked(b, rng, self.extra.force)[0]  # the first stage's tasks go on, so its features survive
            if self.mild:
                keep = keep + self.relit(u, b, rng, self.extra.photo)
            return (0.0 if out is None else out) + 0.2 * keep
        summary, times = self.summary(e, b)
        with torch.no_grad():
            target = self.summary(self.teacher.module.evidence, b)[0]
        ahead = self.extra(summary, target)[0]
        aligned = self.aligned(u, b)
        gap = 0.1 * fit.assets.life_s
        order = 0.0 if stage == "S3_unordered" else 0.1 * self.extra.ordering(summary, times, gap)
        return ahead + order + (0.0 if aligned is None else 0.2 * aligned)

    def masked(self, b, rng, head=None):
        x = flat(b, (b["mask"]["F"][0].any(-1).any(-1)).nonzero().flatten())
        valid = x["mask"]["F"] & x["axes"][..., None]
        return (head or self.extra)(self.evidence, pool, x, hide(valid.cpu(), rng).to(valid.device))

    def relit(self, u, b, rng, head=None):
        rows = [(j, self.mild[p.event]) for j, p in enumerate(self.fit.replay(u, NATURAL)) if p.event in self.mild]
        x = flat(b, torch.tensor([j for j, _ in rows], device=b["times"].device))
        views = []
        pick = torch.stack([torch.randperm(4, generator=rng)[:2] for _ in rows])
        for side in range(2):
            tokens = torch.stack([torch.as_tensor(v[int(pick[i, side])]) for i, (_, v) in enumerate(rows)]).to(b["times"].device)
            views.append((head or self.extra)(encode(self.evidence, {**x, "x": {**x["x"], "I": tokens}}, "I")["I"][0]))
        return vicreg.loss(*views)

    def passes(self, b):
        """(force event, photo event) pairs of the same pass."""
        op = b["operation"][0]
        fresh = [b["mask"][k][0].flatten(1).any(-1) for k in "FI"]
        photo = {int(op[j]): j for j in fresh[1].nonzero().flatten().tolist()}
        return [(j, photo[int(op[j])]) for j in fresh[0].nonzero().flatten().tolist() if int(op[j]) in photo]

    def shared(self, evidence, b, rows, kind):
        x = flat(b, torch.tensor(rows, device=b["times"].device))
        z = encode(evidence, x, kind)[kind][0]
        return evidence.parts.shared["FIT".index(kind)](z), z

    def aligned(self, u, b, stage="S2"):
        pairs, wear = self.passes(b), stage == "S2_wear"
        trace = self.fit.replay(u, NATURAL)
        if wear:
            pairs = [p for p in pairs if trace[p[0]].event in self.fit.labels.wear]
        if len(pairs) < 2:
            return None
        (f, zf), (i, zi) = self.shared(self.evidence, b, [p[0] for p in pairs], "F"), self.shared(
            self.evidence, b, [p[1] for p in pairs], "I")
        times = b["times"][0, [p[0] for p in pairs]]
        position = torch.tensor([self.fit.labels.wear[trace[p[0]].event] for p in pairs], device=times.device) if wear else times
        width = WEAR_WIDTH if wear else None if stage == "S2_same" else 3 * float(times.diff()[times.diff() > 0].median())
        tau = contrastive.temperature(self.extra.raw if isinstance(self.extra, Aligner) else torch.zeros((), device=times.device))
        value = contrastive.loss(f, i, position, tau, width)[0]
        if self.evidence.parts.private is not None:
            s = torch.stack((f, i, torch.zeros_like(f)), 1)[None]
            v = torch.stack((self.evidence.parts.private[0](zf), self.evidence.parts.private[1](zi), zf.new_zeros(len(f), 16)), 1)[None]
            on = torch.tensor([True, True, False], device=times.device).expand(1, len(f), 3)
            value = value + 0.05 * redundancy(s, v, on)
        return value

    def summary(self, evidence, b):
        """Mean shared part of the force and newest earlier photo at each pass end that has force."""
        pairs, force = dict(self.passes(b)), b["mask"]["F"][0].flatten(1).any(-1).nonzero().flatten().tolist()
        f, _ = self.shared(evidence, b, force, "F")
        photos = b["mask"]["I"][0].flatten(1).any(-1).nonzero().flatten().tolist()
        out = []
        if photos:
            i, _ = self.shared(evidence, b, photos, "I")
        for n, j in enumerate(force):
            before = [k for k, q in enumerate(photos) if q < j]
            out.append((f[n] + i[before[-1]]) / 2 if before else f[n])
        return torch.stack(out), b["times"][0, force]

    @torch.no_grad()
    def checks(self, stage):
        """Against the trivial solution of each stage, on the monitor tool (or the fit tools in a refit)."""
        rows = []
        for u in self.fit.monitor_tools or self.fit.fit_tools:
            b = self.tool(u)
            if stage == "S1a":
                a, zero = self.masked(b, torch.Generator().manual_seed(1))
                rows.append(dict(loss=float(a), training_mean=float(zero)))
            elif stage.startswith("S3"):
                s, _ = self.summary(self.evidence, b)
                a, still = self.extra(s, self.summary(self.teacher.module.evidence, b)[0])
                rows.append(dict(loss=float(a), persistence=float(still), effective_rank=vicreg.effective_rank(s)))
            else:
                pairs = self.passes(b)
                z = encode(self.evidence, flat(b, torch.tensor([p[1] for p in pairs])), "I")["I"][0]
                rows.append(dict(effective_rank=vicreg.effective_rank(z), variance=float(z.var(0).mean())))
                if stage.startswith("S2") and len(pairs) > 1:
                    f, i = (self.shared(self.evidence, b, [p[k] for p in pairs], "FI"[k])[0] for k in (0, 1))
                    rows[-1].update(retrieval=contrastive.retrieval(f, i), chance=1 / len(pairs))
        return rows


class Aligner(nn.Module):
    """Temporary parts of S2: the temperature and the heads of the first stage's tasks."""

    def __init__(self):
        super().__init__()
        self.force, self.photo = MaskedForce(), nn.Linear(64, 32)
        self.raw = nn.Parameter(torch.zeros(()))


class Pool(nn.Module):
    """The pooling parameters of the evidence module, as one group for the optimizer."""

    def __init__(self, evidence):
        super().__init__()
        self.queries, self.pool, self.pool_norm = evidence.queries, evidence.pool, evidence.pool_norm


class Student(nn.Module):
    def __init__(self, evidence):
        super().__init__()
        self.evidence = evidence


def hash_int(*parts):
    import hashlib

    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:7], "big")
