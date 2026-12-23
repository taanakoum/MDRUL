"""Adaptation of a trained model to one new tool from a few wear readings of its own past (guide 13.2).

L0 nothing; L1 a constant wear offset; L2 input adapters; L3 adapters and reliability; L4 low-rank change of fusion
attention. L5 (LoRA on an encoder) needs the owner's approval and is refused.

The support is the tool's earliest wear readings. Two passes after it are skipped, later ones are scored. Results on a
tool that supplied support are personalised forecasts, never unseen-tool results.
"""
import copy

import numpy as np
import torch
from torch import nn
from torch.nn.utils import parametrize
from wp05.replay import View

from models.wear import wear_loss
from training.refit import restore

LEVELS = ("L0", "L1", "L2", "L3", "L4")
GAP = 2  # passes left out between support and scored passes, as in WP09's own diagnostic
RANK, ALPHA, DROPOUT = 4, 8, 0.05
GRID = [(steps, prox) for steps in (5, 20, 50) for prox in (0.01, 0.1, 1.0)]


class LowRank(nn.Module):
    """W + (alpha / r) B A on the query and value rows of an attention weight. B starts at zero, so nothing changes at first."""

    def __init__(self, weight, rows, generator):
        super().__init__()
        self.rows = rows
        self.a = nn.Parameter(torch.randn(RANK, weight.shape[1], generator=generator) / RANK**0.5)
        self.b = nn.Parameter(torch.zeros(len(rows), RANK))
        self.drop = nn.Dropout(DROPOUT)

    def forward(self, w):
        return w.index_add(0, self.rows, ALPHA / RANK * self.b @ self.drop(self.a))


def attach(evidence, seed=0):
    """Adds low-rank parts to every fusion attention; returns them."""
    g, parts = torch.Generator().manual_seed(seed), []
    for m in list(evidence.modules()):
        if isinstance(m, nn.MultiheadAttention) and m.in_proj_weight is not None:
            d = m.embed_dim
            part = LowRank(m.in_proj_weight, torch.cat((torch.arange(d), torch.arange(2 * d, 3 * d))), g)
            parametrize.register_parametrization(m, "in_proj_weight", part)
            parts.append(part)
        elif type(m).__name__ == "HistoricalAttention":
            for layer in (m.q, m.v):
                part = LowRank(layer.weight, torch.arange(layer.weight.shape[0]), g)
                parametrize.register_parametrization(layer, "weight", part)
                parts.append(part)
    return nn.ModuleList(parts)


def split(trace, wear, shots):
    """(support, scored) positions of forecasts with a wear reading: the first `shots`, then those GAP passes later."""
    known = [j for j, p in enumerate(trace) if p.query and wear.get(p.event) is not None]
    support = known[:shots]
    if len(support) < shots:
        return support, []
    last = trace[support[-1]].op
    return support, [j for j in known if trace[j].op > last + GAP]


def trainable(fit, level, seed):
    """Freezes everything, then frees the parts of a level. Returns their parameters."""
    e = fit.evidence
    fit.model.requires_grad_(False)
    if level == "L4":
        parts = attach(e, seed)
        for p in e.parameters():
            p.requires_grad_(False)
        parts.requires_grad_(True)
        return parts, list(parts.parameters())
    parts = [e.adapters]
    if level == "L3":
        parts.append(e.trust if e.trust is not None else e.gate)
    for p in parts:
        p.requires_grad_(True)
    return None, [p for m in parts for p in m.parameters()]


def adapt(saved, c, tool, wear, level, shots, steps=20, prox=0.1, rate=3e-4, seed=0):
    """Returns forecasts before and after, with the support and scored events. `wear` is read at the support only; the
    caller scores the rest."""
    if level == "L5":
        raise PermissionError("LoRA on encoder attention needs the owner's approval")
    if level not in LEVELS:
        raise ValueError(f"unknown level {level}")
    if saved["arm"]["architecture"]["wear"] == "none":
        raise ValueError("adaptation needs an arm with a wear head")
    fit, view = restore(saved, c), View("physical")
    trace = fit.replay(tool, view)
    support, scored = split(trace, wear, shots)
    before = fit.forecast(tool, view)
    out = dict(level=level, shots=len(support), support=[trace[j].event for j in support], scored=[trace[j].event for j in scored],
               before=before, after=before, parameters=0, steps=0)
    if not support or level == "L0":
        return out
    given = {e: wear[e] for e in out["support"]}  # nothing below can see any other reading
    if level == "L1":
        place = {e: i for i, e in enumerate(before["events"])}
        shift = float(np.mean([given[e] - before["wear"][place[e]][0] for e in given]))
        return dict(out, after={**before, "wear": [[w[0] + shift, *w[1:]] for w in before["wear"]]}, parameters=1)
    past = trace[: support[-1] + 1]  # adaptation reads the tool's past only
    b = fit.batch([tool], [past])
    target = torch.full((1, len(past), len(fit.evidence.wear_head.center)), torch.nan)
    for j in support:
        target[0, j, 0] = given[trace[j].event]
    low_rank, parameters = trainable(fit, level, seed)
    start = [p.detach().clone() for p in parameters]
    opt = torch.optim.Adam(parameters, lr=rate)
    torch.manual_seed(seed)
    if low_rank is not None:
        low_rank.train()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        o = fit.model.predict(fit.model.encode(b, grad=True))
        away = sum((p - q).square().sum() for p, q in zip(parameters, start))
        loss = wear_loss(o["wear"], target.to(fit.device), fit.evidence.wear_head.scale) + prox * away
        if not torch.isfinite(loss):
            raise ArithmeticError("the adaptation loss is not finite")
        loss.backward()
        nn.utils.clip_grad_norm_(parameters, 1.0)
        opt.step()
    fit.model.eval()
    # the forecast replays the tool from its first event, so memory and posterior belong to the new parameters
    return dict(out, after=fit.forecast(tool, view), parameters=sum(p.numel() for p in parameters), steps=steps)


def error(record, events, wear):
    """Mean absolute wear error in um at the given events."""
    place = {e: i for i, e in enumerate(record["events"])}
    return float(np.mean([abs(record["wear"][place[e]][0] - wear[e]) for e in events])) if events else None


def choose(episodes, level, shots, grid=GRID):
    """Steps and penalty for a level, from source tools only. episodes: [(saved inner fit, cohort, its validation tool, wear)]."""
    best = None
    for steps, prox in grid:
        errors = []
        for saved, c, tool, wear in episodes:
            if tool in saved["roles"]["fit"] or tool in saved["roles"]["monitor"]:
                raise ValueError(f"{tool} trained the model it would be used to adapt")
            r = adapt(copy.deepcopy(saved), c, tool, wear, level, shots, steps, prox)
            if r["scored"]:
                errors.append(error(r["after"], r["scored"], wear))
        if errors and (best is None or np.mean(errors) < best["wear_mae_um"]):
            best = dict(steps=steps, prox=prox, wear_mae_um=float(np.mean(errors)), episodes=len(errors))
    return best
