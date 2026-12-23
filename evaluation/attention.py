"""What the attention over earlier deliveries really does in a trained model (guide 6.2, 15.2).

  python -B -m evaluation.attention ARM FOLD ROLE [--views natural ...] [--seed 0] [--rotations 4]

Works from the saved checkpoint. Reads no label: it reports how often the block acts, where its attention goes, whether
its four queries differ, how much of its output is history, and how far forecasts move when the history is taken away.
"""
import argparse
import json
from contextlib import contextmanager
from dataclasses import replace

import data.source  # noqa: F401
import numpy as np
import torch
from torch.nn import functional as F
from wp05.replay import View

import models.fusion as fusion
from data import features
from training import refit

VIEWS = {"natural": View("physical"), "photos 1 pass late": View("physical", delay=1), "photos 5 passes late": View("physical", delay=5),
         "force lost": View("physical", "permanent", "IT"), "photos lost": View("physical", "permanent", "FT")}
KINDS = ("force", "photo", "text")


@contextmanager
def without_history():
    """Earlier deliveries stay unseen by the block. Everything else in the model still works as trained."""
    keep = fusion.recall

    def nothing(*a, **k):
        memory, state = keep(*a, **k)
        return replace(memory, seen=torch.zeros_like(memory.seen)), state
    fusion.recall = nothing
    try:
        yield
    finally:
        fusion.recall = keep


@contextmanager
def watched(block):
    """Collects, for each call, the weights, the four query results and the share given to the current evidence."""
    seen, hooks = {}, []
    hooks.append(block.out.register_forward_hook(lambda m, x, y: seen.update(queries=x[0].detach().reshape(len(x[0]), 4, 32))))
    hooks.append(block.mix.register_forward_hook(lambda m, x, y: seen.update(current=y.detach().sigmoid()[:, 0])))
    try:
        yield seen
    finally:
        for h in hooks:
            h.remove()


def likeness(q):
    """Mean cosine between different queries of the same event. 1 means four copies of one query."""
    q = F.normalize(q, dim=-1)
    c = q @ q.transpose(-1, -2)
    return float((c.sum((-1, -2)) - 4).mean() / 12)


def look(fit, u, view):
    """One tool under one view."""
    trace = fit.replay(u, view)
    query = torch.tensor([p.query for p in trace])
    b = fit.batch([u], [trace])
    block = fit.evidence.interaction_block
    with torch.no_grad(), watched(block) as seen:
        out = fit.model(b)
        w = block.last_weight.mean((1, 2))  # [event, key], over heads and queries
        n = w.shape[1]
        kind = torch.arange(3).repeat_interleave(2).repeat(2).expand(len(w), n)
        old = torch.arange(n) >= n - 6
        entropy = -(block.last_weight * block.last_weight.clamp_min(1e-12).log()).sum(-1).mean((1, 2))
        keys = (block.last_weight.amax((1, 2)) > 0).sum(-1)
        row = dict(forecasts=int(query.sum()), active=int((out["evidence"]["eligible"][0] & query).sum()),
                   history_mass=float(w[:, old].sum(-1).mean()),
                   mass={k: float((w * (kind == m)).sum(-1).mean()) for m, k in enumerate(KINDS)},
                   earlier_mass={k: float((w * (kind == m) * old).sum(-1).mean()) for m, k in enumerate(KINDS)},
                   relative_entropy=float((entropy / keys.clamp_min(2).to(entropy.dtype).log()).mean()),
                   query_likeness=likeness(seen["queries"]), current_share=float(seen["current"].mean()))
    with torch.no_grad(), without_history():
        alone = fit.model(b)
    move = (out["mean"] - alone["mean"])[0][query].abs()
    row.update(forecast_change_without_history_s=float(move.mean()), mean_forecast_s=float(out["mean"][0][query].mean()))
    return row


def run(name, k, role, seed=0, rotations=4, views=tuple(VIEWS)):
    path = refit.location(name, k, seed, role, rotations)
    result = json.loads(path.read_bytes())
    saved = torch.load(path.with_suffix(".pt"), weights_only=True)
    fit = refit.restore(saved, features.cohort(k, text=result["arm"]["text"], rotations=rotations))
    if fit.evidence.arch.interaction not in ("attention", "repaired"):
        raise ValueError(f"{name} has no attention over earlier deliveries")
    tools = (*result["fit_scope"][:2], *result["query_scope"])  # two seen tools and the unseen one
    return dict(run_id=result["run_id"], tools={v: {u: look(fit, u, VIEWS[v]) for u in tools} for v in views})


def table(result):
    rows = ["| View | Forecasts it acts on | Weight on history | on force | on photo | on text | Queries alike | Current evidence kept | Forecast change without history s |",
            "|---|---|---|---|---|---|---|---|---|"]
    for v, tools in result["tools"].items():
        m = lambda f: float(np.mean([f(r) for r in tools.values()]))  # noqa: E731, B023
        rows.append(f"| {v} | {m(lambda r: r['active'] / r['forecasts']):.0%} | {m(lambda r: r['history_mass']):.0%} | "
                    + " | ".join(f"{m(lambda r: r['mass'][k]):.0%}" for k in KINDS)  # noqa: B023
                    + f" | {m(lambda r: r['query_likeness']):.3f} | {m(lambda r: r['current_share']):.0%} | "
                    f"{m(lambda r: r['forecast_change_without_history_s']):.0f} of {m(lambda r: r['mean_forecast_s']):.0f} |")
    return "\n".join(rows)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("arm")
    a.add_argument("fold", type=int)
    a.add_argument("role")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--rotations", type=int, default=4)
    a.add_argument("--views", nargs="+", choices=list(VIEWS), default=["natural", "photos 5 passes late"])
    x = a.parse_args()
    torch.set_num_threads(2)
    print(table(run(x.arm, x.fold, x.role, x.seed, x.rotations, x.views)))
