"""Positive control of V21-N1: made-up tools on which exactly one of force and photo is wrong at every pass, and only its
quality flag says which (handbook 16.6.1).

If shuffling the integrity scores changes nothing here, the intervention could not have shown a used gate on real recordings
either. The wrong source shows the signature of a wear level drawn at random, so its content alone gives nothing away.

  python -m v21.evaluation.positive_control --tools 12"""
import argparse
import json
import math
import time
from dataclasses import replace

import data.source  # noqa: F401
import numpy as np
import torch

from data.cohort import Labels
from objectives.survival import EXACT
from v21.data import synthetic
from v21.evaluation import interventions as iv
from v21.evaluation import records, studies
from v21.models.lifetime import Lifetime
from v21.models.network import Design
from v21.training import pretrain, runs, stages, targets
from v21.training.replays import Made, Replays

FLAG = {"F": np.array([0.4, 0.0, np.nan, 0.4, 0.6]), "I": np.array([0.4, 0.0, 0.0, 7.0, 0.6])}


def world(tools=12, seed=0, flagged=True, **k):
    """(workshop, {tool: [per pass: "F" or "I", the wrong source]}). flagged=False hides which source is wrong."""
    w = synthetic.workshop(tools, seed=seed, missing=0.0, **{**dict(rate=3.0, noise=0.15, spread=0.35), **k})
    rng, wrong = np.random.default_rng([seed, 17]), {}
    pool = {kind: [r for u in w.events for e in w.events[u] for r in e.raw if r.kind == kind and not e.key.endswith("/chip")] for kind in "FI"}
    for u, events in w.events.items():
        passes = [e.key for e in events if e.query]
        wrong[u] = dict(zip([p.split("/")[0] for p in passes], rng.choice(["F", "I"], len(passes))))
        out = []
        for e in events:
            kind = "F" if e.query else "I" if e.key.endswith("/image") else None
            if kind and wrong[u][e.key.split("/")[0]] == kind:
                other = pool[kind][int(rng.integers(len(pool[kind])))]
                e = replace(e, raw=(replace(e.raw[0], payload={**other.payload, "quality": FLAG[kind] if flagged else e.raw[0].payload["quality"]}),),
                            report=None)  # a report would describe the original recording
            elif kind == "F":
                e = replace(e, report=None)
            out.append(e)
        w.events[u] = out
    return w, wrong


class Flagged(Replays):
    """The wrong captures count as damaged, as a corruption bank would label them."""

    def __init__(self, w, wrong, fit, labels, **k):
        super().__init__(Made(w), fit, labels, anchor="age", pool=2, **k)
        self.wrong = wrong

    def item(self, u, spec=iv.Spec(), whole=False):
        i = super().item(u, spec, whole)
        if not getattr(i, "marked", False):
            for j, e in enumerate(i.stream["events"]):
                bad = self.wrong[u][str(e).split("/")[0]]
                for m, kind in enumerate("FI"):
                    if i.stream["fresh"][j, m] and bad == kind:
                        i.damage[j, m] = 1.0
            i.marked = True
        return i


def labels(w, tools):
    return Labels({u: (EXACT, w.life[u], w.life[u], w.life[u]) for u in tools}, {str(e): w.life[u] - t for u in tools for e, t in zip(w.series[u].ids, w.series[u].tau) if t < w.life[u]},
                  {e: x for u in tools for e, x in w.wear[u].items()}, {e: float(x >= targets.SHARP_UM) for u in tools for e, x in w.wear[u].items()})


def told(b, stream, wrong):
    """Weights for a gate that knows which captures are right: they share the budget; nothing changes where none is."""
    latest = b["latest"][0]
    right = torch.zeros(latest.shape, dtype=torch.bool)
    for j, row in enumerate(latest.tolist()):
        for m, at in enumerate(row[:2]):
            right[j, m] = at >= 0 and wrong[str(stream["events"][at]).split("/")[0]] != "FI"[m]
    share = right.float() / right.sum(-1, keepdim=True).clamp_min(1)
    return lambda w, available: torch.where(right.any(-1, keepdim=True)[None], share[None].to(w.dtype), w)


def start(x, stream):
    """The physical forecast before any correction."""
    mu = (x["base"]["log_a"] - math.log(100) + x["base"]["m"])[..., None]
    return records.record(stream, Lifetime(torch.zeros_like(mu), mu, x["base"]["s"][..., None].expand_as(mu)))


def experiment(tools=12, seed=0, flagged=True, draws=20, epochs=None, log=print):
    """Trains on all but three tools (one stops the training, two are judged) and intervenes on the judged ones."""
    w, wrong = world(tools, seed, flagged)
    names = sorted(w.events)
    fit, monitor, judged = names[:-3], names[-3:-2], names[-2:]
    role = Flagged(w, wrong, fit, labels(w, [*fit, *monitor]))
    how = stages.Training(pretrain=pretrain.Plan(stages=()), stages=("P4", "P5a", "P5b", "P6", "P7", "P8b", "P9a"), altered=False)
    c = stages.Course(role, monitor, Design(anchor="age", value=False, bypass=False), seed, how, epochs, log=log)
    c.run(until="P9a")
    out = {}
    for u in judged:
        item = role.item(u, whole=True)
        got = iv.usefulness(c, item, draws)
        x = c.batch([item])
        got["told which is right"] = [records.record(item.stream, iv.run(c, item, weights=told(x["b"], item.stream, wrong[u]))[1]["life"])]
        got["start of the forecast"] = [start(x, item.stream)]
        y = {str(e): w.life[u] - t for e, t in zip(w.series[u].ids, w.series[u].tau) if t < w.life[u]}
        rows = {(u, f"{n}#{i}"): r for n, v in got.items() for i, r in enumerate(v)}
        own = studies.losses(got["own"][0], y)
        table = {}
        for name in sorted({n.split("#")[0] for _, n in rows} - {"own"}):
            each = [studies.losses(r, y) for (_, n), r in rows.items() if n.startswith(name + "#")]
            table[name] = dict(nll=float(np.mean([v[0].mean() for v in each]) - own[0].mean()), mae_s=float(np.mean([v[1].mean() for v in each]) - own[1].mean()))
        table["best single source, known afterwards"] = dict(nll=float(iv.bound(got, y) - own[0].mean()))
        o = iv.run(c, item)[1]["read"]["r"][0].numpy()
        s, trust = item.stream, dict(sound=[], wrong=[])
        for j, e in enumerate(s["events"]):
            for m, kind in enumerate("FI"):
                if s["fresh"][j, m]:
                    trust["wrong" if wrong[u][str(e).split("/")[0]] == kind else "sound"].append(float(o[j, m]))
        out[u] = dict(table, own=dict(nll=float(own[0].mean()), mae_s=float(own[1].mean())), integrity={k: float(np.mean(v)) for k, v in trust.items()}, passes=len(own[0]))
    return dict(seed=seed, tools=tools, flagged=flagged, epochs={k: v.get("best_epoch") for k, v in c.report.items() if isinstance(v, dict) and "best_epoch" in v}, judged=out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tools", type=int, default=12)
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    a = p.parse_args()
    torch.set_num_threads(1)
    runs.lowest_priority()
    folder = runs.home() / "N1-control" / f"tools{a.tools}"
    folder.mkdir(parents=True, exist_ok=True)
    for seed in a.seeds:
        for flagged in (True, False):
            path = folder / f"seed{seed}-{'flag' if flagged else 'hidden'}.json"
            if not path.exists():
                t = time.time()
                r = experiment(a.tools, seed, flagged, log=lambda m: print(time.strftime("%H:%M:%S"), m, flush=True))
                path.write_text(json.dumps(dict(r, commit=runs.commit(), minutes=round((time.time() - t) / 60, 1)), indent=1), encoding="utf8")
                print(path, flush=True)


if __name__ == "__main__":
    main()
