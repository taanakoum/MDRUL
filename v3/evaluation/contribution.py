"""What every part of a finished network has learned and what the forecast loses without it (V3 handbook 12, "Contribution audit per module").

From one finished run, without training: numbers of weights, how far they moved, which objective pulls on which part, how many directions the
outputs of its layers use, how decided the gates are and how different the experts; then the forecasts with each part put back to its start, and with
the content of one family of sources exchanged between passes of the same tool, the same third of its recording and the same cutting position.

Putting a part back shows that the rest relies on it. It does not show that the part adds something: a network trained without it could do as
well. That is the question of the arms in `RETRAINED`, which freeze, straighten or remove one part before training. Neither is a statement about causes.

    python -m v3.evaluation.contribution full --folds 0 --only 0          (inside a cluster job; writes contribution.npz and contribution.json beside the run)"""
import contextlib
import copy
import json
import math
import os

import data.source  # noqa: F401
import numpy as np
import torch
from torch import nn

from v3 import device
from v3.distributions.table import Table
from v3.evaluation import limits, records
from v3.evaluation.responses import AT
from v21.objectives.pretrain import effective_rank
from v21.training.stages import resting

PARTS = dict(encoders=("encoders.",), adapters=("ref.adapters.", "ref.factors."), observation=("ref.bottleneck.", "ref.bypass.", "ref.operating."), gates=("ref.gates.", "ref.unimodal."),
             attention=("ref.attention.",), graph=("graph.",), utility=("utility.",), memory=("memory.",), progression=("ref.progression.", "ref.state_wear.", "ref.classes."),
             rates=("ref.generator.", "ref.grid.", "adjust."), latent=("latent.",), emission=("ref.emission.", "emission."), trunk=("trunk.",), experts=("experts.",), routing=("routing.",),
             router=("router.",), endpoint=("endpoint.",))
OLD = ("ref.provisional.", "ref.experts.", "ref.tilt.", "early.")   # heads of the reference and of P4 to P6: nothing of the published forecast passes through them
# part: arms that keep it at its start, take the bends out of it, or leave it out, each trained anew. A trunk cannot be left out; nor can encoders be linear
RETRAINED = dict(adapters=dict(frozen="k_adapters", linear="s_linear"), graph=dict(frozen="k_graph", linear="q_graph", removed="g_none"),
                 utility=dict(frozen="k_utility", linear="q_utility", removed="u_none"), memory=dict(frozen="k_memory", linear="q_memory", removed="c_unit_0.0_0.0"),
                 rates=dict(frozen="k_adjust", linear="q_adjust", removed="d_fixed_coupled"), emission=dict(frozen="k_emission", linear="q_emission", removed="d_state_gaussian"),
                 trunk=dict(frozen="k_trunk", linear="m_linear"), routing=dict(frozen="k_routing", linear="q_routing", removed="x_four_posterior"), encoders=dict(removed="e0"),
                 router=dict(linear="b_constant", removed="b_equal"))
FAMILIES = ("force", "image", "report")
ROWS, DECIDED = 4096, (0.01, 0.99)


def part_of(name):
    """The part a weight belongs to; None for the old heads. A weight nobody has thought of is an error."""
    if name.startswith(OLD):
        return None
    for part, starts in PARTS.items():
        if name.startswith(starts):
            return part
    raise KeyError(f"{name} belongs to no part of the audit")


def started(course):
    """The network as P0 left it."""
    from v3.training.course import build

    return build(course.role, course.settings, course.how, course.seed).eval()


# ---- weights --------------------------------------------------------------------------------------------------------------------------------------------
def movement(net, start):
    """{part: weights, share that changed, |change| / |start|}. Frozen backbones inside the encoders do not count."""
    was, out = dict(start.named_parameters()), {}
    for n, p in net.named_parameters():
        part = part_of(n)
        if part is None or ".tails." in n and torch.equal(p, was[n]):
            continue
        r = out.setdefault(part, dict(weights=0, changed=0, moved=0.0, size=0.0))
        a, b = p.detach().double(), was[n].detach().double()
        r["weights"] += p.numel()
        r["changed"] += int((a != b).sum())
        r["moved"] += float((a - b).square().sum())
        r["size"] += float(b.square().sum())
    return {k: dict(weights=r["weights"], changed=r["changed"] / r["weights"], moved=math.sqrt(r["moved"]) / (math.sqrt(r["size"]) + 1e-8)) for k, r in out.items()}


def pulls(course, tools=2):
    """{objective: {part: root mean square of its weighted gradient}} at the finished weights, on undamaged and one altered copy of fit tools."""
    net = course.net
    items = [i for u in course.role.fit[:tools] for i in (course.item(u), course.altered(u, 0))]
    flags, mode = {n: p.requires_grad for n, p in net.named_parameters()}, net.training
    moving = {n: p for n, p in net.named_parameters() if part_of(n) and not course.fixed(n) and not (".tails." in n and not (".a." in n or ".b." in n)) and p.is_floating_point()}
    try:
        for p in moving.values():
            p.requires_grad_(True)
        course.forget()
        net.eval()                                                           # no dropout and no noise: the gradient of the network that forecasts
        terms, weights = course.joint_terms(items, 0)
        out = {}
        for k, v in terms.items():
            if v is None or not weights.get(k) or not torch.is_tensor(v) or not v.requires_grad:
                continue
            got, rows = torch.autograd.grad(weights[k] * v, list(moving.values()), retain_graph=True, allow_unused=True), {}
            for (n, p), g in zip(moving.items(), got):
                r = rows.setdefault(part_of(n), [0.0, 0])
                r[0] += 0.0 if g is None else float(g.double().square().sum())
                r[1] += p.numel()
            out[k] = {part: math.sqrt(s / n) for part, (s, n) in rows.items()}
        each = expert_pull(terms["neural"], moving)
    finally:
        net.train(mode)
        for n, p in net.named_parameters():
            p.requires_grad_(flags[n])
        course.forget()
    return out, each


def expert_pull(value, moving):
    """Root mean square gradient of the neural score on each expert: with the share of a state it shows an expert that no data reach."""
    names = {n: p for n, p in moving.items() if n.startswith("experts.nets.")}
    if not names:
        return None
    got, rows = torch.autograd.grad(value, list(names.values()), allow_unused=True, retain_graph=True), {}
    for (n, p), g in zip(names.items(), got):
        r = rows.setdefault(int(n.split(".")[2]), [0.0, 0])
        r[0] += 0.0 if g is None else float(g.double().square().sum())
        r[1] += p.numel()
    return [math.sqrt(s / n) for _, (s, n) in sorted(rows.items())]


# ---- activity -------------------------------------------------------------------------------------------------------------------------------------------
def activity(course, tools):
    """{part: median over its layers of (directions their outputs use / width)}: exp of the entropy of the spectrum, on the streams of these tools."""
    net, seen, hooks = course.net, {}, []

    def keep(name):
        def hook(_, __, out):
            if torch.is_tensor(out) and out.is_floating_point():
                seen.setdefault(name, []).append(out.detach().reshape(-1, out.shape[-1])[:ROWS].double())
        return hook
    for n, m in net.named_modules():
        if isinstance(m, nn.Linear) and m.out_features > 1 and not n.startswith(OLD) and ".tails." not in n:
            hooks.append(m.register_forward_hook(keep(n)))
    try:
        with torch.no_grad(), resting(net):
            for u in tools:
                x = course.batch([course.item(u)])
                course.laws(net(x["b"], keep_tasks=True), x, x["b"]["valid"] & x["b"]["query"])
    finally:
        for h in hooks:
            h.remove()
    rows = {}
    for n, v in seen.items():
        v = torch.cat(v)[:ROWS]
        if len(v) > 2:
            rows.setdefault(part_of(n + "."), []).append((n, effective_rank(v) if float(v.var(0).sum()) > 0 else 0.0, v.shape[1]))
    return {k: dict(share=float(np.median([r / w for _, r, w in v])), layers={n: [round(r, 2), w] for n, r, w in v}) for k, v in rows.items()}


def gates(rows):
    """How decided the gates and experts of the stored forecasts are. rows: {tool: record of the undamaged stream}."""
    out, sure = {}, lambda v: float(((v < DECIDED[0]) | (v > DECIDED[1])).mean())  # noqa: E731
    join = lambda k: np.concatenate([r[k] for r in rows.values()])  # noqa: E731
    some = next(iter(rows.values()))
    out["integrity"], out["memory_gain"] = dict(decided=sure(join("integrity")), median=float(np.median(join("integrity")))), dict(decided=sure(join("gain")), median=float(np.median(join("gain"))))
    if "effective_experts" in some:
        w = join("state_weight")
        out["experts"] = dict(effective=float(np.mean(join("effective_experts"))), share_of_state=w.mean(0).tolist(), decided=sure(w.max(1)))
    if "log_branch" in some:
        b = np.exp(join("log_branch"))
        out["branches"] = dict(effective=float(np.mean(np.exp(-(b * np.log(np.maximum(b, 1e-300))).sum(1)))), share=b.mean(0).tolist())
    if "s_tail" in some:
        at = torch.tensor([AT], dtype=torch.float64)
        f = np.stack([np.concatenate([Table(r["s_tail"][:, k], r["s_turn"][:, k]).cdf(at.expand(len(r["tau_s"]), -1)).numpy() for r in rows.values()]) for k in range(4)])
        out["experts_apart"] = [[float(abs(f[i] - f[j]).mean()) for j in range(4)] for i in range(4)]     # near zero everywhere: four copies of one expert
    return out


# ---- interventions --------------------------------------------------------------------------------------------------------------------------------------
@contextlib.contextmanager
def put_back(course, part, start):
    """Inside, the weights of one part are those of P0. Scales and directions computed from the fit tools stay, and so do the switches of finished stages."""
    mine = {n: p for n, p in course.net.named_parameters() if n.startswith(PARTS[part])}
    now, was = {n: p.detach().clone() for n, p in mine.items()}, dict(start.named_parameters())
    course.forget()
    try:
        with torch.no_grad():
            for n, p in mine.items():
                p.copy_(was[n])
        yield
    finally:
        with torch.no_grad():
            for n, p in mine.items():
                p.copy_(now[n])
        course.forget()


CONTENT = (("force_x", "physical", "absolute", "joint", "joint_relative", "reference"), ("image_x",), ("slots", "alt_status", "alt_quality"))
COLUMNS = (slice(0, 1), slice(1, 2), slice(2, 12))                                 # of `release`, which names the arrays of the adaptive encoders
MASKS = (("force_mask", "axes"), ("image_mask",), ("slot_mask", "alt_mask"))


def exchanged(item, family, rng):
    """(item, share of its captures that moved). The content of one family changes places among captures of the same third of the recording, the same
    cutting position (the one condition that changes between passes of a tool and is recorded) and the same mask; clocks, masks, pointers and ancestry stay, and so does the physical forecast."""
    s, m = dict(item.stream), FAMILIES.index(family)
    came = np.flatnonzero(s["fresh"][:, m])
    if len(came) < 2:
        return item, 0.0
    third = np.searchsorted(np.quantile(s["time"], [1 / 3, 2 / 3]), s["time"])
    group = [(third[i], s["block_of"][i, m], *(s[k][i].tobytes() for k in MASKS[m])) for i in came]
    source = np.arange(len(s["time"]))
    for g in dict.fromkeys(group):
        at = came[[h == g for h in group]]
        source[at] = at[rng.permutation(len(at))]
    for k in CONTENT[m]:
        s[k] = [s[k][i] for i in source] if isinstance(s[k], list) else s[k][source]
    s["quality"] = s["quality"].copy()
    s["quality"][:, m] = item.stream["quality"][source, m]
    if "release" in s:
        s["release"] = s["release"].copy()
        s["release"][:, COLUMNS[m]] = item.stream["release"][source][:, COLUMNS[m]]
    out = copy.copy(item)
    out.stream = s
    return out, float((source[came] != came).mean())


def forecast(course, item):
    """The record of one tool, with its distribution at fixed times from now."""
    with torch.no_grad(), resting(course.net):
        x = course.batch([item], chosen=True)
        on = x["b"]["valid"] & x["b"]["query"]
        o = course.net(x["b"], keep_tasks=True)
        laws = course.laws(o, x, on)
        out = records.of_pass(course, o, x, laws, on)[0]
        out["cdf"] = laws["mix"].cdf(torch.tensor([AT], dtype=torch.float64).expand(int(on.sum()), -1)).numpy()
    return out


def changed(rows, own):
    """How far an intervention moved the forecasts, mean over the tools: relative change of the mean life, and distance of the distributions."""
    return dict(mean_life=float(np.mean([np.mean(abs(rows[u]["mean_s"] / own[u]["mean_s"] - 1)) for u in own])), distribution=float(np.mean([abs(rows[u]["cdf"] - own[u]["cdf"]).mean() for u in own])))


def interventions(course, tools, start, seeds=3):
    """({(tool, view): record}, {view: numbers}); the first view, "own", is the network as it is."""
    items = {u: course.admitted([course.item(u)])[0] for u in tools}
    own = {u: forecast(course, i) for u, i in items.items()}
    rows, out = {(u, "own"): r for u, r in own.items()}, {}
    for part in PARTS:
        if not any(n.startswith(PARTS[part]) for n in start.state_dict()):
            continue
        with put_back(course, part, start):
            got = {u: forecast(course, i) for u, i in items.items()}
        rows.update({(u, f"start-{part}"): r for u, r in got.items()})
        out[f"start-{part}"] = changed(got, own)
    for family in FAMILIES:
        for s in range(seeds):
            got, share = {}, []
            for k, (u, i) in enumerate(items.items()):
                other, moved = exchanged(i, family, np.random.default_rng([course.seed, s, k, FAMILIES.index(family)]))
                got[u] = forecast(course, other)
                share.append(moved)
            rows.update({(u, f"exchanged-{family}-{s}"): r for u, r in got.items()})
            out[f"exchanged-{family}-{s}"] = dict(changed(got, own), captures_moved=float(np.mean(share)))
    return rows, out


def scores(rows, y, ends):
    """{view: {tool: {nll, mae_s}}} and the change against "own", after the outcomes are joined."""
    from v21.evaluation import scores as exact

    out = {}
    for (u, v), r in rows.items():
        s = limits.tool(r, ends[u], y) if isinstance(y, limits.Limits) else exact.tool(r, y)
        if s:
            out.setdefault(v, {})[u] = {k: s[k] for k in ("nll", "mae_s") if k in s}
    own = out["own"]
    return {v: dict(tools=t, worse={k: float(np.mean([t[u][k] - own[u][k] for u in t])) for k in next(iter(t.values()))}) for v, t in out.items()}


def retrained(tables, measure="criterion"):
    """{part: {"frozen" | "linear" | "removed": paired difference to `full`}} from the tables of finished arms; a missing arm is None."""
    from v21.evaluation import analysis, factorial

    out = {}
    for part, arms in RETRAINED.items():
        for what, name in arms.items():
            a, b = (None if n not in tables else analysis.column(tables[n]["mix"], measure) for n in (name, "full"))
            out.setdefault(part, {})[what] = dict(factorial.paired(a, b), arm=name) if a and b else None
    return out


# ---- a finished run -------------------------------------------------------------------------------------------------------------------------------------
def run(one, root=None, log=print):
    from v3.evaluation import deployment
    from v3.evaluation.compare import exposed
    from v3.training import cohorts, keys, tasks
    from v21.evaluation import records as files

    root = tasks.home() if root is None else root
    out = tasks.folder(one, root)
    if (out / "contribution.json").exists():
        return out
    course, names, out = deployment.finished(one, root)
    start = started(course)
    moved, (pull, each) = movement(course.net, start), pulls(course)
    ranks = activity(course, names)
    rows, change = interventions(course, names, start)
    stored = files.read(out / "forecasts.npz")[1]
    path = out / "contribution.npz"
    path.unlink(missing_ok=True)                                              # left by a job that ended between the two files
    sha = files.write(path, dict(one, code=keys.code(), what="forecasts under interventions", at_s=AT), rows)
    exposed(f"forecasts of {one['arm']} s{one['seed']} f{one['fold']} {one['role']} with single parts put back or content exchanged, scored on {len(names)} inner validation tools")
    labels = cohorts.outcomes(*cohorts.of(one["arm"]), names)
    y = labels.eligible if all(v[0] == limits.EXACT for v in labels.tails.values()) else limits.Limits(labels.eligible, labels.tails)
    text = dict(one, code=keys.code(), device=device.name(), sha256=sha, weights=moved, pulls=pull, expert_pulls=each, directions=ranks,
                gates=gates({u: stored[u, "natural"] for u in names}), changes=change, scores=scores(rows, y, labels.tails))
    side = out / "contribution.tmp"
    side.write_text(json.dumps(text, default=float), encoding="utf8")
    os.replace(side, out / "contribution.json")
    log(f"{one['arm']} s{one['seed']} f{one['fold']} {one['role']}: {len(change)} interventions")
    return out


def main():
    from v3.training import tasks

    for one in tasks.asked(__doc__):
        print(run(one), flush=True)


if __name__ == "__main__":
    main()
