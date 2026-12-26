"""Is usefulness a property of the source, or of the forecaster that measured it? (handbook 16.6.4, V21-N4)

Two kinds of teachers measured, on the same tools, replays and queries, how much each fresh source improved their forecast.
Compared are the measured gains themselves, and the gains predicted by value networks that were fitted to one kind of teacher
without the tool in question, judged by the gains of the other kind."""
import copy

import data.source  # noqa: F401
import numpy as np
import torch
from scipy.stats import spearmanr

from v21.objectives import supervised as loss
from v21.training import arms, roles, runs, stages, store, usefulness

SOURCES, EPOCHS, RATE = ("force", "photo", "chip"), usefulness.CEILING, 3e-4


def rows(arm, seed, fold, k, rotations=4, root=None):
    """({tool: stored rows of its excluded teacher}, untrained value networks) of a finished P8a."""
    design, how, options = arms.configure(arm)
    data, monitor, _ = roles.inner(fold, k, rotations, seed=seed, **options)
    disk = store.Store((runs.home() if root is None else root) / "stages")
    c = stages.Course(data, monitor, design, seed, how, disk=disk, log=lambda *_: None)
    keys = {u: store.digest([c.keys["P8a"], f"usefulness-{u}"]) for u in data.fit}
    gone = [u for u, key in keys.items() if not disk.has(key)]
    if gone:
        raise FileNotFoundError(f"{arm} outer{fold}-inner{k}: no usefulness of {gone}")
    return {u: disk.load(key) for u, key in keys.items()}, c.net.gates.value


def fitted(by_tool, nets, seed=0):
    """Value networks trained like P8a on these tools, for a fixed number of epochs."""
    d = {k: torch.cat([r[k] for r in by_tool]) for k in ("x", "gain", "on")}
    w = torch.cat([usefulness.weights(r) for r in by_tool])
    unit = torch.cat([torch.full((len(r["x"]),), i) for i, r in enumerate(by_tool)])
    gains = d["gain"][d["on"]]
    low, high = torch.quantile(gains, torch.tensor([0.01, 0.99], dtype=torch.float64)).tolist()
    scale = max(0.01, 1.4826 * float((gains - gains.median()).abs().median()))
    nets = copy.deepcopy(nets).requires_grad_(True)
    go = torch.optim.AdamW(nets.parameters(), lr=RATE)
    for e in range(EPOCHS):
        order = torch.from_numpy(np.random.default_rng([seed, 51, e]).permutation(len(by_tool)))
        for pair in order.split(2):
            now = w * torch.isin(unit, pair)[:, None]
            u = torch.cat([f(d["x"][:, m]) for m, f in enumerate(nets)], -1).double()
            each = loss.huber((u - d["gain"].clamp(low, high)) / scale)
            parts = [(now[:, m] * each[:, m]).sum() / now[:, m].sum() for m in range(3) if now[:, m].sum() > 0]
            if parts:
                go.zero_grad()
                torch.stack(parts).mean().backward()
                torch.nn.utils.clip_grad_norm_(nets.parameters(), 1.0)
                go.step()
    return nets.requires_grad_(False)


def agreement(a, b):
    """Rank correlation, share of equal signs and size of two columns of gains."""
    if len(a) < 4 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return dict(rank=float(spearmanr(a, b).statistic), same_sign=float((np.sign(a) == np.sign(b)).mean()), n=len(a))


def exchange(one, two, nets, seed=0):
    """one, two: {tool: rows} of the two kinds of teachers. Returns {tool: {source: {comparison: agreement}}}:
    measured: gains of both; 1->1, 1->2, 2->1, 2->2: predictions learned from the first, judged by the second named."""
    if set(one) != set(two):
        raise ValueError("the teachers judged different tools")
    out, kinds = {}, {"1": one, "2": two}
    for u in one:
        if not (torch.equal(one[u]["stream"], two[u]["stream"]) and torch.equal(one[u]["on"], two[u]["on"])):
            raise ValueError(f"{u}: the teachers judged different queries")
        guess = {}
        for name, rows_ in kinds.items():
            f = fitted([rows_[v] for v in sorted(rows_) if v != u], nets, seed)
            guess[name] = torch.cat([g(rows_[u]["x"][:, m]) for m, g in enumerate(f)], -1).double().numpy()
        out[u] = {}
        for m, source in enumerate(SOURCES):
            on = one[u]["on"][:, m].numpy()
            gain = {name: rows_[u]["gain"][:, m].numpy()[on] for name, rows_ in kinds.items()}
            row = {"measured": agreement(gain["1"], gain["2"])}
            row.update({f"{a}->{b}": agreement(guess[a][on, m], gain[b]) for a in kinds for b in kinds})
            out[u][source] = row
    return out
