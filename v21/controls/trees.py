"""The landmark control of handbook 12.1: 200 survival trees of depth 3 on the ridge's numbers.

A tree is grown by the log-rank statistic on rows drawn with equal weight per tool; a leaf keeps at least 10 rows from at
least two tools. A forecast weighs the training outcomes that share its leaves, as a mixture of narrow lognormals, so the
control has a proper density. Its one width is chosen on tools that a tree did not see."""
import numpy as np
import torch

from v21.models.lifetime import Lifetime

TREES, DEPTH, ROWS, UNITS = 200, 3, 10, 2
WIDTHS = (0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 0.8)


def logrank(time, event, left):
    """Squared standardized log-rank statistic of every candidate split. time, event [N]; left [N, C] flags."""
    order = np.argsort(time, kind="stable")
    t, d, g = time[order], event[order].astype(float), left[order].astype(float)
    first = np.searchsorted(t, t, "left")  # tied times share the risk set of the first of them
    risk, risk_left = (len(t) - first).astype(float), g[::-1].cumsum(0)[::-1][first]
    share = risk_left / risk[:, None]
    seen = (d[:, None] * (g - share)).sum(0)
    var = (d[:, None] * share * (1 - share)).sum(0)
    return np.where(var > 1e-12, seen**2 / np.maximum(var, 1e-12), 0.0)


def grow(x, time, event, unit, rng, depth=DEPTH):
    """Nested tuples (feature, threshold, left, right); a leaf is an array of row numbers."""
    def split(rows, level):
        if level == depth or len(rows) < 2 * ROWS:
            return rows
        features = rng.choice(x.shape[1], max(1, int(np.ceil(np.sqrt(x.shape[1])))), replace=False)
        best = (0.0, None)
        for f in features:
            v = x[rows, f]
            cuts = np.unique(np.quantile(v, np.linspace(0.05, 0.95, 16)))[:, None].T
            left = v[:, None] <= cuts
            size = left.sum(0)
            ok = (size >= ROWS) & (len(rows) - size >= ROWS)
            for c in np.flatnonzero(ok):
                ok[c] = min(len(np.unique(unit[rows[left[:, c]]])), len(np.unique(unit[rows[~left[:, c]]]))) >= UNITS
            if ok.any():
                s = np.where(ok, logrank(time[rows], event[rows], left), 0.0)
                if s.max() > best[0]:
                    best = float(s.max()), (f, float(cuts[0, s.argmax()]))
        if best[1] is None:
            return rows
        f, c = best[1]
        go = x[rows, f] <= c
        return f, c, split(rows[go], level + 1), split(rows[~go], level + 1)
    return split(np.arange(len(x)), 0)


def leaves(tree, x):
    """[(rows of x, training rows)] of every leaf reached."""
    todo, out = [(tree, np.arange(len(x)))], []
    while todo:
        node, at = todo.pop()
        if isinstance(node, tuple):
            f, c, a, b = node
            go = x[at, f] <= c
            todo += [(a, at[go]), (b, at[~go])]
        elif len(at):
            out.append((at, node))
    return out


class Forest:
    def __init__(self, x, life, unit, weight, seed=0, per_tool=60):
        """x [N, D] without gaps; life [N] exact remaining seconds; unit [N] tool numbers; weight [N] chance of a row within
        its tool. Censored outcomes are not supported: the cohort of this control has none."""
        rng, self.trees = np.random.default_rng([seed, 71]), []
        self.life, self.unit, tools = life, unit, np.unique(unit)
        for _ in range(TREES):
            drawn = rng.choice(tools, len(tools))
            while len(np.unique(drawn)) < UNITS:
                drawn = rng.choice(tools, len(tools))
            rows = np.concatenate([rng.choice(np.flatnonzero(unit == u), per_tool, p=weight[unit == u] / weight[unit == u].sum()) for u in drawn])
            self.trees.append((rows, set(drawn.tolist()), grow(x[rows], life[rows], np.ones(len(rows), bool), unit[rows], rng)))
        self.width = min(WIDTHS, key=lambda h: self._unseen(x, weight, h))

    def weights(self, x, without=None):
        """[Q, N] weight of every training outcome in the forecast for each row of x; without: only trees that never saw this tool."""
        out, used = np.zeros((len(x), len(self.life))), 0
        for rows, seen, tree in self.trees:
            if without is not None and without in seen:
                continue
            used += 1
            for at, leaf in leaves(tree, x):
                np.add.at(out, (at[:, None], rows[leaf][None]), 1 / len(leaf))
        if not used:
            raise ValueError("every tree saw this tool")
        return out / used

    def _unseen(self, x, weight, h):
        if not hasattr(self, "_oob"):
            self._oob = {u: self.weights(x[self.unit == u], u) for u in np.unique(self.unit) if any(u not in s for _, s, _ in self.trees)}
        total = []
        for u, w in self._oob.items():
            on = self.unit == u
            total.append(float((self._life(w, h).log_pdf(torch.from_numpy(self.life[on])).numpy() * weight[on]).sum() / weight[on].sum()))
        return -np.mean(total)

    def _life(self, w, h, step=0.05):
        """Outcomes within 5% of each other share one component."""
        mu = np.log(self.life / 100)
        place = np.round(mu / step).astype(int)
        bins, inverse = np.unique(place, return_inverse=True)
        mass = np.zeros((len(w), len(bins)))
        np.add.at(mass.T, inverse, w.T)
        with np.errstate(divide="ignore"):
            return Lifetime(torch.from_numpy(np.log(mass)), torch.from_numpy(bins * step), torch.tensor(h, dtype=torch.float64))

    def __call__(self, x):
        return self._life(self.weights(x), self.width)
