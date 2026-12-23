"""What a representation holds, read out by small linear models (guide 5, S2; PLAN.md L19).

A pretraining stage is only useful if wear can be read better from its features on a tool it never trained on. Easier
recognition of the tool itself, or losing wear while hiding the tool, counts as a failure.
"""
import numpy as np

PENALTIES = (1.0, 10.0, 100.0, 1000.0)
BLOCKS = 4  # consecutive passes stay together, so neighbours never sit on both sides of the identity split


def _standard(xs):
    """Mean and spread with equal weight per tool."""
    mean = np.mean([x.mean(0) for x in xs], 0)
    return mean, np.sqrt(np.mean([((x - mean) ** 2).mean(0) for x in xs], 0)) + 1e-6


def _ridge(xs, ys, penalty):
    """Equal weight per tool. ys: [pass, outputs]. Returns a function of new features."""
    mean, sd = _standard(xs)
    center = np.mean([y.mean(0) for y in ys], 0)
    a, b = np.zeros((xs[0].shape[1],) * 2), 0.0
    for x, y in zip(xs, ys):
        z = (x - mean) / sd
        a, b = a + z.T @ z / len(z), b + z.T @ (y - center) / len(z)
    w = np.linalg.solve(a / len(xs) + penalty / 100 * np.eye(len(a)), b / len(xs))
    return lambda x: (x - mean) / sd @ w + center


def _ranks(v):
    order = np.unique(v, return_inverse=True)[1]
    return np.cumsum(np.bincount(order))[order] - (np.bincount(order)[order] - 1) / 2


def ranking(a, b):
    """Spearman correlation; None when one side is constant."""
    a, b = _ranks(np.asarray(a)), _ranks(np.asarray(b))
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else None


def wear(features, truth, fit, held_out):
    """features, truth: {tool: [pass, d]}, {tool: [pass]} with NaN where wear is unknown. The penalty is chosen by leaving
    out one fit tool at a time. Returns error in um and ranking inside each held-out tool, averaged over them."""
    rows = {u: (np.asarray(features[u], float)[np.isfinite(truth[u])], np.asarray(truth[u], float)[np.isfinite(truth[u]), None])
            for u in (*fit, *held_out)}
    rows = {u: v for u, v in rows.items() if len(v[0]) > 2}
    fit, held_out = [u for u in fit if u in rows], [u for u in held_out if u in rows]
    if len(fit) < 3 or not held_out:
        return None

    def train(units, p):
        return _ridge([rows[u][0] for u in units], [rows[u][1] for u in units], p)

    def left_out(p):
        return np.mean([abs(train([v for v in fit if v != u], p)(rows[u][0]) - rows[u][1]).mean() for u in fit])
    penalty = min(PENALTIES, key=left_out)
    model = train(fit, penalty)
    ranks = [ranking(model(rows[u][0])[:, 0], rows[u][1][:, 0]) for u in held_out]
    ranks = [r for r in ranks if r is not None]
    return dict(mae_um=float(np.mean([abs(model(rows[u][0]) - rows[u][1]).mean() for u in held_out])),
                ranking=float(np.mean(ranks)) if ranks else None, penalty=penalty)


def identity(features):
    """How well a linear model names the tool: trained on every other block of passes, tested on the blocks between."""
    units = sorted(features)
    train, test = [], []
    for u in units:
        x = np.asarray(features[u], float)
        if len(x) < 2:
            return None
        block = np.arange(len(x)) * min(2 * BLOCKS, len(x) // 2 * 2) // len(x)
        train.append(x[block % 2 == 0])
        test.append(x[block % 2 == 1])
    if len(units) < 2:
        return None
    label = [np.tile(np.eye(len(units))[i], (len(x), 1)) for i, x in enumerate(train)]
    model = _ridge(train, label, 10.0)
    return dict(accuracy=float(np.mean([(model(x).argmax(-1) == i).mean() for i, x in enumerate(test)])), chance=1 / len(units))
