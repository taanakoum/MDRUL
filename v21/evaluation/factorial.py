"""Contrasts of the 2 x 2 x 2 x 2 design and paired comparisons (handbook 12.4, 12.6). Lower is better everywhere."""
import itertools

import data.source  # noqa: F401
import numpy as np
from wp09.score import boot

FACTORS = "ABCD"


def name(bits):
    return "full" if all(bits) else "f" + "".join(map(str, bits))


CELLS = {bits: name(bits) for bits in itertools.product((0, 1), repeat=4)}


def effects(values):
    """values {arm: {tool: number}} for all 16 cells. Main effect of a factor: on minus off, over its eight matched pairs.
    Interaction: both on, minus each alone, plus both off, over the four settings of the other factors. Per tool first."""
    missing = [n for n in CELLS.values() if n not in values]
    if missing:
        raise ValueError(f"missing cells: {missing}")
    tools = sorted(values["full"])
    if any(sorted(values[n]) != tools for n in CELLS.values()):
        raise ValueError("cells were scored on different tools")
    table = {bits: np.array([values[n][u] for u in tools]) for bits, n in CELLS.items()}
    out = {}
    for size in (1, 2):
        for picked in itertools.combinations(range(4), size):
            d = sum((1 if (size - sum(bits[i] for i in picked)) % 2 == 0 else -1) * v for bits, v in table.items()) / 2 ** (4 - size)
            out["".join(FACTORS[i] for i in picked)] = dict(contrast(d, tools), pairs=2 ** (4 - size))
    return out


def contrast(d, tools):
    """Summary of per-tool differences: bootstrap of tools, median, wins, worst tool and how far one tool moves the mean."""
    d = np.asarray(d, float)
    left_out = {u: float(np.delete(d, i).mean()) for i, u in enumerate(tools)} if len(d) > 1 else {}
    b = boot(d)  # WP09's bootstrap; its names carry seconds, but these differences may have any unit
    out = dict(mean=b["mean_s"], ci95=b["ci95_s"], median=float(np.median(d)), wins=b["improved"], tools=len(d), worst_tool=tools[int(np.argmax(d))], worst_change=float(d.max()), per_tool=dict(zip(tools, d.tolist())))
    if left_out:
        far = max(left_out, key=lambda u: abs(left_out[u] - d.mean()))
        out.update(most_influential=far, mean_without_it=left_out[far], sign_changes=bool(any(np.sign(v) != np.sign(d.mean()) for v in left_out.values())))
    return out


def paired(a, b):
    """a - b for {tool: number}; both sides must hold the same tools."""
    if set(a) != set(b):
        raise ValueError(f"different tools: {sorted(set(a) ^ set(b))}")
    tools = sorted(a)
    d = np.array([a[u] - b[u] for u in tools])
    base = float(np.mean([b[u] for u in tools]))
    return dict(contrast(d, tools), relative=float(d.mean() / base) if base > 0 else None)


def holm(p):
    """Adjusted p values {name: p} of a family fixed in advance."""
    order, worst, out = sorted(p, key=p.get), 0.0, {}
    for i, k in enumerate(order):
        worst = max(worst, min(1.0, (len(order) - i) * p[k]))
        out[k] = worst
    return out


def sign_flip(d):
    """Exact two-sided p value of the mean under random signs of the per-tool differences."""
    d = np.asarray(d, float)
    signs = np.array(list(itertools.product((1, -1), repeat=len(d)))) if len(d) <= 14 else np.random.default_rng(0).choice((1, -1), (20000, len(d)))
    return float(np.mean(abs(signs @ d) >= abs(d.sum()) - 1e-12))
