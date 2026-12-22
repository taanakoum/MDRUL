"""Label-only checks behind D-003. Reads wear readings and 110 um endpoints; no forecast or model is involved.

1. Do blocks B1..B4 behave like four persistent places on the tool? (autocorrelation of detrended wear by lag)
2. Does a power law with block offsets give a different or steadier endpoint than the registered power law?
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.build_manifest import LATER, git  # noqa: E402

W, POWERS, REPEATS = 110.0, (0.5, 0.75, 1, 1.5, 2), 300


def endpoint(t, y, block, offsets):
    """Time at which the fitted curve a + b (t/1000)^c reaches W; block offsets, if used, sum to zero."""
    effects = np.array([[1.0 * (q == j) - 1.0 * (q == 4) for j in (1, 2, 3)] for q in block])
    best = None
    for c in POWERS:
        x = np.c_[np.ones_like(t), (t / 1000) ** c]
        x = np.c_[x, effects] if offsets else x
        k = np.linalg.lstsq(x, y, rcond=None)[0]
        rss = ((y - x @ k) ** 2).sum()
        if k[1] > 0 and (best is None or rss < best[0]):
            best = rss, k[0], k[1], c
    _, a, b, c = best
    return 1000 * max((W - a) / b, 0) ** (1 / c)


def main():
    show = lambda name: json.loads(git("show", f"{LATER}:labelsets/nonastreda-wear-v1/{name}"))  # noqa: E731
    registered = {r["tool"]: r["endpoint_s"] for r in show("targets.json")["tails"] if r["primary"]}
    rng, rows, lags = np.random.default_rng(0), [], []
    print("tool  registered_s  single_shift_s  edge_shift_s  single_sd_s  edge_sd_s  autocorrelation lags 1-4")
    for u, r in sorted(show("wear.json")["trajectories"].items(), key=lambda kv: int(kv[0][1:])):
        t = np.array([e["tau_s"] for e in r])
        y = np.array([e["wear_um"] for e in r])
        b = np.array([int(re.search(r"B(\d+)", e["event_id"])[1]) for e in r])
        trend = np.vander(t / 1000, 4)
        res = y - trend @ np.linalg.lstsq(trend, y, rcond=None)[0]
        lags.append([np.corrcoef(res[k:], res[:-k])[0, 1] for k in (1, 2, 3, 4)])
        draws = [[], []]
        for _ in range(REPEATS):
            k = np.sort(rng.choice(len(t), int(0.8 * len(t)), replace=False))
            for m in (0, 1):
                draws[m].append(endpoint(t[k], y[k], b[k], m))
        rows.append([endpoint(t, y, b, m) - registered[u] for m in (0, 1)] + [np.std(d) for d in draws])
        print(f"{u:4} {registered[u]:13.0f} {rows[-1][0]:15.1f} {rows[-1][1]:13.1f} {rows[-1][2]:12.0f} {rows[-1][3]:10.0f}  "
              + " ".join(f"{v:5.2f}" for v in lags[-1]))
    rows, lags = np.array(rows), np.array(lags)
    print("mean autocorrelation by lag", lags.mean(0).round(2))
    print("edge-aware endpoint: mean |shift|", round(np.abs(rows[:, 1]).mean(), 1), "max", round(np.abs(rows[:, 1]).max(), 1))
    print("median SD, single", round(np.median(rows[:, 2]), 1), "edge-aware", round(np.median(rows[:, 3]), 1),
          "; edge-aware lower on", int((rows[:, 3] < rows[:, 2]).sum()), "of 10 tools")


if __name__ == "__main__":
    main()
