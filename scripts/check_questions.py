"""Evidence for the open questions in PLAN.md section 1. Uses inner results and wear readings only, never a model's outer scores.

  python -B scripts/check_questions.py rotations   Q2: what is lost by screening on 4 of the 9 training tools
  python -B scripts/check_questions.py increments  Q5: are same-block wear increments cleaner than consecutive ones
  python -B scripts/check_questions.py photos      Q3, Q5: do chip or workpiece statistics add to elapsed time (needs audit_text.py features)
"""
import itertools
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
from data.release import SUB, inputs, later, manifest, outcomes  # noqa: E402

# Inner MAE per tool (s), averaged over folds, as published in HMM-model docs/v8 at d82e40c. T1 ... T10.
INNER = dict(A1rw=(828, 732, 367, 568, 688, 595, 544, 426, 406, 994),
             A1rwW=(650, 471, 342, 374, 812, 515, 446, 327, 368, 930),
             A1rwWF=(677, 432, 301, 290, 778, 461, 438, 283, 321, 904))


def filtered(z, tau, gain):
    s = np.array(z, float)
    for i in range(1, len(s)):
        prior = max(0.0, s[i - 1] - (tau[i] - tau[i - 1]))
        s[i] = prior + gain * (z[i] - prior)
    return s


def rotations():
    print("Chance that 4 validation tools pick a different arm than all 9 (every subset, every held-out tool):")
    for a, b in itertools.combinations(INNER, 2):
        d = np.array(INNER[b], float) - np.array(INNER[a], float)
        flips = []
        for test in range(10):
            rest = np.delete(d, test)
            flips += [np.sign(np.mean(c)) != np.sign(rest.mean()) for c in itertools.combinations(rest, 4)]
        se = [np.std(np.delete(d, t), ddof=1) for t in range(10)]
        print(f"  {b} - {a}: mean {d.mean():.0f} s; flips {100 * np.mean(flips):.1f}%; "
              f"standard error {np.mean(se) / 2:.0f} s with 4 tools, {np.mean(se) / 3:.0f} s with 9")
        for size in (0.05, 0.03):  # same spread between tools, smaller mean gain. Nine of ten tools
            # nearly fix that mean, so the 9-tool rates are optimistic for new tools
            e = d - d.mean() - size * np.mean(INNER[a])
            wrong = [np.mean(c) > 0 for c in itertools.combinations(e, 4)], [np.mean(c) > 0 for c in itertools.combinations(e, 9)]
            print(f"    a {100 * size:.0f}% gain on all ten tools would look like a loss in {100 * np.mean(wrong[0]):.0f}% of 4-tool "
                  f"and {100 * np.mean(wrong[1]):.0f}% of 9-tool screens")
    # filter gain fitted on 4 or 9 tools, tested on the tenth; one inner out-of-fold forecast series per tool
    path = "docs/v8/A1rwWF/posthoc_forecasts.json"
    raw = json.loads(subprocess.run(["git", "-C", str(SUB), "show", f"{manifest()['later_reference']['commit']}:{path}"],
                                    check=True, capture_output=True).stdout)["M0 raw"]["inner"]
    label = {r["event_id"]: r for r in outcomes("nonastreda", "wear110")["landmarks"]}
    grid, table, cover = np.arange(0.05, 1.01, 0.05), {}, {}
    for u, events in inputs("nonastreda", "wear110").items():
        rows = [(e["tau_s"], label[e["event_id"]]["rul_s"]) for e in events
                if e["kind"] == "pass_end" and label[e["event_id"]]["rul_valid"]]
        tau, y = np.array(rows).T
        series = [v for k, v in raw.items() if k.endswith("|" + u)]
        assert all(len(v["x"]) == len(y) for v in series), u
        table[u] = np.mean([[np.abs(filtered(v["x"], tau, g) - y).mean() for g in grid] for v in series], 0)
        cover[u] = np.concatenate([np.abs(np.array(v["x"]) - y) / np.maximum((np.array(v["hi"]) - v["lo"]) / 2, 1)
                                   for v in series])
    gain, scale = {4: [], 9: []}, {4: [], 9: []}
    for u in table:
        rest = [v for v in table if v != u]
        for n in (4, 9):
            for c in itertools.combinations(rest, n):
                k = np.argmin(np.mean([table[v] for v in c], 0))
                gain[n].append((grid[k], table[u][k]))
                q = np.mean([np.quantile(cover[v], 0.9) for v in c])
                scale[n].append((q, np.mean(cover[u] <= q)))
    for n in (4, 9):
        g, s = np.array(gain[n]), np.array(scale[n])
        print(f"  fitted on {n} tools: gain {g[:, 0].min():.2f}-{g[:, 0].max():.2f}, held-out MAE {g[:, 1].mean():.1f} s; "
              f"90% interval scale SD {s[:, 0].std():.3f}, held-out coverage {s[:, 1].mean():.3f}, "
              f"share of cases below 80%: {np.mean(s[:, 1] < 0.8):.2f}")


def increments():
    print("Wear increments: share that fall, and mean / SD, by distance in passes")
    trajectories = later("labelsets/nonastreda-wear-v1/wear.json")["trajectories"]
    for lag in (1, 2, 3, 4, 8):
        falls, ratio = [], []
        for r in trajectories.values():
            key = [tuple(map(int, re.search(r"R(\d+)B(\d)", e["event_id"]).groups())) for e in r]
            w = {4 * run + block: e["wear_um"] for (run, block), e in zip(key, r)}
            d = np.array([w[k] - w[k - lag] for k in w if k - lag in w])
            falls.append((d < 0).mean())
            ratio.append(d.mean() / d.std())
        print(f"  lag {lag}: {100 * np.mean(falls):4.1f}% fall, mean/SD {np.mean(ratio):.2f} "
              f"(range {min(ratio):.2f} to {max(ratio):.2f})")


def photos():
    """Ridge on cutting time plus the previous pass's photo statistics, relative to the tool's first four operations.
    Train on nine tools, test on the tenth; the penalty is chosen by leave-one-tool-out inside the nine."""
    with np.load(ROOT / "artifacts/step01/side_photos.npz") as f:
        stats = dict(zip(f["ids"].tolist(), f["values"]))
    label = {r["event_id"]: r for r in outcomes("nonastreda", "wear110")["landmarks"]}
    data = {}
    for u, events in inputs("nonastreda", "wear110").items():
        passes = [e for e in events if e["kind"] == "pass_end"]
        v = np.array([stats[e["event_id"].split("/")[0]] for e in passes])
        rows = []
        for i, e in enumerate(passes):
            early = [v[j] for j in range(i) if passes[j]["operation"] <= 4]
            change = v[i - 1] - np.median(early, 0) if early else np.zeros(7)
            if label[e["event_id"]]["rul_valid"]:
                rows.append((label[e["event_id"]]["rul_s"], e["tau_s"], *change, *(v[i - 1] if i else np.full(7, np.nan))))
        data[u] = np.array(rows, float)

    def fit_predict(train, test, cols, penalty):
        x = np.concatenate([r[:, cols] for r in train])
        w = np.concatenate([np.full(len(r), 1 / len(r)) for r in train])
        w, y = w / w.sum(), np.concatenate([r[:, 0] for r in train])
        m, s, b = w @ x, 0, w @ y
        s = np.sqrt(w @ (x - m) ** 2) + 1e-9
        z = (x - m) / s
        k = np.linalg.solve(z.T @ (z * w[:, None]) + penalty * np.eye(len(cols)), z.T @ (w * (y - b)))
        return np.maximum((test[:, cols] - m) / s @ k + b, 0)

    miss = lambda p, r: np.abs(p - r[:, 0]).mean()  # noqa: E731
    arms = dict(time=[1], time_and_chip=[1, *range(2, 6)], time_and_workpiece=[1, *range(6, 9)], time_and_both=[1, *range(2, 9)])
    print("Remaining life, mean absolute error on the unseen tool (s):")
    for name, cols in arms.items():
        error = {}
        for u in data:
            rest = [t for t in data if t != u]
            cv = [np.mean([miss(fit_predict([data[t] for t in rest if t != q], data[q], cols, a), data[q]) for q in rest])
                  for a in (0.01, 0.1, 1.0, 10.0)]
            error[u] = miss(fit_predict([data[t] for t in rest], data[u], cols, (0.01, 0.1, 1.0, 10.0)[int(np.argmin(cv))]), data[u])
        print(f"  {name:20} {np.mean(list(error.values())):6.1f}   " + " ".join(f"{u}:{e:.0f}" for u, e in error.items()))


if __name__ == "__main__":
    {"rotations": rotations, "increments": increments, "photos": photos}[sys.argv[1]]()
