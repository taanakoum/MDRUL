"""Are Nonastreda photos independent observations? Finds near-copies between passes and tools and groups them by type.

  python -B scripts/audit_photos.py cache    small grey copies of all 1,536 photos -> artifacts/step01/thumbs.npz
  python -B scripts/audit_photos.py          near-copies, image types, and how the types line up with stage and life

The second command reads class labels and 110 um endpoints of all ten tools (docs/EXPOSURE.md). Nothing is fitted.
"""
import csv
import json
import re
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
from data.release import Release, inputs, outcomes  # noqa: E402

OUT = ROOT / "artifacts/step01"
RAW = Path(yaml.safe_load((ROOT / "paths.local.yaml").read_text())["raw_root"]) / "raw/nonastreda"
KINDS = dict(tool="jpg", chip="jpg", work="png")
order = lambda r: tuple(map(int, re.findall(r"\d+", r)))  # noqa: E731


def small(rid):
    from PIL import Image
    out = []
    for kind, ext in KINDS.items():
        with Image.open(RAW / kind / f"{rid}.{ext}") as im:
            out.append(np.asarray(im.convert("L").resize((64, 64), Image.Resampling.BOX), np.float32))
    return out


def cache():
    ids = sorted((r["rid"] for r in Release().read("nonastreda/native-source-index.json")), key=order)
    with ProcessPoolExecutor(3) as pool:
        x = np.array(list(pool.map(small, ids, chunksize=8)))
    np.savez(OUT / "thumbs.npz", ids=ids, **{k: x[:, i] for i, k in enumerate(KINDS)})
    print("saved", x.shape)


def groups(near):
    """Connected components of the near-copy graph."""
    label, n = np.full(len(near), -1), 0
    for i in range(len(near)):
        if label[i] < 0:
            stack = [i]
            while stack:
                k = stack.pop()
                if label[k] < 0:
                    label[k] = n
                    stack += list(np.flatnonzero(near[k] & (label < 0)))
            n += 1
    return label


def work_types(v):
    """1, 2 or 3 for each workpiece image, from pixels only: dark patterns, then the two bright families."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    kind = np.ones(len(v), int)
    bright = np.flatnonzero(v.mean((1, 2)) > 100)
    z = v[bright].reshape(len(bright), -1)
    d = 1 - np.corrcoef(z)
    np.fill_diagonal(d, 0)
    half = fcluster(linkage(squareform(d, checks=False), "average"), 2, "maxclust")
    first = half[0]  # photos are in time order within a tool, so the first bright one opens the second family
    kind[bright] = np.where(half == first, 2, 3)
    return kind


def describe_types(kind, v, ids, tool, run, stage, tau, end):
    z = v.reshape(len(v), -1)
    c = np.corrcoef(z)
    other = tool[:, None] != tool[None]
    out = dict(match_between_tools={}, stages={}, tools={})
    for k in (1, 2, 3):
        m = kind == k
        out["match_between_tools"][k] = round(float(c[np.ix_(m, m)][other[np.ix_(m, m)]].mean()), 3)
        out["stages"][k] = dict(Counter(stage[m].tolist()))
    out["runs_with_mixed_types"] = sum(len(set(kind[(tool == u) & (run == r)])) > 1 for u, r in set(zip(tool, run)))
    for u in sorted(set(tool), key=lambda t: int(t[1:])):
        k = np.flatnonzero(tool == u)
        out["tools"][u] = dict(types="".join(map(str, kind[k])), in_order=bool((np.diff(kind[k]) >= 0).all()),
                               type_2_starts=round(tau[ids[k[kind[k] == 2][0]]] / end[u], 2),
                               type_3_starts=round(tau[ids[k[kind[k] == 3][0]]] / end[u], 2))
        print(f"  {u:4}", out["tools"][u])
    print("  ", {k: v for k, v in out.items() if k != "tools"})
    return out


def life_from_type(kind, tool):
    """Leave one tool out. Mean remaining life given the previous pass's image type and passes since it appeared.
    Controls: mean life minus elapsed time, and the same estimator given only the pass count. No sensor is used."""
    events = inputs("nonastreda", "wear110")
    label = {r["event_id"]: r for r in outcomes("nonastreda", "wear110")["landmarks"]}
    data = {}
    for u, g in events.items():
        k, rows = kind[tool == u], []
        passes = [e for e in g if e["kind"] == "pass_end"]
        assert len(passes) == len(k)
        start = 0
        for i, e in enumerate(passes):
            if i > 1 and k[i - 1] != k[i - 2]:
                start = i - 1
            if label[e["event_id"]]["rul_valid"]:
                rows.append((e["tau_s"], label[e["event_id"]]["rul_s"], k[i - 1] if i else 1, i - start, i))
        data[u] = np.array(rows, float)
    error = dict(constant={}, elapsed={}, pass_count={}, image_type={})
    for u, test in data.items():
        train = [r for t, r in data.items() if t != u]
        flat, life = np.concatenate(train), np.mean([r[0, 0] + r[0, 1] for r in train])

        def local_mean(rows, column, at):  # weights fall off over about two passes
            w = np.exp(-0.5 * ((rows[:, column] - at) / 2) ** 2) + 1e-9
            return (w * rows[:, 1]).sum() / w.sum()

        error["pass_count"][u] = np.abs([local_mean(flat, 4, r[4]) - r[1] for r in test]).mean()
        error["image_type"][u] = np.abs([local_mean(flat[flat[:, 2] == r[2]] if (flat[:, 2] == r[2]).any() else flat, 3, r[3])
                                         - r[1] for r in test]).mean()
        error["constant"][u] = np.abs(np.mean([r[:, 1].mean() for r in train]) - test[:, 1]).mean()
        error["elapsed"][u] = np.abs(np.maximum(life - test[:, 0], 0) - test[:, 1]).mean()
    out = {k: dict(mean=round(float(np.mean(list(v.values()))), 1), tools={u: round(float(x)) for u, x in v.items()}) for k, v in error.items()}
    print("  remaining life, mean absolute error (s):", {k: v["mean"] for k, v in out.items()}, out["image_type"]["tools"], out["elapsed"]["tools"])
    return out


def report():
    with np.load(OUT / "thumbs.npz") as f:
        ids, x = f["ids"].tolist(), {k: f[k] for k in KINDS}
    tool = np.array([r.split("R")[0] for r in ids])
    run = np.array([order(r)[1] for r in ids])
    with (RAW / "labels.csv").open(encoding="utf-8-sig") as f:
        stage = {r["id"]: r["image_label"] for r in csv.DictReader(f)}
    stage = np.array([stage[r] for r in ids])
    end = {t["tool"]: t["endpoint_s"] for t in outcomes("nonastreda", "wear110")["tails"]}
    tau = {e["event_id"].split("/")[0]: e["tau_s"] for g in inputs("nonastreda", "wear110").values() for e in g}
    result = {}
    for kind, v in x.items():
        z = v.reshape(len(v), -1)
        z = (z - z.mean(1, keepdims=True)) / z.std(1, keepdims=True)
        c = z @ z.T / z.shape[1]
        other = tool[:, None] != tool[None]
        best = np.where(other, c, -1).max(1)
        same_run = (~other) & (run[:, None] == run[None]) & ~np.eye(len(ids), dtype=bool)
        row = dict(median_best_match_in_another_tool=float(np.median(best)), share_above_0_9=float(np.mean(best > 0.9)),
                   share_above_0_99=float(np.mean(best > 0.99)), median_match_within_run=float(np.median(c[same_run])),
                   median_match_between_tools=float(np.median(c[other])))
        g = groups(c > 0.9)
        sizes = Counter(g.tolist())
        big = [k for k, n in sizes.most_common() if n >= 20]
        row["groups_of_20_or_more"] = [dict(photos=sizes[k], tools=len(set(tool[g == k])), stages=dict(Counter(stage[g == k].tolist())))
                                       for k in big]
        result[kind] = row
        print(kind, json.dumps(row))
    types = work_types(x["work"])
    result["work_types"] = describe_types(types, x["work"], ids, tool, run, stage, tau, end)
    result["life_from_type"] = life_from_type(types, tool)
    (OUT / "photos.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf8")


if __name__ == "__main__":
    cache() if sys.argv[1:] == ["cache"] else report()
