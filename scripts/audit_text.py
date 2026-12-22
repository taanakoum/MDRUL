"""Synthetic text and descriptor audit on the real Nonastreda recordings. Reads no wear value and no label.

  python -B scripts/audit_text.py features   descriptors and chip/workpiece statistics -> artifacts/step01/*.npz
  python -B scripts/audit_text.py checks     Q3 (causal, clean, sourced text) and Q4 (redundant relative slots)
"""
import json
import subprocess
import sys
import types
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / "vendor/hmm_model"
sys.path[:0] = [str(ROOT), str(SUB)]
sys.dont_write_bytecode = True
from data.provenance import check_text, chips_only, sources  # noqa: E402
from data.release import Release, inputs, manifest  # noqa: E402

OUT = ROOT / "artifacts/step01"
RAW = Path(yaml.safe_load((ROOT / "paths.local.yaml").read_text())["raw_root"]) / "raw/nonastreda"


def generator():
    """wp09/maintenance_log.py exactly as committed at the later commit (its hash is in manifest.json)."""
    import hashlib
    m = manifest()["later_reference"]
    path = "wp09/maintenance_log.py"
    code = subprocess.run(["git", "-C", str(SUB), "show", f"{m['commit']}:{path}"], check=True, capture_output=True).stdout
    if hashlib.sha256(code).hexdigest() != m["files_sha256"][path]:
        raise ValueError("text generator changed")
    module = types.ModuleType("maintenance_log")
    exec(compile(code, path, "exec"), module.__dict__)
    return module


def side(rid):
    return generator().photo_stats(RAW / f"chip/{rid}.jpg", RAW / f"work/{rid}.png")


def features():
    from scipy.io import loadmat
    from wp02.features import physical_features
    native = {r["rid"]: r for r in Release().read("nonastreda/native-source-index.json")}
    ids = sorted(native)
    with ProcessPoolExecutor(3) as pool:
        photos = np.array(list(pool.map(side, ids, chunksize=16)))
    np.savez(OUT / "side_photos.npz", ids=ids, values=photos)
    rows = loadmat(RAW / "forces_xyz_raw.mat", variable_names=["baseDatastore"], simplify_cells=True)["baseDatastore"]
    absolute, joint = {}, {}
    for r in rows:
        rid = Path(str(r[0])).stem
        lo, hi = native[rid]["start_sample"], native[rid]["stop_sample"]
        x = np.asarray(r[3]).T[max(lo, hi - 8192):hi]
        absolute[rid], joint[rid] = physical_features(x, np.arange(len(x)) / 1000, 1000.0)
    np.savez(OUT / "descriptors.npz", ids=ids, absolute=[absolute[i] for i in ids], joint=[joint[i] for i in ids])
    print("saved", len(ids), "passes")


def checks():
    from wp02.features import replay
    from wp06.multimodal_features import report_text
    ml = generator()
    with np.load(OUT / "side_photos.npz") as f:
        photos = dict(zip(f["ids"].tolist(), f["values"]))
    with np.load(OUT / "descriptors.npz") as f:
        absolute, joint = (dict(zip(f["ids"].tolist(), f[k])) for k in ("absolute", "joint"))
    total = dict(texts=0, numbers=set(), words=set(), forbidden=0, future=0, wrong_source=0, perturbed=0, with_workpiece_in_hmm_text=0)
    shift, same, rows = [], [], 0
    for u, events in inputs("nonastreda", "wear110").items():
        passes = [e for e in events if e["kind"] == "pass_end"]
        rid = lambda e: e["event_id"].rsplit("/", 1)[0]  # noqa: E731
        force = {e["event_id"]: report_text(absolute[rid(e)][:, 1]) for e in passes if e["source_id"]}
        own = {rid(e): chips_only(photos[rid(e)]) for e in passes}  # default text: no workpiece sentence
        full = ml.tool_logs(events, force, {rid(e): photos[rid(e)] for e in passes})
        total["with_workpiece_in_hmm_text"] += sum("Workpiece surface" in t for t in full.values())
        for style in ("numbers", "words"):
            logs = ml.tool_logs(events, force, own, style=style)
            total[style] |= set(logs.values())
            for t in logs.values():
                check_text(t)
                total["forbidden"] += any(w in t.lower() for w in ml.FORBIDDEN)
            for n in range(1, len(events) + 1):  # any text must be the same when nothing after it exists
                head = ml.tool_logs(events[:n], force, own, style=style)
                total["future"] += any(logs[k] != t for k, t in head.items())
        logs, roots = ml.tool_logs(events, force, own), sources(events, own)
        total["texts"] += len(logs)
        for r in own:  # change one photo; only texts that list it as a source may change
            changed = ml.tool_logs(events, force, {**own, r: own[r] * 1.7 + 0.1})
            for k in logs:
                if changed[k] != logs[k]:
                    total["perturbed"] += 1
                    total["wrong_source"] += f"chip:{r}" not in roots[k].get("text_chips", ())
        ops = np.array([e["operation"] for e in passes])
        a = np.array([absolute[rid(e)] if e["source_id"] else np.full((3, 8), np.nan) for e in passes])
        j = np.array([joint[rid(e)] if e["source_id"] else np.full(12, np.nan) for e in passes])
        # the guide's extra subtraction, written out: current value minus the median of earlier values at operation <= 4
        value, _ = replay(ops, a, j, np.zeros((3, 8)))
        value = value.reshape(-1)[: len(ops) * 60].reshape(-1, 60)
        blocks = value[:, :48].reshape(-1, 3, 2, 8)  # axis x (absolute, relative) x descriptor
        early = blocks[ops <= 4]
        if not np.isfinite(early).any():
            continue
        again = blocks - np.nanmedian(early, 0)
        late = (ops > 4) & np.isfinite(blocks[:, 0, 0, 0])
        rows += int(late.sum())
        same.append(np.nanmax(np.abs(again[late][:, :, 0] - blocks[late][:, :, 1])))
        shift.append(np.nanmax(np.nanstd(again[late][:, :, 1] - blocks[late][:, :, 1], axis=0)))
    report = {k: len(v) if isinstance(v, set) else v for k, v in total.items()}
    report.update(late_passes=rows, relative_of_absolute_max_difference=float(max(same)),
                  relative_of_relative_max_within_tool_sd=float(max(shift)), tools_checked_q4=len(same))
    (OUT / "text.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    {"features": features, "checks": checks}[sys.argv[1]]()
