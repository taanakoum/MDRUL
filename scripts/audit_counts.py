"""Recompute every count in guide section 2 (and the delay figures of section 3) and compare. Nothing is adjusted to agree.

  python -B scripts/audit_counts.py    prints the comparison, writes docs/audit/step-01-counts.json and step-01-groups.md

Uses the raw checks in artifacts/step01/ when they exist (scripts/audit_raw.py).
"""
import csv
import hashlib
import json
import subprocess
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
from data.provenance import crossing, split_groups  # noqa: E402
from data.release import Release, inputs, later, outcomes  # noqa: E402

RAW = Path(yaml.safe_load((ROOT / "paths.local.yaml").read_text())["raw_root"])
LABELS = RAW / "extracted/matwi/labels.csv"
DEV12 = [f"Set{i:02}" for i in (1, 3, 4, 5, 6, 9, 10, 11, 12, 13, 15, 16)]  # sets behind the published fractions
AXES = ("accelerometer", "acoustic", "Fx", "Fy", "Fz")
natural = lambda u: int("".join(c for c in u if c.isdigit()))  # noqa: E731


def timeline(dataset, cohort):
    """Per-tool counts of one cohort."""
    targets = outcomes(dataset, cohort)
    valid = {r["event_id"]: r["rul_valid"] for r in targets["landmarks"]}
    tails = {t["tool"]: t for t in targets["tails"]}
    rows = {}
    for u, events in inputs(dataset, cohort).items():
        ends = [e for e in events if e["kind"] == "pass_end"]
        photos = [e for e in events if e["kind"] == "inspection"]
        rows[u] = dict(
            pass_ends=len(ends), inspections=len(photos), valid_queries=sum(valid[e["event_id"]] for e in events),
            no_force=sum(e["source_id"] is None for e in ends),
            valid_no_force=sum(e["source_id"] is None and valid[e["event_id"]] for e in ends),
            zero_exposure_inspections=sum(e["dt_s"] == 0 for e in photos),
            endpoint_kind=tails[u]["endpoint_kind"], endpoint_rule=tails[u]["endpoint_rule"],
            endpoint_s=round(tails[u]["endpoint_s"], 3), last_input_s=round(events[-1]["tau_s"], 3))
    return rows


def delays():
    """Wall seconds from the end of the latest recording to each MATWI photo."""
    out = {}
    for u, events in inputs("matwi").items():
        end = None
        for e in events:
            if e["kind"] == "pass_end":
                end = e["capture_ns"]
            else:
                out[e["event_id"]] = (u, (e["capture_ns"] - end) / 1e9 if end else None)
    return out


def wear():
    """Expert wear per MATWI set in photo order, and the 200 um three-photo confirmation rule of the earlier audit."""
    with LABELS.open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["wear"] and r["ImageDateTime"]]
    out = {}
    for s in sorted({int(r["Set"]) for r in rows}):
        g = sorted((r["ImageDateTime"], float(r["wear"]), r["type"], r["ImageName"]) for r in rows if int(r["Set"]) == s)
        w = [x[1] for x in g]
        hit = next((i for i in range(len(w) - 2) if w[i] >= 200 and np.median(w[i:i + 3]) >= 200), None)
        out[f"Set{s:02}"] = dict(readings=len(w), last=w[-1], max=max(w), falls=int((np.diff(w) < 0).sum()),
                                 largest_fall=float(max(-np.diff(w).min(), 0)), crosses_200=hit is not None,
                                 types=dict(Counter(x[2] for x in g)))
    return out


def raw(name):
    p = ROOT / f"artifacts/step01/{name}.json"
    return json.loads(p.read_bytes()) if p.exists() else None


def main():
    release = Release()
    result, checks = {}, []

    def compare(section, what, guide, found, note=""):
        checks.append(dict(section=section, item=what, guide=guide, found=found, match=guide == found, note=note))

    cohorts = {"nonastreda release": timeline("nonastreda", "release"), "matwi release": timeline("matwi", "release"),
               "nonastreda wear110": timeline("nonastreda", "wear110")}
    result["per_tool"] = cohorts
    total = {c: {k: sum(r[k] for r in rows.values()) for k in ("pass_ends", "inspections", "valid_queries", "no_force",
             "valid_no_force", "zero_exposure_inspections")} | dict(tools=len(rows)) for c, rows in cohorts.items()}
    result["totals"] = total
    for name, guide in {"nonastreda release": (10, 313, 303, 303, 76, 303), "matwi release": (17, 1700, 1663, 1683, 0, 1663)}.items():
        keys = ("tools", "pass_ends", "inspections", "valid_queries", "valid_no_force", "zero_exposure_inspections")
        for k, g in zip(keys, guide):
            compare("2.1", f"{name}: {k}", g, total[name][k])
    compare("2.1", "nonastreda release: pass ends without force", 79, total["nonastreda release"]["no_force"])
    groups = release.read("nonastreda/duplicate-decisions.json")
    compare("2.1", "nonastreda duplicate force groups", 132, len(groups["force"]))
    compare("2.1", "nonastreda redundant members", 134, sum(len(g["members"]) - 1 for g in groups["force"]))
    native = release.read("nonastreda/native-source-index.json")
    compare("2.2", "nonastreda observations", 512, len(native))

    # independent recount of duplicates and crossings, from hashes alone
    counts = Counter(r["hash"] for r in native)
    result["duplicates_recounted"] = dict(groups=sum(n > 1 for n in counts.values()),
                                          redundant=sum(n - 1 for n in counts.values()))
    index, group = release.read("matwi/native-source-index.json"), {d: split_groups(d) for d in ("nonastreda", "matwi")}
    mset = lambda n: group["matwi"][f"Set{int(n.split('/')[0][3:]):02}"]  # noqa: E731
    cross = {
        "nonastreda force": crossing((r["hash"], group["nonastreda"][r["tool"]], r["rid"]) for r in native),
        "nonastreda tool photo": crossing((r["image_hash"], group["nonastreda"][r["tool"]], r["rid"]) for r in native),
        "matwi files": crossing((i["file_sha256"], mset(n), n) for n, i in index.items()),
        "matwi force": crossing((i["hash"], mset(n), n) for n, i in index.items() if "hash" in i),
        "between datasets": crossing([(r["hash"], "nonastreda", r["rid"]) for r in native]
                                     + [(i["hash"], "matwi", n) for n, i in index.items() if "hash" in i])}
    same = Counter(i["file_sha256"] for i in index.values())
    result["matwi_repeated_files"] = sum(n > 1 for n in same.values())
    non = raw("nonastreda")
    if non:
        for kind in ("chip", "work"):
            cross[f"nonastreda {kind} photo"] = crossing(
                (h, group["nonastreda"][n.split("/")[1].split("R")[0]], n) for n, h in non["photo_hashes"].items()
                if n.startswith(kind))
    result["crossing_groups"] = {k: v for k, v in cross.items()}
    compare("11.3", "hashes that cross physical groups", 0, sum(map(len, cross.values())))

    # MATWI photo delay
    d = delays()
    values = np.array([v for _, v in d.values() if v is not None])
    for what, g, f in (("minimum", 29.34, values.min()), ("median", 31.35, np.median(values)),
                       ("90th percentile", 48.98, np.quantile(values, 0.9)), ("maximum", 239559.52, values.max())):
        compare("3", f"matwi photo delay, {what} (s)", g, round(float(f), 2))
    result["delays_over_1h"] = sorted(([e, u, round(v, 2)] for e, (u, v) in d.items() if v and v > 3600), key=lambda r: -r[2])
    result["photos_before_first_recording"] = [e for e, (_, v) in d.items() if v is None]
    result["delay_by_set"] = {u: dict(n=len(x), median=round(float(np.median(x)), 2), max=round(max(x), 2)) for u in cohorts["matwi release"]
                              if (x := [v for t, v in d.values() if t == u and v is not None])}
    # does the photo belong to the pass it is attached to? compare with the publisher's own pairing
    labels = {}
    with LABELS.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r["ImageFile"] and r["SensorFile"]:
                labels[r["ImageFile"].removeprefix("MATWI/") + "/image"] = r["SensorFile"].removeprefix("MATWI/") + "/end"
    last, paired = None, Counter()
    for events in inputs("matwi").values():
        order = []
        for e in events:
            if e["kind"] == "pass_end":
                last = e["event_id"]
                order.append(last)
            elif e["event_id"] in labels:
                p = labels[e["event_id"]]
                paired["same pass" if p == last else "earlier pass" if p in order else "later pass"] += 1
            else:
                paired["no publisher pair"] += 1
    result["photo_pairing"] = dict(paired)

    # MATWI wear (published expert readings)
    w = wear()
    result["matwi_wear"] = w
    ends = [w[u]["last"] for u in DEV12]
    compare("2.3", "terminal wear of the 12 development sets, min-max (um)", [45.0, 450.0], [min(ends), max(ends)])
    compare("2.3", "development sets crossing 200 um", 7, sum(w[u]["crosses_200"] for u in DEV12))
    compare("2.3", "development sets that never reach 200 um", [1, 6, 9, 13], [natural(u) for u in DEV12 if w[u]["max"] < 200])
    result["all_sets_terminal_wear"] = [min(r["last"] for r in w.values()), max(r["last"] for r in w.values())]
    result["all_sets_crossing_200"] = sum(r["crosses_200"] for r in w.values())
    end_wear = {}
    for u, r in later("labelsets/nonastreda-wear-v1/wear.json")["trajectories"].items():
        by = {e["event_id"]: e["wear_um"] for e in r}
        stop = [e for e in inputs("nonastreda")[u] if e["kind"] == "pass_end"][-1]["event_id"]
        end_wear[u] = by[stop]
    result["nonastreda_wear_at_dulled"] = end_wear
    compare("2.2", "wear at first dulled, T6 and T8 (um)", [76, 65], [round(end_wear["T6"]), round(end_wear["T8"])])
    six = [end_wear[f"T{i}"] for i in (1, 2, 4, 7, 9, 10)]
    compare("2.2", "wear at first dulled, six other tools (um)", [109, 119], [round(min(six)), round(max(six))],
            "T3 and T5 are outside the guide's eight tools: " + ", ".join(f"{u} {end_wear[u]:.0f}" for u in ("T3", "T5")))

    # MATWI channel validity from raw recordings
    sensors = raw("matwi")
    if sensors:
        files = sensors["files"]
        by = {}
        for n, r in files.items():
            by.setdefault(mset(n), []).append(r)
        share = lambda sets, span: [round(float(np.mean([r[span][c] == "valid" for u in sets for r in by[u]])), 2) for c in range(5)]  # noqa: E731
        for a, g, f in zip(AXES, (0.98, 1.0, 0.75, 0.90, 0.59), share(DEV12, "window")):
            compare("2.3", f"valid fraction {a}, 12 development sets, last 8.192 s", g, f)
        result["validity"] = dict(window_12=share(DEV12, "window"), window_17=share(by, "window"), full_17=share(by, "full"),
                                  per_set={u: {a: dict(Counter(r["window"][c] for r in by[u])) for c, a in enumerate(AXES)}
                                           for u in sorted(by)})
        lost = lambda c: {u: np.mean([r["window"][c] != "valid" for r in by[u]]) for u in by}  # noqa: E731
        compare("2.3", "sets with Fz invalid in a quarter of passes or more, besides Set03", [4, 5, 6, 10, 11],
                sorted(natural(u) for u, x in lost(4).items() if x >= 0.25 and u != "Set03"), "Set08: 20%")
        compare("2.3", "sets with Fx invalid in most passes, besides Set03", [12, 16],
                sorted(natural(u) for u, x in lost(2).items() if x > 0.5 and u != "Set03"), "Set01: 35%")
        bad = {k: [n for n, r in files.items() if not r[k]] for k in ("file", "force_hash", "clock", "finite", "increasing")}
        result["matwi_raw"] = dict(sensor_files=len(files), failures={k: len(v) for k, v in bad.items()},
                                   fs_hz=[round(min(r["fs_hz"] for r in files.values()), 1), round(max(r["fs_hz"] for r in files.values()), 1)],
                                   duration_s=[round(min(r["duration_s"] for r in files.values()), 2), round(max(r["duration_s"] for r in files.values()), 2)])
    cut = raw("cutting")
    if cut:
        rows = {}
        for n, r in cut["files"].items():
            x = r.get("Fy") or r["accelerometer"]
            rows.setdefault(mset(n), []).append((r["recorded_s"], x["cutting_s"], x["window_share"]))
        every = np.concatenate(list(rows.values()))
        result["matwi_cutting"] = dict(
            per_set={u: dict(zip(("recorded_s", "cutting_s", "window_share"), np.median(x, 0).round(2).tolist())) for u, x in rows.items()},
            cutting_share_of_recorded_time=round(float(every[:, 1].sum() / every[:, 0].sum()), 3),
            passes_with_under_half_of_window_cutting=round(float(np.mean(every[:, 2] < 0.5)), 3),
            passes_with_under_a_tenth_of_window_cutting=round(float(np.mean(every[:, 2] < 0.1)), 3))
    result["photo_independence"], result["text"] = raw("photos"), raw("text")
    pictures = raw("images")
    if pictures:
        result["matwi_photos"] = dict(files=len(pictures["files"]), failures=sum(not v for v in pictures["files"].values()))
    if non:
        p = non["passes"].values()
        result["nonastreda_raw"] = dict(files=len(non["published"]), failures=sum(not v for v in non["published"].values()),
                                        passes=len(p), wrong={k: sum(not r[k] for r in p) for k in ("force_hash", "trim", "finite")},
                                        window_valid=[round(float(np.mean([r["window"][c] == "valid" for r in p])), 3) for c in range(3)],
                                        by_tool={u: [round(float(np.mean([r["window"][c] == "valid" for k, r in non["passes"].items() if k.split("R")[0] == u])), 2)
                                                     for c in range(3)] for u in cohorts["nonastreda release"]})
    # clock: how much of the exposure is estimated rather than recorded
    slots = release.read("nonastreda/non-gap-v1/source-audit.json")
    result["nonastreda_clock"] = {u: dict(slots=len(x), estimated=sum(s["source"] == "prior_recorded_median" for s in x),
                                          copied_timing=sum(s.get("duration_uncertainty") == "copy timing proxy" for s in x))
                                  for u in cohorts["nonastreda release"] if (x := [s for s in slots if s["tool"] == u])}
    config = hashlib.sha256((ROOT / "configs/datasets.yaml").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    result = dict(run_id=f"step01-audit-{config[:8]}", config_sha256=config, commit=commit,
                  written=datetime.now().isoformat(timespec="seconds"), comparison=checks, **result)
    out = ROOT / "docs/audit"
    out.mkdir(parents=True, exist_ok=True)
    (out / "step-01-counts.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf8", newline="\n")
    (out / "step-01-groups.md").write_text(table(result), encoding="utf8", newline="\n")
    for c in checks:
        print("ok  " if c["match"] else "DIFF", c["section"], c["item"], "| guide", c["guide"], "| found", c["found"], c["note"])
    return result


def table(r):
    lines = [f"# Step 1: per-tool table\n\nGenerated by `scripts/audit_counts.py`, run `{r['run_id']}`. Do not edit by hand.\n"]
    for c, rows in r["per_tool"].items():
        ds = c.split()[0]
        lines.append(f"\n## {c}\n\n| Tool | Pass ends | Inspections | Valid queries | No force | Endpoint kind | Endpoint (s) | Last input (s) |"
                     + (" Median / max photo delay (s) | Cutting / recorded per pass (s) | Share of last 8 s in cut | Invalid channels in the last 8.192 s (passes) |" if ds == "matwi" else
                        " Estimated slots | Copied timing |"))
        lines.append("|---|---:|---:|---:|---:|---|---:|---:|" + ("---|---|---:|---|" if ds == "matwi" else "---:|---:|"))
        for u in sorted(rows, key=natural):
            x = rows[u]
            line = f"| {u} | {x['pass_ends']} | {x['inspections']} | {x['valid_queries']} | {x['no_force']} | {x['endpoint_kind']} | {x['endpoint_s']:,.0f} | {x['last_input_s']:,.0f} |"
            if ds == "matwi":
                y = r["delay_by_set"][u]
                line += f" {y['median']:.0f} / {y['max']:,.0f} |"
                z = r["matwi_cutting"]["per_set"][u]
                line += f" {z['cutting_s']:.0f} / {z['recorded_s']:.0f} | {100 * z['window_share']:.0f}% |"
                v = r.get("validity", {}).get("per_set", {}).get(u, {})
                line += " " + (", ".join(f"{a} {n - s.get('valid', 0)}/{n}" for a, s in v.items() if (n := sum(s.values())) != s.get("valid", 0)) or "none") + " |"
            else:
                y = r["nonastreda_clock"][u]
                line += f" {y['estimated']} | {y['copied_timing']} |"
            lines.append(line)
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
