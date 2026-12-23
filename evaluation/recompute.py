"""Second computation of a report's main numbers, in plain Python and without evaluation/metrics.py or report.py.

  python -B -m evaluation.recompute docs/results/wave1.json [--final]

Per-tool formulas are those of WP09's own independent checker. Truth for inner forecasts is the value stored with them;
for the final report the label file is read here a second time, after the report has logged the look.
"""
import argparse
import json
import sys
from pathlib import Path

import data.source  # noqa: F401
from wp09.recompute import mean, per_tool

from training import refit

NATURAL = "physical/natural"
NAMES = dict(mae_s="mae", nll="nll", coverage90="cov", interval_score_s="score")


def files(report, name, final):
    role = "refit" if final else "inner*"
    pattern = f"{name}/seed*/r{report['rotations']}/fold*/{role}.json"
    keep = {f"seed{s}" for s in report["seeds"]}, {f"fold{k}" for k in report["folds"]}
    return [p for p in sorted(refit.runs().glob(pattern)) if p.parts[-4] in keep[0] and p.parts[-2] in keep[1]]


def numbers(paths, truth=None):
    """{metric: equal-tool mean}; a tool forecast several times is averaged first."""
    rows = {}
    for path in paths:
        for u, views in json.loads(path.read_bytes())["predictions"].items():
            p = views[NATURAL]
            y = {e: v for e, v in zip(p["events"], p["y"]) if v} if truth is None else truth
            rows.setdefault(u, []).append(per_tool(p, y, 1.0))
    return {k: mean(mean(r[short] for r in v) for v in rows.values()) for k, short in NAMES.items()}


def check(report, final=False, truth=None):
    """Largest relative difference between the report and this computation."""
    worst = 0.0
    for name, row in report["arms"].items():
        for k, v in numbers(files(report, name, final), truth).items():
            worst = max(worst, abs(row["scores"][k] - v) / max(1.0, abs(v)))
    return worst


def main():
    a = argparse.ArgumentParser()
    a.add_argument("report", type=Path)
    a.add_argument("--final", action="store_true")
    x = a.parse_args()
    truth = None
    if x.final:
        from data.release import outcomes

        s = refit.settings()
        truth = {r["event_id"]: r["rul_s"] for r in outcomes(s["dataset"], s["cohort"])["landmarks"] if r["rul_valid"] and r["rul_s"] > 0}
    worst = check(json.loads(x.report.read_bytes()), x.final, truth)
    print(f"largest relative difference {worst:.2e}")
    sys.exit(worst > 1e-9)


if __name__ == "__main__":
    main()
