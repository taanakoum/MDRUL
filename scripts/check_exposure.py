"""Which inputs make ridge strong? Error with force descriptors only, elapsed use only, and both (inner roles of all folds).

  python -B scripts/check_exposure.py        writes docs/audit/exposure-check.json
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
import data.source  # noqa: E402,F401
import numpy as np  # noqa: E402
from wp02.probes import fit_probe  # noqa: E402

from data import cohort as cohorts  # noqa: E402
from data import features  # noqa: E402
from evaluation import controls  # noqa: E402
from training import refit  # noqa: E402

ARMS = dict(force_only="force_abs", elapsed_only="usage_context", both="usage_abs")


def main():
    s, rows = refit.settings(), {}
    for k in range(10):
        c = features.cohort(k, text="none")
        lab = cohorts.labels(s["dataset"], s["cohort"], sorted(c.fold["train"]), c.events)
        for role in refit.inner_roles(4):
            r = refit.roles(s["dataset"], c.fold, k, role)
            y = {u: {str(e): lab.eligible[str(e)] for e in c.series[u].ids if str(e) in lab.eligible} for u in r["fit"]}
            for name, arm in ARMS.items():
                m = fit_probe({u: c.series[u] for u in r["fit"]}, y, arm, 0.1)
                for part, tools in (("validation_tools", r["predict"]), ("fit_tools", r["fit"])):
                    for u in tools:
                        x = c.series[u]
                        ids = list(map(str, x.ids))
                        v = dict(zip(ids, np.maximum(0, 100 * m.predict(x))))
                        e = controls.score(v, lab.eligible, dict(zip(ids, x.tau)))["mae_s"]
                        rows.setdefault(name, {}).setdefault(part, {}).setdefault(u, []).append(e)
    out = {n: {p: float(np.mean([np.mean(v) for v in d.values()])) for p, d in by.items()} for n, by in rows.items()}
    (ROOT / "docs/audit/exposure-check.json").write_text(json.dumps(dict(mae_s=out), indent=1) + "\n", encoding="utf8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
