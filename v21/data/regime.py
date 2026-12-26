"""What the raw recordings say about the operating settings that the release leaves blank.

The Nonastreda release records no cutting speed, feed or depth. Three quantities can be measured without any label:
  * spindle speed and number of cutting edges, from the once-per-turn line of the force spectrum and its strongest multiple;
  * duration of each pass, the visible effect of the feed schedule;
  * load during the first four passes, before wear dominates: the visible effect of depth, feed and material together.
They are estimates and are named so. The state model may use them only in the arm registered for that (V21-D3), each from
the moment it is known, and never for an interval that began earlier.

  python -B -m v21.data.regime        writes docs/audit/v21-regime.json and cache_root/features/<version>/regime.npz
"""
import json
from pathlib import Path

import data.source  # noqa: F401
import numpy as np

from data.features import folder, raw, rid, save
from data.release import ROOT, Release, inputs

RATE = 1000.0  # samples per second of the recordings


def rotation(x, low=20.0, share=0.05):
    """(turns per second, its share of the power): the lowest spectral line holding at least 5% of the strongest one's power.

    The strongest line itself may be the tooth passing (several per turn), so the lowest strong line is the turn."""
    x = x[np.isfinite(x).all(1)]
    f = np.fft.rfftfreq(len(x), 1 / RATE)
    p = (np.abs(np.fft.rfft((x - x.mean(0)) * np.hanning(len(x))[:, None], axis=0)) ** 2).sum(1)
    around = np.convolve(p, np.ones(5), "same")  # a line spreads over a few bins
    on = (f >= low) & (around >= share * around[f >= low].max())
    first = np.flatnonzero(on)[0]
    k = first + int(np.argmax(p[first: first + 6]))
    return float((f[k - 2: k + 3] * p[k - 2: k + 3]).sum() / p[k - 2: k + 3].sum()), float(around[k] / p[f > 5].sum())


def lines(x, turn):
    """Share of spectral power (above 5 Hz) at each of the first six multiples of the turning frequency."""
    x = x[np.isfinite(x).all(1)]
    f = np.fft.rfftfreq(len(x), 1 / RATE)
    p = (np.abs(np.fft.rfft((x - x.mean(0)) * np.hanning(len(x))[:, None], axis=0)) ** 2).sum(1)
    return np.array([p[abs(f - k * turn) < 0.6].sum() for k in range(1, 7)]) / p[f > 5].sum()


def main():
    from scipy.io import loadmat

    rows = loadmat(raw() / "forces_xyz_raw.mat", variable_names=["baseDatastore"], simplify_cells=True)["baseDatastore"]
    waves = {Path(str(r[0])).stem: np.asarray(r[3]).T for r in rows}
    native = {r["rid"]: r for r in Release().read("nonastreda/native-source-index.json")}
    ids, turn, sharp, share, report = [], [], [], [], {}
    for u, events in inputs("nonastreda", "wear110").items():
        mine = []
        for e in events:
            if e["kind"] == "pass_end" and e["source_id"]:
                i, n = rid(e), native[rid(e)]
                x = waves[i][n["start_sample"]: n["stop_sample"]][-8192:]
                t, s = rotation(x)
                ids.append(i), turn.append(t), sharp.append(s), share.append(lines(x, 200 / 3))
                mine.append((t, e["dt_s"], *share[-1]))
        m = np.array(mine)
        report[u] = dict(passes=len(m), turns_per_s_median=round(float(np.median(m[:, 0])), 2),
                         passes_within_1_percent_of_66_67=int((abs(m[:, 0] - 200 / 3) < 0.67).sum()),
                         median_pass_s=round(float(np.median(m[:, 1])), 1),
                         power_share_by_multiple=[round(float(v), 3) for v in np.median(m[:, 2:], 0)])
    save("regime", ids=ids, turn=turn, turn_share=sharp, share=share)
    (ROOT / "docs/audit/v21-regime.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf8")
    print(json.dumps(report, indent=1), folder())


if __name__ == "__main__":
    main()
