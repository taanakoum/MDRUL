"""Fingerprint every packed input of the five released folds: IDs, masks, clocks, values and training-only references.

Called once per side by scripts/run_parity.py. "original" imports WP09 from its own checkout, without the wrapper.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
from data import events as seen  # noqa: E402
from data.release import inputs as released  # noqa: E402


def loader(side, out):
    """(wp09.train, function giving fold, series, tails, labels and events of one outer fold)."""
    if side == "wrapper":
        from evaluation import baseline

        wp09 = baseline.connect(out.parent / "wrapper")
        return wp09.train, lambda k: baseline.inputs(wp09, "nonastreda", k)
    sys.path.insert(0, str(Path.cwd()))
    from wp09 import paths, train

    paths.use_all_tool_caches()
    from wp07_repair.inputs import events_for

    def load(k):
        fold, series, tails, labels = train.load_outer("nonastreda", k)
        return fold, series, tails, labels, events_for("nonastreda", series)

    return train, load


def main(side, out):
    out = Path(out)
    train, load = loader(side, out)
    from wp02.features import fallback_reference
    from wp05.batch import pack
    from wp05.pilot import suites
    from wp05.replay import View, replay

    release = released("nonastreda")
    batches, roles, scope, table = {}, {}, {}, {}
    for k in range(5):
        fold, series, tails, labels, events = load(k)
        if set(labels) & {str(e) for u in fold["test"] for e in series[u].ids} or set(tails) & set(fold["test"]):
            raise ValueError("outcomes of a test tool were loaded")
        scope[k] = dict(tails=sorted(tails), labels=len(labels))
        roles[k] = {r: train.roles_split("nonastreda", k, fold, r) for r in train.ROLES}
        fallback = fallback_reference([series[u] for u in roles[k]["refit"]["fit"]])
        for u in sorted(events):
            seen.check(events[u], release[u])
            table[u] = seen.table(replay(events[u], View("physical"))[0])
            for name, view in suites(large=True):
                batches[f"fold{k}/{u}/{name}"] = seen.fingerprint(pack([replay(events[u], view)[0]], fallback))
    rows = sum(map(len, table.values()))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(batches=batches, roles=roles, scope=scope, table=table, rows=rows), indent=1),
                   encoding="utf8")
    print(len(batches), "batches,", rows, "forecast rows")


if __name__ == "__main__":
    main(*sys.argv[1:])
