"""The report as four separate clauses: clock, force, chip, status (handbook 4.2, 5.1, 6.5).

Each clause is one short sentence with its own source, embedded on its own by the pinned Qwen3 encoder, so losing a source
removes its clause and nothing else. Wording of clock, force and chip comes from HMM-model's own generator; the status
clause states only what has been delivered. A second wording of every clause serves the paraphrase tests.

  python -B -m v21.data.clauses        embeds all distinct sentences once (needs about 3 GB of free memory)
"""
import re
import time
from functools import lru_cache

import data.source  # noqa: F401
import numpy as np

from data.features import encoder, folder, generator, load, rid, save
from data.provenance import EARLY, check_text, chips_only
from data.release import inputs

SLOTS = ("clock", "force", "chip", "status")
STATES = ("received", "missing", "none yet")
FORCE_STATES = ("complete", "incomplete", "missing")
IMPLAUSIBLE = "Measured trailing-window force RMS: Fx from 1000 to below 10000 N."  # a contradiction when nothing earlier can be quoted


def clock(n, seconds, other=False):
    return f"Log entry for pass {n}: the tool has been cutting for {seconds:.0f} seconds in total." if other else \
        f"Maintenance log: pass {n}, cumulative cutting time {seconds:.0f} s."


def force(absolute, other=False):
    """absolute [3, 8] descriptors of the recording as received, damaged or not. Empty if no axis could be measured."""
    from wp06.multimodal_features import report_text

    text = report_text(np.asarray(absolute)[:, 1])
    if other and text:
        text = text.replace("Measured trailing-window force RMS:", "Force check at the end of the pass, RMS per axis:")
        text = re.sub(r"from (\S+) to below (\S+) N", r"between \1 and \2 N", text)
    return text


def chip(now, early, other=False):
    """now [4] statistics of the previous pass's chip photo; early: those of the first four passes delivered so far."""
    wide = lambda v: chips_only(np.r_[v, np.zeros(3)])  # noqa: E731  the generator expects three workpiece values
    ref = np.nanmedian(np.stack([wide(v) for v in early]), 0) if len(early) else None
    text = generator().describe(wide(now), ref)
    if other:
        text = text.replace("Chips from the previous pass:", "Previous pass, look of the chips:")
        text = text.replace("dark discolouration", "dark area").replace("versus the first passes", "compared with the first passes")
    return text


def status(force_state, photo, chips, other=False):
    if force_state not in FORCE_STATES or photo not in STATES or chips not in STATES:
        raise ValueError(f"unknown delivery state {force_state, photo, chips}")
    return f"Deliveries so far: force signal {force_state}, last tool photo {photo}, last chip photo {chips}." if other else \
        f"Acquisition status: force recording {force_state}; tool photo of the previous pass {photo}; " \
        f"chip photo of the previous pass {chips}."


def force_banks():
    """Names of all force caches: undamaged, the earlier stress bank, and the V2.1 bank once extracted."""
    return sorted(p.stem for p in folder().glob("force-*.npz"))


def passes(events):
    """[(event id, run/block id, pass number, elapsed s, has force)] of one tool."""
    ends = [e for e in events if e["kind"] == "pass_end"]
    return [(e["event_id"], rid(e), i + 1, float(e["tau_s"]), bool(e["source_id"])) for i, e in enumerate(ends)]


def sentences():
    """Every sentence any view of any tool can need, in both wordings."""
    out = {status(f, p, c, o) for f in FORCE_STATES for p in STATES for c in STATES for o in (False, True)}
    chips = load("chips")
    for events in inputs("nonastreda", "wear110").values():
        rows = passes(events)
        ops = {e["event_id"]: e["operation"] for e in events}
        for i, (key, _, n, t, _) in enumerate(rows):
            out |= {clock(n, t), clock(n, t, True)}
            if i:
                early = [chips[r[1]]["values"] for r in rows[:i] if ops[r[0]] <= EARLY]
                out |= {chip(chips[rows[i - 1][1]]["values"], early, o) for o in (False, True)}
    for name in force_banks():
        out |= {force(r["absolute"], o) for r in load(name).values() for o in (False, True)}
    out = (out | {IMPLAUSIBLE}) - {""}
    for text in out:
        check_text(text)
    return sorted(out)


def extract(batch=16):
    from wp04.encoders import text_tokens

    have = store(missing_ok=True)
    todo = [s for s in sentences() if s not in have]
    if not todo:
        return print("all clauses embedded", len(have))
    model, tokenizer = encoder("text")
    start, new, length = time.monotonic(), [], []
    for i in range(0, len(todo), batch):
        x, n = text_tokens(model, tokenizer, todo[i: i + batch])
        new.append(x.numpy()[:, 0])
        length += n.tolist()
        if i % 160 == 0:
            print(f"clauses {i}/{len(todo)}, {time.monotonic() - start:.0f}s", flush=True)
            save("clauses-part", ids=[*have, *todo[: len(length)]], tokens=np.concatenate([*(v[None] for v in have.values()), *new]))
    if max(length) > 256:
        raise ValueError("a clause is longer than the encoder's 256 tokens")
    save("clauses", ids=[*have, *todo], tokens=np.concatenate([*(v[None] for v in have.values()), *new]))
    store.cache_clear()
    print("clauses", len(store()), f"{time.monotonic() - start:.0f}s", flush=True)


@lru_cache
def store(missing_ok=False):
    """{sentence: 1024-wide embedding}"""
    for name in ("clauses", "clauses-part"):
        path = folder() / f"{name}.npz"
        if path.exists():
            with np.load(path) as f:
                return dict(zip(map(str, f["ids"]), f["tokens"]))
    if missing_ok:
        return {}
    raise FileNotFoundError("run python -B -m v21.data.clauses first")


if __name__ == "__main__":
    import sys

    import torch

    from training.resources import low_priority, wait

    low_priority()
    torch.set_num_threads(2)
    if "--now" not in sys.argv:
        wait(3.2, 0.0, limit_s=6 * 3600)
    extract()
