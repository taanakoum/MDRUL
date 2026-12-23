"""Which sources each forecast can see, taken from WP09's own events. No outcome is read here."""
import hashlib

import numpy as np

KINDS = "FIT"


def check(events, released):
    """WP09 events of one tool against the verified release: same IDs, order, clock and source files."""
    if [e.key for e in events] != [r["event_id"] for r in released]:
        raise ValueError("event IDs or their order differ from the release")
    for e, r in zip(events, released):
        if (e.op, e.time, e.query) != (r["operation"], r["tau_s"], r["kind"] == "pass_end"):
            raise ValueError(f"clock, operation or query flag differs at {e.key}")
        if any(x.key != r["source_hash"] for x in e.raw):
            raise ValueError(f"source file differs at {e.key}")
        if any(x.capture > e.time for x in e.raw):
            raise ValueError(f"future source at {e.key}")


def table(packets):
    """One row per forecast: what arrived with it, and the age of the newest source of each kind."""
    rows, newest = [], {}
    for p in packets:
        for kind, r in p.readings.items():
            newest[kind] = (r.key, r.capture)
        if p.query:
            rows.append(dict(event=p.event, operation=p.op, elapsed_s=p.time, arrived="".join(p.readings),
                             independent_sources=len({k for v in p.ancestry.values() for k in v}),
                             interaction=bool(p.interaction),
                             **{f"{k}_source": newest[k][0] if k in newest else None for k in KINDS},
                             **{f"{k}_age_s": p.time - newest[k][1] if k in newest else None for k in KINDS}))
    return rows


def fingerprint(batch):
    """SHA-256 of a packed batch: values, masks, clocks, ages, quality and references together."""
    h = hashlib.sha256()

    def add(name, v):
        if isinstance(v, dict):
            for k in sorted(v):
                add(f"{name}/{k}", v[k])
        else:
            a = np.ascontiguousarray(v.numpy())
            h.update(f"{name}{a.dtype}{a.shape}".encode())
            h.update(a.tobytes())

    add("", batch)
    return h.hexdigest()
