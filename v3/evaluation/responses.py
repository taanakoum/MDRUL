"""What a forecast does with a delivery (V3 handbook 9, "Stability, uncertainty and falsification of smoothing").

Immediately before every release of a running tool the session is copied. One copy only sees time pass, one gets the release as it came, one
gets a damaged version of it, and one gets what it already has. The copies are read at the next forecast, which is the same moment for all of
them. `numbers` compares the four laws and needs no outcome; `judged` joins the outcomes afterwards.

A duplicate must equal the passage of time: `L_dup`, the mean difference of the two distributions, is zero by construction. A large answer to a
clean release is no fault and is never penalized; it is judged by the scores that follow it.

Definitions (V3-D42). Release: a packet with a raw capture, from the second one on, with a forecast at or after it. Shock: a release among the
tenth of its tool that surprised the model most, at least one. Sustained response: the median, over the three forecasts after the one that saw the
release first, of the shift of the predicted endpoint against the copy that only saw time pass; without three later forecasts, or under 10 s, a release
has none. Delay: time from that first forecast until half of the sustained response is reached.

    python -m v3.evaluation.responses full --folds 0 --only 0          (inside a cluster job; writes responses.npz and responses.json beside the run)"""
import json
import math
import os
from dataclasses import replace

import data.source  # noqa: F401
import numpy as np
import torch

from v3 import device
from v3.decisions import study
from v3.evaluation import deployment, limits, records
from v21.data.events import NATURAL, Spec
from v21.training.stages import resting

COPIES = ("clock", "clean", "corrupted", "duplicate")
AT = (100.0, 300.0, 600.0, 1200.0, 2400.0, 4800.0)
DAMAGE = dict(force="force-hbgap-severe", image="image-hbcover-severe")
LATER, SMALLEST_S, SHOCKS = 3, 10.0, 0.1
RISKS, SOON_S = (0.1, 0.3, 0.5), 300.0


def fork(session, item):
    """A copy of a session whose next packets come from another item with the same past. The original goes on undisturbed."""
    new = deployment.Online(session["course"], item)
    for k, v in session.items():
        if k != "course":
            setattr(new, k, dict(v) if isinstance(v, dict) else v)
    return new


def kept(session):
    """What `fork` needs of a session as it is now."""
    return dict(course=session.course, n=session.n, state=session.state, encoded=session.encoded, trust=session.trust, **({"who": session.who} if hasattr(session, "who") else {}))


def packets(events):
    """Positions of the events that reach the model as packets: a chip photo only registers a source, and later packets carry its numbers."""
    return [i for i, e in enumerate(events) if not e.key.endswith("/chip")]


def releases(events):
    """[(packet, forecast that sees it first)] of every release, positions in the event list."""
    out, before = [], False
    for i in packets(events):
        if events[i].raw and before:
            q = next((j for j in range(i, len(events)) if events[j].query), None)
            if q is not None:
                out.append((i, q))
        before |= bool(events[i].raw)
    return out


def variants(events, damaged, i):
    """{copy: packet i as this copy gets it}: nothing, a damaged capture, or the last capture once more."""
    old = next(events[j] for j in reversed(packets(events[:i])) if events[j].raw)
    return dict(clock=replace(events[i], raw=(), report=None), corrupted=damaged[i], duplicate=replace(events[i], raw=old.raw, report=old.report))


def row(course, r):
    """The record of the newest packet of a session, with the distribution at fixed times from now, before any table rounds it."""
    out = deployment.record(course, r)
    out["cdf"] = r["laws"]["mix"].cdf(torch.tensor([AT], dtype=torch.float64)).detach().double().numpy().reshape(1, -1)
    return out


def copies(course, u, most=None):
    """({copy: record}, record of the ordinary stream) of one tool: one row per release and copy, read at the first forecast after the release."""
    source = course.role.source
    events, damaged = source.events(u, Spec()), source.events(u, Spec(NATURAL, "degraded", -10**6, 2 * 10**6, **DAMAGE))
    if [e.key for e in events] != [e.key for e in damaged]:
        raise AssertionError(f"{u}: damage has changed the packets")
    todo = releases(events)[:most]
    end = max((q for _, q in todo), default=-1) + 1 if most else len(events)
    natural, states, seen, surprise = [], {}, {}, {}
    with torch.no_grad(), resting(course.net):
        session = deployment.Online(course, study.item_of(course, u, events[:end]))
        for k in packets(events[:end]):
            states[k] = kept(session)
            r = session.tell()
            surprise[k] = float(r["o"]["surprise"].reshape(-1)[-1])
            if events[k].query:
                seen[k] = row(course, r)
                natural.append(seen[k])
        out = {c: [] for c in COPIES}
        for i, q in todo:
            about = dict(packet=np.array([i]), force=np.array([any(x.kind == "F" for x in events[i].raw)]), photo=np.array([any(x.kind == "I" for x in events[i].raw)]),
                         shock_size=np.array([surprise[i]]), forecast=np.array([sum(e.query for e in events[:q])]))
            out["clean"].append(dict(seen[q], **about))
            for c, packet in variants(events, damaged, i).items():
                one = fork(states[i], study.item_of(course, u, [*events[:i], packet, *events[i + 1: q + 1]]))
                for _ in packets(events[i: q + 1]):
                    r = one.tell()
                out[c].append(dict(row(course, r), **about))
    join = lambda rows: {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}  # noqa: E731
    return {c: join(v) for c, v in out.items() if v}, join(natural)


# ---- without outcomes --------------------------------------------------------------------------------------------------------------------------------
def shocks(size):
    """[N] bool: the tenth of the releases that surprised the model most, at least one."""
    size = np.where(np.isfinite(size), size, -np.inf)
    return size >= np.sort(size)[-max(1, int(math.ceil(SHOCKS * len(size))))]


def delays(got, natural):
    """[(delay in seconds or None, sustained response in seconds or None)] of every release."""
    end, out = natural["tau_s"] + natural["mean_s"], []
    still = got["clock"]["tau_s"] + got["clock"]["mean_s"]
    for p, base in zip(got["clean"]["forecast"], still):
        after = end[p + 1: p + 1 + LATER] - base
        size = float(np.median(after)) if len(after) == LATER else None
        if size is None or abs(size) < SMALLEST_S:
            out.append((None, size))
            continue
        reached = np.flatnonzero((end[p:] - base) / size >= 0.5)            # never empty: the median of three later ones reaches the whole
        out.append((float(natural["tau_s"][p + reached[0]] - natural["tau_s"][p]), size))
    return out


def numbers(got, natural):
    """Sizes of the answers of one tool to its releases. Nothing here has seen an outcome."""
    f, news = {c: r["cdf"] for c, r in got.items()}, shocks(got["clean"]["shock_size"])
    past = lambda c: np.exp(got[c]["log_pi"]) if "log_pi" in got[c] else np.zeros(len(f[c]))  # noqa: E731
    out = dict(releases=len(f["clean"]), L_dup=float(abs(f["duplicate"] - f["clock"]).mean()), worst_dup=float(max(abs(f["duplicate"] - f["clock"]).max(), abs(past("duplicate") - past("clock")).max())))
    for name, on in dict(all=np.ones(len(news), bool), force=got["clean"]["force"], photo=got["clean"]["photo"], shock=news).items():
        if on.any():
            out[name] = dict(n=int(on.sum()), clean=float(abs(f["clean"] - f["clock"])[on].mean()), corrupted=float(abs(f["corrupted"] - f["clock"])[on].mean()),
                             moved_clean_s=float(np.median(abs(got["clean"]["mean_s"] - got["clock"]["mean_s"])[on])),
                             moved_corrupted_s=float(np.median(abs(got["corrupted"]["mean_s"] - got["clock"]["mean_s"])[on])),
                             gain_clean=np.median(got["clean"]["gain"][on], 0).tolist(), gain_corrupted=np.median(got["corrupted"]["gain"][on], 0).tolist())
    d = [v for v, on in zip(delays(got, natural), news) if on]
    known = [v for v, _ in d if v is not None]
    out.update(shocks=len(d), delays=len(known), delay_s=float(np.median(known)) if known else None)
    step = np.diff(natural["tau_s"] + natural["mean_s"])
    out["revision_p90_s"] = float(np.quantile(abs(step), 0.9)) if len(step) else None
    return out


# ---- with outcomes ------------------------------------------------------------------------------------------------------------------------------------
def scored(r, y, end=None):
    """[N] minus log likelihood of every row of a record, NaN where the endpoint says nothing about it."""
    from v21.evaluation import scores

    out = np.full(len(r["events"]), np.nan)
    for i in range(len(out)):
        one = {k: v[i: i + 1] for k, v in r.items()}
        s = limits.tool(one, end, y) if isinstance(y, limits.Limits) else scores.tool(one, y)
        if s:
            out[i] = s["nll"]
    return out


def judged(got, natural, y, end=None):
    """What the releases of one tool were worth in likelihood, what damaged ones cost, and how often a warning came too early."""
    from v21.evaluation import revisions

    s, news = {c: scored(r, y, end) for c, r in got.items()}, shocks(got["clean"]["shock_size"])
    mean = lambda v: float(np.mean(v[np.isfinite(v)])) if np.isfinite(v).any() else None  # noqa: E731
    out = {}
    for name, on in dict(all=np.ones(len(news), bool), force=got["clean"]["force"], photo=got["clean"]["photo"], shock=news).items():
        if on.any():
            out[name] = dict(worth=mean((s["clock"] - s["clean"])[on]), harm=mean((s["corrupted"] - s["clock"])[on]))
    if not isinstance(y, limits.Limits):
        for p in RISKS:
            w = revisions.warning(natural, y, p, SOON_S)
            if w:
                out[f"warning_{p:g}"] = dict(w, false_alarm_rate=w["false_alarms"] / w["early_queries"] if w["early_queries"] else None)
        far = [(m, y[e]) for m, e in zip(natural["mean_s"], natural["events"]) if y.get(e) is not None and 0 < y[e] <= 600]
        if far:
            over = np.array([m - t for m, t in far])
            out["near_end"] = dict(n=len(far), overpredicted=float((over > 0).mean()), size_s=float(np.maximum(over, 0).mean()))
    return out


# ---- a finished run -------------------------------------------------------------------------------------------------------------------------------------
def run(one, root=None, log=print):
    from v3.evaluation.compare import exposed
    from v3.training import cohorts, keys, tasks
    from v21.evaluation import records as files

    root = tasks.home() if root is None else root
    out = tasks.folder(one, root)
    if (out / "responses.json").exists():
        return out
    course, names, out = deployment.finished(one, root)
    got = {u: copies(course, u) for u in names}
    rows = {(u, c): r for u, (each, natural) in got.items() for c, r in dict(each, natural=natural).items()}
    path = out / "responses.npz"
    path.unlink(missing_ok=True)                                              # left by a job that ended between the two files
    sha = files.write(path, dict(one, code=keys.code(), what="four copies before every release", at_s=AT, damage=DAMAGE), rows)
    exposed(f"answers of {one['arm']} s{one['seed']} f{one['fold']} {one['role']} to single deliveries, scored on {len(names)} inner validation tools")
    labels = cohorts.outcomes(*cohorts.of(one["arm"]), names)
    known = all(v[0] == limits.EXACT for v in labels.tails.values())
    y = labels.eligible if known else limits.Limits(labels.eligible, labels.tails)
    text = dict(one, code=keys.code(), device=device.name(), sha256=sha, numbers={u: numbers(*g) for u, g in got.items() if g[0]},
                scores={u: judged(*g, y, labels.tails.get(u)) for u, g in got.items() if g[0]})
    side = out / "responses.tmp"
    side.write_text(json.dumps(text, default=float), encoding="utf8")
    os.replace(side, out / "responses.json")
    worst = max(v["worst_dup"] for v in text["numbers"].values())
    log(f"{one['arm']} s{one['seed']} f{one['fold']} {one['role']}: a duplicate moved a forecast by at most {worst:.1e}")
    return out


def main():
    from v3.training import tasks

    for one in tasks.asked(__doc__):
        print(run(one), flush=True)


if __name__ == "__main__":
    main()
