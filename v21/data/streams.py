"""One tool under one replay, as arrays the network reads (handbook 4.2). No label, tool number or final length is stored.

Families are force, photo, report (0, 1, 2). Pointers are event positions, -1 for nothing; all of them look backwards."""
import data.source  # noqa: F401
import numpy as np
import torch
from wp02.features import replay as physical_replay

from data.batch import joint_relative
from data.events import deliver
from data.provenance import EARLY
from v21.data import clauses
from v21.data.events import where
from v21.models.factors import FORCE_SLOT

LAG_CAPTURES = 2  # recent captures kept per family, besides the newest one of the same block
HEAVY = {"force_x": (3, 4, 256), "image_x": (9, 384), "slots": (4, 1024), "alt_status": (6, 1024)}
# which of force recording, photo and chip photo survive, for the other ways a report could have read; without force and
# chip there is no report. In the last one the recording was taken and written about, but its own delivery failed.
VERSIONS = ((0, 1, 1), (1, 1, 0), (1, 0, 1), (1, 0, 0), (0, 0, 1), "feed")
UNIT = 100.0
POINTERS = ("latest", "before", "memory", "memory_before", "same_pattern", "last_query", "clause_latest", "segment")
UNKNOWN = ("quality", "physical", "joint_relative", "absolute", "joint", "regime", "alt_quality", "chips")  # padded with NaN, like any missing number


def newest(fresh):
    """Position of the latest True at or before each row, per column; -1 before the first."""
    at = np.where(fresh, np.arange(len(fresh))[:, None], -1)
    return np.maximum.accumulate(at, 0)


def memory(fresh, block_of, block, upto=None):
    """[L, families, 3]: the two captures before the latest one, then the newest earlier capture of this event's block,
    without repeats. upto [L]: ignore captures delivered after that event (for forecasts that withhold what just came)."""
    n, m = fresh.shape
    out = np.full((n, m, LAG_CAPTURES + 1), -1)
    for f in range(m):
        times = np.flatnonzero(fresh[:, f])
        for i in range(n):
            old = times[times <= (i if upto is None else upto[i])][:-1]
            recent = old[-LAG_CAPTURES:][::-1]
            out[i, f, : len(recent)] = recent
            same = old[block_of[old, f] == block[i]] if block[i] else old[:0]
            if len(same) and same[-1] not in recent:
                out[i, f, LAG_CAPTURES] = same[-1]
    return out


def report_quality(on, unconsumed):
    """Missing, unverified and invalid clauses, share of its sources already used, available clauses."""
    return 1 - on.mean(), 0.0, 0.0, 1 - unconsumed, on.mean()


def descriptors(op, absolute, joint, fallback):
    """WP02's force descriptors [N, 60] and reference modes [N, 3, 3]. That replay knows one recording per pass. A second,
    independent recording of a pass is compared with the same references as the first one, and never becomes a reference."""
    first = np.r_[True, np.diff(op) > 0]
    v, modes = physical_replay(op[first], absolute[first], joint[first], fallback)
    if first.all():
        return v, modes.reshape(-1, 3, 3)
    out = np.empty((len(op), 60)), np.empty((len(op), 9))
    out[0][first], out[1][first] = v, modes
    for i in np.flatnonzero(~first):
        rows = np.r_[np.flatnonzero(first & (op < op[i])), i]
        v, modes = physical_replay(op[rows], absolute[rows], joint[rows], fallback)
        out[0][i], out[1][i] = v[-1], modes[-1]
    return out[0], out[1].reshape(-1, 3, 3)


def regime(a):
    """[L, 3] settings that governed the time before each event, as far as they were known when that time began (V21-D3):
    turning speed (never measured on line here), log duration of the previous pass, mean log force RMS of the first four passes."""
    n, out = len(a["time"]), np.full((len(a["time"]), 3), np.nan)
    last, duration, early = 0.0, np.nan, []
    for i in range(n):
        out[i, 1] = duration
        if i and a["operation"][i - 1] >= EARLY and early:
            out[i, 2] = np.nanmean(early)
        if a["query"][i]:
            if a["time"][i] > last:
                duration = np.log((a["time"][i] - last) / UNIT)
            last = a["time"][i]
        rms = a["absolute"][i, :, 1]
        if a["fresh"][i, 0] and a["operation"][i] <= EARLY and np.isfinite(rms).any():
            early.append(np.nanmean(rms))
    return out


def build(trace, assets, texts=None):
    """trace: packets of one tool from data.events.deliver; assets: early-reference fallbacks of the fit tools; texts:
    {sentence: embedding} for the status clause (default: the extracted store)."""
    n = len(trace)
    a = dict(valid=np.ones(n, bool), query=np.array([p.query for p in trace]), time=np.array([p.time for p in trace], float),
             operation=np.array([p.op for p in trace]), fresh=np.zeros((n, 3), bool), capture=np.zeros((n, 3)),
             quality=np.full((n, 3, 5), np.nan, np.float32), force_mask=np.zeros((n, 3, 4), bool), image_mask=np.zeros((n, 9), bool),
             slot_mask=np.zeros((n, 4), bool), axes=np.zeros((n, 3), bool), physical=np.full((n, 60), np.nan, np.float32),
             reference=np.zeros((n, 3, 3), np.float32), absolute=np.full((n, 3, 8), np.nan), joint=np.full((n, 12), np.nan),
             alt_mask=np.zeros((n, 6, 4), bool), alt_quality=np.full((n, 6, 5), np.nan, np.float32), alt_unconsumed=np.zeros((n, 6), np.float32),
             chips=np.full((n, 8), np.nan, np.float32), chip_age=np.zeros(n, np.float32),
             unconsumed=np.zeros((n, 3), np.float32), block=np.zeros(n, int), block_of=np.zeros((n, 3), int))
    heavy = {k: [None] * n for k in HEAVY}
    events, forces, used = [], [], set()
    last_end, photo_time = None, -1.0  # when the previous pass ended; capture time of the newest delivered photo
    for i, p in enumerate(trace):
        name = p.event.removesuffix("/delayed")
        events.append(p.event)
        a["block"][i] = where(name)[1] if "/" in name and name[0] == "T" and "B" in name.split("/")[0] else 0
        came = lambda t: "none yet" if last_end is None else "received" if t >= last_end else "missing"  # noqa: E731,B023
        photo_state, chip_state = came(photo_time), came(getattr(p, "chip_time", -1.0))
        for kind, r in p.readings.items():
            f = "FIT".index(kind)
            a["fresh"][i, f], a["capture"][i, f], a["block_of"][i, f] = True, r.capture, a["block"][i]
            roots = p.ancestry[kind]
            new = {k: k not in used for k in roots}
            a["unconsumed"][i, f] = np.mean(list(new.values()))
            used.update(roots)
            d = r.payload
            if kind == "F":
                heavy["force_x"][i], a["axes"][i] = d["x"], d["axes"]
                a["force_mask"][i] = d["mask"] & d["axes"][:, None]
                a["absolute"][i] = np.where(d["axes"][:, None], d["absolute"], np.nan)
                a["joint"][i], a["quality"][i, 0] = d["joint"], d["quality"]
                forces.append(i)
            elif kind == "I":
                heavy["image_x"][i], a["image_mask"][i], a["quality"][i, 1] = d["x"], d["mask"], d["quality"]
                photo_time = max(photo_time, r.capture)
            else:
                x, on = list(d["slots"]), d["slot_on"].copy()  # references, not copies
                if "chips" in d:
                    a["chips"][i], a["chip_age"][i] = d["chips"], d["chip_age"]
                if not d.get("whole"):
                    texts = clauses.store() if texts is None else texts
                    force = p.readings.get("F")
                    state = "missing" if force is None else "complete" if a["axes"][i].all() and a["quality"][i, 0, 0] == 0 else "incomplete"
                    x[3], on[3] = texts[clauses.status(state, photo_state, chip_state)], True
                    lost = lambda v: "missing" if v == "received" else v  # noqa: E731
                    chips, other = [k for k in roots if k.startswith("chip:")], [k for k in roots if not k.startswith("chip:")]
                    heavy["alt_status"][i] = [None] * len(VERSIONS)
                    for v, version in enumerate(VERSIONS):
                        f_on, i_on, c_on = (1, 1, 1) if version == "feed" else version
                        left = other * f_on + chips * c_on
                        if not left:  # nothing is left to write a report about
                            continue
                        m = on & np.array([True, f_on, c_on, True], bool)
                        words = (state if f_on and version != "feed" else "missing", photo_state if i_on else lost(photo_state), chip_state if c_on else lost(chip_state))
                        heavy["alt_status"][i][v], a["alt_mask"][i, v] = texts[clauses.status(*words)], m
                        a["alt_unconsumed"][i, v] = np.mean([new[k] or (version == "feed" and force is not None and k == force.key) for k in left])
                        a["alt_quality"][i, v] = report_quality(m, a["alt_unconsumed"][i, v])
                heavy["slots"][i], a["slot_mask"][i] = x, on
                a["quality"][i, 2] = report_quality(on, a["unconsumed"][i, f])
        if p.query:
            last_end = p.time
    if forces:
        a["physical"][forces], a["reference"][forces] = descriptors(a["operation"][forces], a["absolute"][forces], a["joint"][forces], assets.force)
    a["joint_relative"] = joint_relative(trace, assets.joint)
    # ---- pointers
    f, at = a["fresh"], np.arange(n)
    a["gap"] = np.diff(a["time"], prepend=0.0)
    a["latest"] = newest(f)
    ends = newest(a["query"][:, None])[:, 0]
    a["last_query"] = np.r_[-1, ends[:-1]]  # the forecast before this event
    a["before"] = np.where(a["last_query"][:, None] >= 0, a["latest"][a["last_query"].clip(0)], -1)
    a["clause_latest"] = newest(a["slot_mask"][:, [FORCE_SLOT]])[:, 0]  # stands in for a force recording lost by its own feed
    width = int((at - a["last_query"]).max()) if n else 0
    a["segment"] = np.full((n, width), -1)  # events after the previous forecast, up to and including this one
    for i in at:
        new = np.arange(a["last_query"][i] + 1, i + 1)
        a["segment"][i, : len(new)] = new
    a["regime"] = regime(a)
    a["memory"] = memory(f, a["block_of"], a["block"])
    a["memory_before"] = memory(f, a["block_of"], a["block"], a["last_query"])
    a["pattern"] = f[:, 0] * 1 + f[:, 1] * 2  # which direct measurements arrive together; reports never count
    a["same_pattern"] = np.array([next((j for j in range(i - 1, -1, -1) if a["pattern"][j] == a["pattern"][i]), -1)
                                  if a["pattern"][i] else -1 for i in at])
    # one earlier pair of photos of the same block makes a wear rate observable
    seen, twice, pair = {}, False, np.zeros(n, bool)
    for i in at:
        if f[i, 1]:
            b = a["block_of"][i, 1]
            twice |= bool(b) and b in seen
            seen[b] = i
        pair[i] = twice
    a["pair_seen"] = pair
    a["direct_quality"] = np.where(f[:, :2].any(1), (np.where(f[:, 0], a["axes"].mean(1), 0.0) + f[:, 1]) / f[:, :2].sum(1).clip(1), 0.0)
    a["events"] = events
    return {**a, **heavy}


def cut(s, n):
    """The first n events. Everything stored looks backwards, so this equals building the shorter stream."""
    return {k: v[:n] for k, v in s.items()}  # "segment" may keep an unused last column


def stream(events, view, assets, texts=None):
    return build(deliver(events, view), assets, texts)


def collate(streams):
    """Pads streams to one batch of tensors [B, L, ...]."""
    n, out = max(len(s["valid"]) for s in streams), {}
    for k in streams[0]:
        if k == "events":
            continue
        if k in HEAVY:
            x = torch.zeros((len(streams), n, *HEAVY[k]))
            for b, s in enumerate(streams):
                for i, v in enumerate(s[k]):
                    if isinstance(v, list):
                        for j, w in enumerate(v):
                            if w is not None:
                                x[b, i, j] = torch.from_numpy(w)
                    elif v is not None:
                        x[b, i] = torch.from_numpy(np.asarray(v, np.float32))
            out[k] = x
            continue
        first = streams[0][k]
        shape = np.max([s[k].shape[1:] for s in streams], 0).astype(int) if first.ndim > 1 else ()  # only "segment" differs
        x = np.full((len(streams), n, *shape), -1 if k in POINTERS else np.nan if k in UNKNOWN else 0, first.dtype)
        for b, s in enumerate(streams):
            v = s[k]
            x[(b, *map(slice, v.shape))] = v
        x = torch.from_numpy(x)
        out[k] = x.long() if x.dtype in (torch.int32, torch.int64) else x
    return out


def take(x, index):
    """x [B, L, ...] at event positions index [B, L, *K]; zero where the index is -1."""
    b = torch.arange(len(x)).view(-1, *[1] * (index.ndim - 1))
    v = x[b, index.clamp_min(0)]
    return v.masked_fill((index < 0).view(*index.shape, *[1] * (v.ndim - index.ndim)), 0)
