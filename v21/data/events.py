"""Replay events of a Nonastreda tool for V2.1, and the six ways a training replay can be altered (handbook 3, 6.8, 6.10).

An alteration (Spec) hides, delays, damages or contradicts sources over a run of passes. Physical damage changes the raw
recording first, so descriptors, embeddings, clauses and the ridge anchor all follow from the damaged version."""
from dataclasses import dataclass, replace
from functools import lru_cache

import data.source  # noqa: F401
import numpy as np
from wp05.pilot import payload
from wp05.replay import Event, Reading, Report, View

from data.features import folder, load, logs, rid
from data.provenance import EARLY
from data.release import inputs
from v21.data import clauses

NATURAL = View("physical")
BURSTS = (1, 3, 5)
FAMILIES = ("source_outage", "feed_outage", "degraded", "delayed", "contradiction", "coupled")
REPORTS = ("clauses", "none", "status", "paraphrase", "shuffled", "pooled")


@dataclass(frozen=True)
class Spec:
    """view: WP05 outage and delay. The other fields damage passes onset .. onset + length - 1."""
    view: View = NATURAL
    family: str = "natural"
    onset: int = 0
    length: int = 0
    force: str = "force-clean"
    image: str = "image-clean"
    contradict: bool = False
    report: str = "clauses"

    def hit(self, op):
        return self.onset <= op < self.onset + self.length


def draw(rng, passes, report="clauses", families=FAMILIES):
    """One altered replay: family, severity and burst drawn as registered (V21-D4)."""
    family, severe = str(rng.choice(families)), bool(rng.random() < 0.5)
    length = int(rng.choice(BURSTS))
    onset = int(rng.integers(1, max(2, passes - length + 1)))
    level = "severe" if severe else "moderate"
    k = dict(family=family, onset=onset, length=length, report=report)
    if family in ("source_outage", "feed_outage"):
        policy, hidden = ("physical" if family == "source_outage" else "feed"), str(rng.choice(["F", "I"]))
        return Spec(View(policy, "fixed_block", onset=onset, length=length, hidden=hidden), **k)
    if family == "coupled":
        return Spec(View("physical", "fixed_block", onset=onset, length=length, hidden="FI"), **k)
    if family == "delayed":
        return Spec(View("physical", delay=3 if severe else 1), **{**k, "onset": 0, "length": 0})
    if family == "contradiction":
        return Spec(**k, contradict=True)
    if rng.random() < 0.5:
        return Spec(**k, force=f"force-{rng.choice(['hbnoise', 'hbgap', 'hbflat'])}-{level}")
    return Spec(**k, image=f"image-{rng.choice(['hbblur', 'hbcover'])}-{level}")


@lru_cache
def released():
    return inputs("nonastreda", "wear110")


def where(event_id):
    """(run, block) of an event: T6R7B4/image -> (7, 4)."""
    run, block = event_id.split("/")[0].split("R")[1].split("B")
    return int(run), int(block)


def force_quality(row):
    """Missing samples, missing axes, clipped (unknown: no rails recorded), flat, share of usable windows."""
    q = row["quality"]
    return np.array([q[0], q[3], q[1], q[2], row["mask"].mean()])


@lru_cache(maxsize=None)
def focus(name):
    path = folder() / f"focus-{name}.npz"
    if not path.exists():
        return {}
    with np.load(path) as f:
        return dict(zip(map(str, f["ids"]), f["focus"]))


def image_quality(name, i, q):
    """Missing pixels, too dark, too bright, focus score, usable share of the crop."""
    return np.array([q[3], q[1], q[2], focus(name).get(i, np.nan), 1 - q[3]])


@lru_cache(maxsize=None)
def _passes(tool):
    return clauses.passes(released()[tool])


@lru_cache(maxsize=None)
def _chip_sentence(tool, k, other):
    """What the report at pass index k says about the chips of pass k - 1, with the reference known by then."""
    rows, chips = _passes(tool), load("chips")
    op = {e["event_id"]: e["operation"] for e in released()[tool]}
    early = [chips[r[1]]["values"] for r in rows[:k] if op[r[0]] <= EARLY]
    return clauses.chip(chips[rows[k - 1][1]]["values"], early, other)


def quoted(tool, k, spec):
    """Whose chips the report at pass index k describes, as an index like k: its own, or with a contradiction the first pass."""
    return 1 if k > 2 and spec.contradict and spec.hit(_passes(tool)[k][2]) else k


@lru_cache(maxsize=None)
def _chip_numbers(tool, k):
    """The numbers behind that sentence: four statistics and their change from the first four passes (control of handbook 4.4)."""
    rows, chips = _passes(tool), load("chips")
    op = {e["event_id"]: e["operation"] for e in released()[tool]}
    now = np.asarray(chips[rows[k - 1][1]]["values"], float)
    return np.r_[now, now - np.nanmedian([chips[r[1]]["values"] for r in rows[:k] if op[r[0]] <= EARLY], 0)]


def _text(tool, k, force_name, spec):
    """{slot: sentence} for a report with every source alive. Contradictions quote the opposite end of the life seen so far."""
    rows, other = _passes(tool), spec.report == "paraphrase"
    n, t = rows[k][2], rows[k][3]
    said = {"clock": clauses.clock(n, t, other), "force": clauses.force(load(force_name)[rows[k][1]]["absolute"], other)}
    if k:
        said["chip"] = _chip_sentence(tool, quoted(tool, k, spec), other)
    if spec.contradict and spec.hit(n):
        past = [r for r in rows[:k] if r[4]]
        texts = {clauses.force(load("force-clean")[r[1]]["absolute"]) for r in past} - {said["force"], ""}
        said["force"] = sorted(texts)[0] if texts else clauses.IMPLAUSIBLE
    return said


@lru_cache(maxsize=None)
def _whole(tool, force_name):
    """The earlier single report of a pass, one text for everything (control: one slot instead of four)."""
    return logs(released()[tool], force_name)


def _report(tool, k, key, t, h, chip, force_name, spec):
    if spec.report == "none":
        return None
    if spec.report == "pooled":
        texts = _whole(tool, force_name)[key]

        def whole(force, chips):
            x, on = np.zeros((4, 1024), np.float32), np.zeros(4, bool)
            x[0], on[0] = load("text")[texts[force, chips]]["tokens"][0], True
            return Reading("T", key + "/report", t, payload("T", x[:1], np.ones(1, bool), slots=x, slot_on=on, whole=True))
        if chip is None:
            return Report(key + "/report", (h,), {(h,): whole(True, True)})
        return Report(key + "/report", (h, chip), {(h, chip): whole(True, True), (h,): whole(True, False), (chip,): whole(False, True)})
    store, said = clauses.store(), _text(tool, k, force_name, spec)

    def told(force, chips):
        x, on = np.zeros((4, 1024), np.float32), np.zeros(4, bool)
        for j, slot in enumerate(clauses.SLOTS[:3]):
            if spec.report == "status" or not said.get(slot) or (slot == "force" and not force) or (slot == "chip" and not chips):
                continue
            x[j], on[j] = store[said[slot]], True
        numbers = dict(chips=_chip_numbers(tool, quoted(tool, k, spec)), chip_age=t - _passes(tool)[k - 1][3]) if on[2] else {}
        return Reading("T", key + "/report", t, payload("T", x[:1], np.ones(1, bool), slots=x, slot_on=on, **numbers))
    if chip is None:
        return Report(key + "/report", (h,), {(h,): told(True, False)})
    return Report(key + "/report", (h, chip), {(h, chip): told(True, True), (h,): told(True, False), (chip,): told(False, True)})


@lru_cache(maxsize=20000)
def _pass_event(tool, k, force_name, report, contradict):
    e = [x for x in released()[tool] if x["kind"] == "pass_end"][k]
    key, t, op, i = e["event_id"], float(e["tau_s"]), e["operation"], rid(e)
    if not e["source_id"]:
        return Event(key, op, t)
    row, h = load(force_name)[i], str(e["source_hash"])
    raw = Reading("F", h, t, payload("F", row["tokens"], row["mask"], quality=force_quality(row), absolute=row["absolute"],
                                     joint=row["joint"], axes=row["axes"]))
    chip = f"chip:{_passes(tool)[k - 1][1]}" if k else None
    spec = Spec(report=report, contradict=contradict, onset=1, length=10**6)
    return Event(key, op, t, (raw,), _report(tool, k, key, t, h, chip, force_name, spec))


@lru_cache(maxsize=20000)
def _photo_events(tool, k, image_name):
    e = [x for x in released()[tool] if x["kind"] == "inspection"][k]
    key, t, op, i = e["event_id"], float(e["tau_s"]), e["operation"], rid(e)
    row = load(image_name)[i]
    photo = Reading("I", str(e["source_hash"]), t, payload("I", row["tokens"], np.ones(9, bool),
                                                           quality=image_quality(image_name, i, row["quality"])))
    hidden = payload("I", np.zeros((9, 384), np.float32), np.zeros(9, bool), chips=load("chips")[i]["values"])
    return (Event(key, op, t, (photo,), query=False),
            Event(key.rsplit("/", 1)[0] + "/chip", op, t, (Reading("I", f"chip:{i}", t, hidden),), query=False))


def events(tool, spec=Spec(), donor=None):
    """WP05 events of one tool under the damage of `spec`; its view is applied afterwards by the replay."""
    out, p, q = [], 0, 0
    for e in released()[tool]:
        hit = spec.hit(e["operation"])
        if e["kind"] == "pass_end":
            report = "clauses" if spec.report == "shuffled" else spec.report
            ev = _pass_event(tool, p, spec.force if hit else "force-clean", report, spec.contradict and hit)
            if spec.report == "shuffled" and ev.report and donor:
                n = min(p, len(_passes(donor)) - 1)
                other = next((_pass_event(donor, j, "force-clean", "clauses", False).report for j in (*range(n, -1, -1), *range(n, len(_passes(donor))))
                              if _passes(donor)[j][4]), None)
                full = max(other.variants.values(), key=lambda r: r.payload["slot_on"].sum())
                swap = {ids: replace(r, payload={**r.payload, "slots": full.payload["slots"], "slot_on": r.payload["slot_on"] & full.payload["slot_on"]})
                        for ids, r in ev.report.variants.items()}
                ev = replace(ev, report=replace(ev.report, variants=swap))
            out.append(ev)
            p += 1
        else:
            out.extend(_photo_events(tool, q, spec.image if hit else "image-clean"))
            q += 1
    return out
