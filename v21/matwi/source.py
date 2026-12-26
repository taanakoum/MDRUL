"""MATWI tools as replays for the V2.1 network: the same events, alterations and reports as the main dataset.

What differs, and why:
  * one insert, so position 1 throughout; Set17 carries two, positions 1 and 2 (features.names);
  * no chip photo, so the report has a clock, a force and a status clause;
  * exposure is recorded time, about two thirds of it cutting, and the clock clause says "recording";
  * a recording without one working force axis (all of Set03) counts as missing;
  * cutting speed, feed and depth are known for 16 of 17 tools (`settings_of`)."""
import csv
from functools import lru_cache

import data.source  # noqa: F401
import numpy as np
from wp02.data import Series
from wp05.pilot import payload
from wp05.replay import Event, Reading, Report

from v21.data import clauses
from v21.data.events import Spec
from v21.matwi import features


def clock(n, seconds, other=False):
    return f"Log entry for pass {n}: the machine has been recording for {seconds:.0f} seconds in total." if other else \
        f"Maintenance log: pass {n}, cumulative recording time {seconds:.0f} s."


@lru_cache(maxsize=1)
def settings_of():
    """{tool: [log cutting speed, log feed per tooth, log depth of cut]}, NaN where the publishers give none or contradict themselves.
    Feed must agree with table feed / (turns x edges) within 3%, the rounding of the table; Set06 lists two table feeds."""
    out = {}
    for r in csv.DictReader((features.folder() / "sets.csv").read_text(encoding="utf-8-sig").splitlines()):
        number = lambda k, r=r: float(r[k]) if r[k].replace(".", "", 1).isdigit() else np.nan  # noqa: E731
        speed, turns, feed, table, depth, edges = (number(k) for k in ("Vc", "n", "fz", "Vf", "Ap", "z"))
        if not abs(table / (turns * edges) / feed - 1) <= 0.03:
            feed = np.nan
        out[f"Set{int(r[''].split()[-1]):02d}"] = np.log([speed, feed, depth])
    return out


@lru_cache(maxsize=1)
def store():
    """{sentence: embedding}: this dataset's sentences beside those both datasets share."""
    with np.load(features.folder() / "text.npz") as f:
        return {**clauses.store(), **dict(zip(map(str, f["ids"]), f["tokens"]))}


@lru_cache(maxsize=None)
def rows(tool):
    """[(name, kind, pass, recorded seconds, source hash or "")] in the released order."""
    called = features.names(tool)
    return [(called[e["event_id"]], e["kind"], e["operation"], float(e["tau_s"]), str(e["source_hash"] or "")) for e in features.released()[tool]]


@lru_cache(maxsize=None)
def force(tool, window, variant):
    part = "force" if variant == "force-clean" else "damage"
    return {i: v[f"{window}|{variant}"] for i, v in features.load(part, tool).items()}


class Recorded:
    """window: which 8.192 s of a recording the force features describe, "last" (published) or "cut"."""

    def __init__(self, train, report="clauses", window="last"):
        if report not in ("clauses", "none", "status"):
            raise ValueError(report)
        self.report, self.train, self.window, self.texts = report, sorted(train), window, store()
        self.name, self.tools = f"{features.VERSION}/{window}/{report}", sorted(features.released())
        self.series = {u: self._series(u) for u in self.tools}

    def _series(self, u):
        f, ends = force(u, self.window, "force-clean"), [r for r in rows(u) if r[1] == "pass_end"]
        alive = lambda i: i in f and f[i]["axes"].any()  # noqa: E731
        get = lambda k, shape: np.array([f[i][k] if alive(i) else np.full(shape, np.nan) for i, *_ in ends])  # noqa: E731
        n = len(ends)
        return Series(ids=np.array([r[0] for r in ends]), operation=np.array([r[2] for r in ends]), tau=np.array([r[3] for r in ends]), absolute=get("absolute", (3, 8)),
                      joint=get("joint", 12), image=np.full((n, 19), np.nan), force_hash=np.array([r[4] if alive(r[0]) else "" for r in ends]),
                      image_hash=np.array([""] * n), image_new_operation=np.full(n, -1), context=np.zeros(6))

    def passes(self, u):
        return len(self.series[u].ids)

    def said(self, u, k, name, row, contradict=False, other=False):
        """The clock and force clauses at pass index k. A contradiction quotes a different force level this tool has already had."""
        s = self.series[u]
        out = {"clock": clock(int(s.operation[k]), float(s.tau[k]), other), "force": clauses.force(row["absolute"], other)}
        if contradict:
            past = {clauses.force(a) for a in s.absolute[:k] if np.isfinite(a).any()} - {out["force"], ""}
            out["force"] = sorted(past)[0] if past else clauses.IMPLAUSIBLE
        return {} if self.report == "status" else out

    def events(self, u, spec=Spec(), other=False):
        out, k, clean = [], -1, force(u, self.window, "force-clean")
        photos = features.load("image", u)
        for name, kind, op, t, h in rows(u):
            hit = spec.hit(op)
            if kind != "pass_end":
                v = photos[name][spec.image if hit else "image-clean"]
                out.append(Event(name, op, t, (Reading("I", h, t, payload("I", v["tokens"], np.ones(9, bool), quality=v["quality"])),), query=False))
                continue
            k += 1
            if name not in clean or not clean[name]["axes"].any():
                out.append(Event(name, op, t))
                continue
            f = force(u, self.window, spec.force if hit else "force-clean")[name]
            q = f["quality"]
            taken = Reading("F", h, t, payload("F", f["tokens"], f["mask"], quality=np.array([q[0], q[3], q[1], q[2], f["mask"].mean()]), absolute=f["absolute"], joint=f["joint"], axes=f["axes"]))
            report = None
            if self.report != "none":
                x, on, said = np.zeros((4, 1024), np.float32), np.zeros(4, bool), self.said(u, k, name, f, spec.contradict and hit, other)
                for j, slot in enumerate(clauses.SLOTS[:3]):
                    if said.get(slot):
                        x[j], on[j] = self.texts[said[slot]], True
                report = Report(name + "/report", (h,), {(h,): Reading("T", name + "/report", t, payload("T", x[:1], np.ones(1, bool), slots=x, slot_on=on))})
            out.append(Event(name, op, t, (taken,), report))
        return out

    def other_words(self, u):
        """{pass event: the clauses in their second wording}, for the paraphrase term."""
        return {e.key: (r.payload["slots"], r.payload["slot_on"]) for e in self.events(u, other=True) if e.report for r in e.report.variants.values()}

    def mild(self, u):
        """{photo event: four lightly relit versions}"""
        return {i: [v[f"image-mild-{k}"]["tokens"] for k in range(features.MILD)] for i, v in features.load("image", u).items()}
