"""Made-up tools with a known truth, in exactly the event format of the real ones.

Two uses: fixtures that hold every awkward delivery case, and the identifiability study (handbook 7.7), where the hidden
speed, phases and emissions are known. Nothing here resembles or replaces a measurement."""
import hashlib
from dataclasses import dataclass, field

import data.source  # noqa: F401
import numpy as np
from wp02.data import Series
from wp05.pilot import payload
from wp05.replay import Event, Reading, Report

from data.batch import fit_assets
from v21.data import clauses

LIMIT = 110.0


class Texts(dict):
    """{sentence: 1024 numbers} made up from the sentence itself, so equal sentences have equal vectors."""

    def __missing__(self, sentence):
        seed = int.from_bytes(hashlib.sha256(sentence.encode()).digest()[:8], "big")
        x = np.random.default_rng(seed).normal(0, 1, 1024).astype(np.float32)
        self[sentence] = x / np.linalg.norm(x) * 8
        return self[sentence]


@dataclass
class Workshop:
    events: dict = field(default_factory=dict)   # {tool: [Event]}
    series: dict = field(default_factory=dict)
    life: dict = field(default_factory=dict)     # {tool: true crossing time in seconds}
    wear: dict = field(default_factory=dict)     # {tool: {pass event: um}} measured after the pass
    speed: dict = field(default_factory=dict)    # {tool: b}
    phase: dict = field(default_factory=dict)    # {tool: [phase at each pass end]}, only for the phase process
    texts: Texts = field(default_factory=Texts)

    def assets(self, fit=None):
        fit = sorted(fit or self.events)
        return fit_assets(self.series, fit, float(np.mean([self.life[u] for u in fit])))


def _directions(rng):
    unit = lambda *s: (lambda v: (v / np.linalg.norm(v)).astype(np.float32))(rng.normal(size=s))  # noqa: E731
    return dict(force=unit(3, 4, 256) * 40, image=unit(9, 384) * 40, absolute=rng.normal(0, 1, (3, 8)), joint=rng.normal(0, 0.5, 12),
                chip=rng.normal(0, 0.1, 4))


def path(rng, speed, rate, step_s):
    """Wear at pass ends up to the limit: fast at first, slow, then accelerating, times exp(speed)."""
    t, w, out = 0.0, 30.0 + rng.normal(0, 3), []
    while True:
        dt = step_s * rng.uniform(0.9, 1.1)
        v = rate * np.exp(speed) * (1 + 1.5 * np.exp(-t / 150) + 2 * max(0.0, (w - 80) / 30))
        if w + v * dt / 100 >= LIMIT:
            return np.array(out), t + (LIMIT - w) / v * 100
        t, w = t + dt, w + v * dt / 100
        out.append((t, w))


def workshop(tools=4, seed=0, spread=0.3, rate=2.0, step_s=97.0, missing=0.25, noise=0.3, offsets=(-4.0, 1.0, 3.0, 0.0), extra=0):
    """extra: passes recorded after the crossing, as in the real release."""
    shared, w = np.random.default_rng([seed, 99]), Workshop()
    d = _directions(shared)
    offsets = np.array(offsets) - np.mean(offsets)
    for k in range(tools):
        u, rng = f"T{101 + k}", np.random.default_rng([seed, k])
        b = spread * rng.normal()
        rows, end = path(rng, b, rate, step_s)
        rows = list(rows)
        for _ in range(extra):
            rows.append((rows[-1][0] + step_s if rows[-1][0] > end else end + 0.3 * step_s, LIMIT + 5))
        level = lambda v: (v - 60) / 30  # noqa: E731
        events, ids, tau, absolute, joint, hashes = [], [], [], [], [], []
        early, chips = [], []
        for i, (t, wear) in enumerate(rows):
            block, name = i % 4, f"{u}R{i // 4 + 1}B{i % 4 + 1}"
            key, x = f"{name}/end", level(wear + offsets[block])
            there = i < 2 or rng.random() >= missing
            a = np.round(d["absolute"] * x + rng.normal(0, noise, (3, 8)), 6)
            j = np.round(d["joint"] * x + rng.normal(0, noise, 12), 6)
            raw, report, h = (), None, f"{u}-f{i}"
            if there:
                f = Reading("F", h, t, payload("F", d["force"] * np.float32(x) + rng.normal(0, 1, (3, 4, 256)).astype(np.float32), np.ones((3, 4), bool),
                                               quality=np.array([0, 0, np.nan, 0, 1.0]), absolute=a, joint=j, axes=np.ones(3, bool)))
                raw, chip = (f,), f"chip:{u}-{i - 1}" if i else None

                def told(force, chip_, t=t, i=i, a=a, key=key):
                    v, on = np.zeros((4, 1024), np.float32), np.zeros(4, bool)
                    v[0], on[0] = w.texts[clauses.clock(i + 1, t)], True
                    if force:
                        v[1], on[1] = w.texts[f"force level {np.round(a[:, 1].mean(), 1)}"], True
                    if chip_:
                        v[2], on[2] = w.texts[f"chips look {np.round(chips[i - 1].mean(), 1)}"], True
                    numbers = dict(chips=np.r_[chips[i - 1], chips[i - 1] - np.median(chips[:min(i, 4)], 0)], chip_age=t - rows[i - 1][0]) if chip_ else {}
                    return Reading("T", key + "/report", t, payload("T", v[:1], np.ones(1, bool), slots=v, slot_on=on, **numbers))
                report = Report(key + "/report", (h,), {(h,): told(True, False)}) if chip is None else \
                    Report(key + "/report", (h, chip), {(h, chip): told(True, True), (h,): told(True, False), (chip,): told(False, True)})
            events.append(Event(key, i + 1, t, raw, report))
            photo = Reading("I", f"{u}-i{i}", t, payload("I", d["image"] * np.float32(x) + rng.normal(0, 1, (9, 384)).astype(np.float32), np.ones(9, bool),
                                                         quality=np.array([0, 0.01, 0.0, 7 + rng.normal(0, 0.2), 1.0])))
            chips.append(d["chip"] * x + rng.normal(0, 0.05, 4))
            hidden = payload("I", np.zeros((9, 384), np.float32), np.zeros(9, bool), chips=chips[-1])
            events += [Event(f"{name}/image", i + 1, t, (photo,), query=False),
                       Event(f"{name}/chip", i + 1, t, (Reading("I", f"chip:{u}-{i}", t, hidden),), query=False)]
            early.append(there)
            ids.append(key), tau.append(t), hashes.append(h if there else "")
            absolute.append(a if there else np.full((3, 8), np.nan)), joint.append(j if there else np.full(12, np.nan))
            w.wear.setdefault(u, {})[key] = float(wear + offsets[block] + rng.normal(0, 1.0))
        n = len(rows)
        w.events[u], w.life[u], w.speed[u] = events, float(end), float(b)
        w.series[u] = Series(ids=np.array(ids), operation=np.arange(1, n + 1), tau=np.array(tau), absolute=np.array(absolute), joint=np.array(joint),
                             image=np.full((n, 19), np.nan), force_hash=np.array(hashes), image_hash=np.array([""] * n),
                             image_new_operation=np.full(n, -1), context=np.zeros(6))
    return w


def awkward():
    """A small workshop whose first tool is replayed with every delivery case of handbook 17: missing force (natural), a
    repeated report, delayed inspections, and an event with nothing new."""
    from wp05.replay import View

    w = workshop(3, seed=5, rate=3.0)
    cases = {u: View("physical") for u in w.events}
    cases["T102"] = View("physical", delay=1)
    repeated = list(w.events["T101"])
    at = next(i for i, e in enumerate(repeated) if e.query and e.report and e.op > 3)
    e = repeated[at]
    repeated.insert(at + 1, Event(e.key + "/again", e.op, e.time, e.raw, e.report, query=False))
    w.events["T101"] = repeated
    return w, cases
