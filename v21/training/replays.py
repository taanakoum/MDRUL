"""Tools as training items: one replayed stream with its physical forecast and, where allowed, its outcomes.

Two sources with one interface: the released recordings, and the synthetic workshop used by tests. Each tool has its
undamaged replay and a fixed pool of altered ones drawn in advance, so parts of the network that are frozen in a stage are
computed once per item. Outcomes are attached only for tools named in `labels`."""
import hashlib
from dataclasses import dataclass, field, replace

import data.source  # noqa: F401
import numpy as np
import torch
from wp05.replay import Report, View

from data.batch import fit_assets
from objectives.survival import EXACT
from v21.data import events as real
from v21.data import streams
from v21.data.events import BURSTS, FAMILIES, NATURAL, Spec, draw
from v21.training import crossfit, targets

POOL = 24


class Released:
    """Nonastreda, main cohort. `train` names the outer-training tools: donors of shuffled reports come only from them."""

    def __init__(self, train, report="clauses"):
        from data.features import series
        from v21.data import clauses

        self.report, self.train, self.texts = report, sorted(train), None if report in ("pooled", "none") else clauses.store()
        self.name = f"nonastreda-wear110/{report}" + ("/" + "-".join(self.train) if report == "shuffled" else "")
        self.tools = sorted(real.released())
        self.series = {u: series(u, real.released()[u]) for u in self.tools}

    def donor(self, u):
        t = self.train
        return t[(t.index(u) + 1) % len(t)] if u in t else t[0]

    def events(self, u, spec):
        return real.events(u, replace(spec, report=self.report), self.donor(u) if self.report == "shuffled" else None)

    def passes(self, u):
        return len(self.series[u].ids)

    def other_words(self, u):
        """{pass event: the four clauses in their second wording}, for the paraphrase term."""
        out = {}
        for e in real.events(u, Spec(report="paraphrase")):
            if e.report:
                full = max(e.report.variants.values(), key=lambda r: r.payload["slot_on"].sum())
                out[e.key] = full.payload["slots"], full.payload["slot_on"]
        return out

    def mild(self, u):
        """{photo event: four lightly relit versions}"""
        from data.features import load
        rows = [load(f"image-mild-{i}") for i in range(4)]
        return {e.key: [r[e.key.rsplit("/", 1)[0]]["tokens"] for r in rows] for e in real.events(u, Spec()) if e.key.endswith("/image")}


class Made:
    """The synthetic workshop under the same alterations; damage acts on its made-up features."""

    def __init__(self, workshop):
        self.w, self.tools, self.series, self.texts = workshop, sorted(workshop.events), workshop.series, workshop.texts
        self.name = "made/" + hashlib.sha256(b"".join(np.ascontiguousarray(np.nan_to_num(self.series[u].absolute)).tobytes() for u in self.tools)).hexdigest()[:16]

    def passes(self, u):
        return len(self.series[u].ids)

    def events(self, u, spec):
        out, size = [], 1.5 if (spec.force + spec.image).count("severe") else 0.5
        for e in self.w.events[u]:
            if spec.hit(e.op) and e.raw:
                r = e.raw[0]
                rng = np.random.default_rng([len(e.key), e.op, 7])
                noise = lambda x: (x + size * rng.normal(0, 1, x.shape)).astype(x.dtype)  # noqa: E731,B023
                if r.kind == "F" and spec.force != "force-clean":
                    p = {**r.payload, "x": noise(r.payload["x"] * 0.5), "absolute": noise(r.payload["absolute"]), "joint": noise(r.payload["joint"]),
                         "quality": r.payload["quality"] + np.array([0.2 * size, 0, 0, 0, -0.2 * size])}
                    e = replace(e, raw=(replace(r, payload=p),))
                elif r.kind == "I" and spec.image != "image-clean" and not e.key.endswith("/chip"):
                    p = {**r.payload, "x": noise(r.payload["x"] * 0.5), "quality": r.payload["quality"] + np.array([0, 0, 0, -size, 0])}
                    e = replace(e, raw=(replace(r, payload=p),))
                if spec.contradict and e.report:
                    def lie(v):
                        x = v.payload["slots"].copy()
                        x[1] = self.texts["force level 99"]
                        return replace(v, payload={**v.payload, "slots": x})
                    e = replace(e, report=Report(e.report.key, e.report.parents, {k: lie(v) for k, v in e.report.variants.items()}))
            out.append(e)
        return out

    def other_words(self, u):
        out = {}
        for e in self.w.events[u]:
            if e.report:
                full = max(e.report.variants.values(), key=lambda r: r.payload["slot_on"].sum())
                x = full.payload["slots"].copy()
                for j in np.flatnonzero(full.payload["slot_on"]):
                    x[j] = 0.8 * x[j] + 0.2 * self.texts[f"other wording {j}"]
                out[e.key] = x, full.payload["slot_on"]
        return out

    def mild(self, u):
        out = {}
        for e in self.w.events[u]:
            if e.key.endswith("/image"):
                x = e.raw[0].payload["x"]
                out[e.key] = [x + np.random.default_rng([e.op, k]).normal(0, 0.2, x.shape).astype(np.float32) for k in range(4)]
        return out


@dataclass
class Item:
    tool: str
    spec: Spec
    stream: dict
    base: dict
    target: dict | None = None
    end: dict | None = None
    damage: np.ndarray | None = None   # [L, 3] severity of simulated damage, NaN unknown or absent
    twin: np.ndarray | None = None     # [L] position of the same event in the undamaged stream
    memo: dict = field(default_factory=dict)  # outputs of frozen parts, cleared when a stage ends

    @property
    def natural(self):
        return self.spec.family == "natural"

    @property
    def redundant(self):
        """Only the wording changed: every measurement is the same, so the forecast should be too."""
        return self.spec.contradict


    @property
    def mild(self):
        """A capture is damaged a little and nothing is lost."""
        return self.spec.family == "degraded" and "severe" not in self.spec.force + self.spec.image


def severity(s, spec):
    """How damaged each fresh capture is: 0 sound, 0.5 moderate, 1 severe. A report about a damaged recording is honest, so
    its own soundness is left unknown."""
    out = np.where(s["fresh"], 0.0, np.nan)
    hit = np.array([spec.hit(op) for op in s["operation"]])
    level = 1.0 if "severe" in spec.force + spec.image else 0.5
    if spec.force != "force-clean":
        out[hit & s["fresh"][:, 0], 0] = level
        out[hit & s["fresh"][:, 2], 2] = np.nan
    if spec.image != "image-clean":
        out[hit & s["fresh"][:, 1], 1] = level
    if spec.contradict:
        out[hit & s["fresh"][:, 2], 2] = 1.0
    return out


class Replays:
    """All items of one role. fit: tools that train; labels: outcomes of the tools the role may learn from or be stopped by."""

    def __init__(self, source, fit, labels=None, anchor="ridge", seed=0, pool=POOL, noise="seconds", families=FAMILIES, inputs="all"):
        """inputs: "all"; "descriptors": no force embedding; "embeddings": no force descriptors beside the physical forecast."""
        self.source, self.fit, self.labels, self.seed, self.size = source, tuple(sorted(fit)), labels, seed, pool
        lives = [labels.tails[u] for u in self.fit]
        from models.prognostics import fit_lifetime
        life = fit_lifetime(lives)
        self.lives = [exact if kind == EXACT else lower for kind, exact, lower, _ in lives]
        self.life = life
        self.assets = fit_assets(source.series, self.fit, float(100 * np.exp(life.mu + life.sigma**2 / 2)))
        self.kind, self.noise, self.anchors = anchor, noise, crossfit.Anchors(source.series, labels, self.fit, anchor, noise)
        self.items, self.families, self.inputs = {}, tuple(families), inputs
        if inputs not in ("all", "descriptors", "embeddings"):
            raise ValueError(inputs)

    def item(self, u, spec=Spec(), whole=False):
        """whole: keep events after the endpoint (for forecasts and label-free training)."""
        key = (u, spec, whole)
        if key not in self.items:
            s = streams.stream(self.source.events(u, spec), spec.view, self.assets, self.source.texts)
            known = self.labels is not None and u in self.labels.tails
            if known and not whole:
                s = streams.cut(s, targets.inside(s, self.labels.tails[u]))
            base = self.anchors.trace(u, s)
            if self.inputs == "descriptors":
                s["force_mask"] = np.zeros_like(s["force_mask"])
            elif self.inputs == "embeddings":
                s["physical"], s["joint_relative"] = np.full_like(s["physical"], np.nan), np.full_like(s["joint_relative"], np.nan)
            out = Item(u, spec, s, base, damage=severity(s, spec))
            if known:
                out.target = targets.outcome(u, s, None, self.labels)
                if not whole:
                    out.end = targets.ending(s, self.labels, u)
            if spec.family == "natural":
                out.twin = np.arange(len(s["time"]))
            else:
                first = {e: i for i, e in enumerate(self.item(u, whole=whole).stream["events"])}
                out.twin = np.array([first.get(e, -1) for e in s["events"]])
            self.items[key] = out
        return self.items[key]

    def wear(self, u):
        """{pass: measured wear} of a tool whose labels this role may see."""
        names = {str(e).split("/")[0] for e in self.source.series[u].ids}
        return {k.split("/")[0]: v for k, v in self.labels.wear.items() if k.split("/")[0] in names}

    def altered(self, u, k):
        """Item k of the pool of tool u; the draw depends on the tool's place in the role, never on its name."""
        rng = np.random.default_rng([self.seed, 21, self.fit.index(u) if u in self.fit else 99, k])
        return self.item(u, draw(rng, self.source.passes(u), families=self.families))

    def forget(self):
        for i in self.items.values():
            i.memo.clear()


def monitor_views():
    """Fixed views for choosing the epoch: undamaged, and one of every kind of alteration (V21-D6). Onsets do not use the
    tool's length."""
    block = lambda policy, onset, length, hidden: View(policy, "fixed_block", onset=onset, length=length, hidden=hidden)  # noqa: E731
    return [Spec(), Spec(block("physical", 8, 5, "F"), "source_outage", 8, 5), Spec(block("feed", 8, 5, "F"), "feed_outage", 8, 5),
            Spec(block("physical", 16, 5, "I"), "source_outage", 16, 5), Spec(NATURAL, "degraded", 16, 5, force="force-hbgap-severe"),
            Spec(NATURAL, "degraded", 24, 5, image="image-hbcover-severe"), Spec(View("physical", delay=1), "delayed"),
            Spec(NATURAL, "contradiction", 16, 5, contradict=True), Spec(block("physical", 24, 3, "FI"), "coupled", 24, 3)]


def collate(items):
    """One batch: inputs b, physical forecasts, outcomes, endings and the bookkeeping of twins."""
    b = streams.collate([i.stream for i in items])
    n = b["valid"].shape[1]
    out = dict(b=b, base=crossfit.stack([i.base for i in items], n), items=items)
    tools = {u: k for k, u in enumerate(dict.fromkeys(i.tool for i in items))}
    out["unit"] = torch.tensor([tools[i.tool] for i in items])
    count = torch.bincount(out["unit"])
    out["weight"] = (1.0 / count[out["unit"]]).double()  # a tool's undamaged and altered copies share its weight
    out["natural"] = torch.tensor([i.natural for i in items])
    if all(i.target is not None for i in items):
        out["y"] = targets.stack([i.target for i in items], n)
    if all(i.end is not None for i in items):
        out["end"] = {k: torch.tensor([i.end[k] for i in items], dtype=torch.long if k == "kind" else torch.float64) for k in ("kind", "gap", "lower", "upper")}
    out["damage"] = torch.from_numpy(np.stack([np.concatenate([i.damage, np.full((n - len(i.damage), 3), np.nan)]) for i in items]))
    home = {i.tool: k for k, i in enumerate(items) if i.natural}
    match = torch.full((len(items), n, 2), -1)
    for k, i in enumerate(items):
        if i.tool in home:
            t = torch.from_numpy(i.twin)
            match[k, : len(t), 1] = t
            match[k, : len(t), 0] = torch.where(t >= 0, home[i.tool], -1)
    out["match"] = match
    out["redundant"], out["mild"] = (torch.tensor([getattr(i, k) for i in items]) for k in ("redundant", "mild"))
    return out


assert BURSTS == (1, 3, 5)
