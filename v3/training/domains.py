"""Training on some datasets and forecasting the tools of another one (V3 handbook 13.1, "Dataset holdout").

`Union` hands out the tools of several datasets as one source. Two datasets may use the same names (event T10R3B1 exists in both), so tools and events
get names that say where they come from. The held-out dataset gives inputs for its forecasts and nothing else: it is not in the pretraining, the scales,
the thresholds, the stopping or any choice. Every feature is computed per record by frozen encoders fixed in advance.

What the datasets share (V3-D43): flank wear in micrometres, seconds of cutting, and as endpoint the first reading of at least 110 um, known as an
interval between two readings or as not reached. The published countdowns end at other events and are not used. Whether both datasets measure the same
edge in the same way is not known, so the error of the wear estimate is the first result; the endpoint is scored by likelihood, beside cutting time alone.

Weighting, where there are two or more source datasets: "tool", every tool once per epoch; "domain", first the dataset, then a tool of it, so that a small
dataset counts as much as a large one."""
import math
import re
from collections import ChainMap
from dataclasses import replace
from functools import lru_cache

import data.source  # noqa: F401
import numpy as np

from data.censoring import crossing
from data.cohort import Labels
from data.endpoints import WEAR_UM
from v21.matwi.roles import Toward
from v21.training.replays import Replays

APART, ROTATIONS, WATCH = 1000, 4, 0.2
# held out: (trained on, tested on). The first two are what the datasets on disk allow; the last three are the rotation that the handbook asks for
HOLDOUTS = dict(to_matwi=(("nonastreda",), "matwi"), to_nonastreda=(("matwi",), "nonastreda"), to_qit=(("nonastreda", "matwi"), "qit"),
                to_matwi_of3=(("nonastreda", "qit"), "matwi"), to_nonastreda_of3=(("matwi", "qit"), "nonastreda"))
MISSING = ("qit",)                                                                 # QIT-CEMC is not on this disk
WEIGHTINGS = ("tool", "domain")


class Domain:
    """One dataset inside a union, under names of its own: tool "matwi:Set10", event "T1010R3B1/end"."""

    def __init__(self, name, number, source, wear, tools):
        """wear(tools) -> {tool: {event: um}}: a look at labels, taken only for the tools that `Union.labels` asks for. tools: those that take part."""
        self.name, self.number, self.source, self.wear = name, number, source, wear
        self.tools = {f"{name}:{u}": u for u in sorted(tools)}
        self.series = {n: replace(source.series[u], ids=np.array([self.event(i) for i in source.series[u].ids])) for n, u in self.tools.items()}

    def event(self, key):
        """The number of the tool goes up; the rest of the name says run and position and stays as it is."""
        return re.sub(r"^T(\d+)R", lambda m: f"T{int(m[1]) + APART * self.number}R", str(key))


class Union:
    def __init__(self, domains, weighting="tool"):
        if weighting not in WEIGHTINGS:
            raise ValueError(weighting)
        self.domains, self.weighting, self.dataset = {d.name: d for d in domains}, weighting, "union"
        self.of = {n: d for d in domains for n in d.tools}
        self.series = {n: s for d in domains for n, s in d.series.items()}
        ids = [i for s in self.series.values() for i in s.ids]
        if len(set(ids)) != len(ids) or len(self.domains) != len(domains):
            raise ValueError("two datasets use the same names")
        self.texts = ChainMap(*(d.source.texts or {} for d in domains))
        self.name = "union/" + "+".join(f"{d.name}={d.source.name}" for d in domains) + f"/{weighting}"
        self.wear_limit_um = self.reading_limit_um = WEAR_UM                       # the endpoint is this crossing, so simulated wear may answer

    def _of(self, n):
        return self.of[n], self.of[n].tools[n]

    def events(self, n, spec):
        d, u = self._of(n)
        return [replace(e, key=d.event(e.key)) for e in d.source.events(u, spec)]

    def passes(self, n):
        d, u = self._of(n)
        return d.source.passes(u)

    def other_words(self, n):
        d, u = self._of(n)
        return {d.event(k): v for k, v in d.source.other_words(u).items()}

    def mild(self, n):
        d, u = self._of(n)
        return {d.event(k): v for k, v in d.source.mild(u).items()}

    def labels(self, names):
        """Outcomes of these tools on the shared endpoint. A tool whose first reading is over the limit has none and is left out: `usable` names the rest."""
        tails, eligible, wear = {}, {}, {}
        for n in sorted(names):
            d, u = self._of(n)
            own = {d.event(k): float(v) for k, v in d.wear([u])[u].items() if v is not None and np.isfinite(v)}
            at = dict(zip(map(str, self.series[n].ids), map(float, self.series[n].tau)))
            rows = [(at[k], v) for k, v in own.items() if k in at]
            wear.update(own)
            if not rows or min(rows)[1] >= WEAR_UM:
                continue
            tails[n] = crossing(*zip(*rows), WEAR_UM)
            eligible.update(dict.fromkeys(at, math.nan))
        return Labels(tails, eligible, wear, {})


class Mixed(Replays):
    """A role whose fit tools come from several datasets."""

    def __init__(self, source, fit, *a, **k):
        super().__init__(source, fit, *a, **k)
        self.anchors = Toward(source.series, self.labels, self.fit, self.kind, self.noise)

    def groups(self):
        out = {}
        for u in self.fit:
            out.setdefault(self.source.of[u].name, []).append(u)
        return out

    def deal(self, rng):
        """The tools of one epoch in their order, as many as there are fit tools, or one more where a pair would stay half. Neighbours are trained on
        together."""
        groups = self.groups()
        if self.source.weighting == "tool" or len(groups) == 1:
            return [self.fit[i] for i in rng.permutation(len(self.fit))]
        decks, out, last, many = {g: [] for g in groups}, [], None, 2 * math.ceil(len(self.fit) / 2)
        while len(out) < many:
            turn = [list(groups)[i] for i in rng.permutation(len(groups))]        # every dataset once, then again
            if turn[0] == last:
                turn = turn[1:] + turn[:1]                                        # neighbours always come from two datasets
            for g in turn:
                if not decks[g]:
                    decks[g].extend(groups[g][j] for j in rng.permutation(len(groups[g])))
                out.append(decks[g].pop())
            last = turn[-1]
        return out[:many]

    def thin(self, plan, rng):
        """Pretraining plan [updates, tools, anchors] in which every dataset gives an update the same number of tools."""
        groups = self.groups()
        if self.source.weighting == "tool" or len(groups) == 1:
            return plan
        plan, place = plan.clone(), {u: i for i, u in enumerate(self.fit)}
        for row in plan:
            here = {g: [place[u] for u in v if (row[place[u]] >= 0).any()] for g, v in groups.items()}
            most = min(len(v) for v in here.values())
            for v in here.values():
                for i in [v[j] for j in rng.permutation(len(v))][most:]:
                    row[i] = -1
        return plan


def split(names, k):
    """(fit, monitor) number k of one source dataset: a fifth of its tools choose the epochs, others each time."""
    names, few = sorted(names), max(1, round(WATCH * len(names)))
    watch = names[k::ROTATIONS][:few]
    return [n for n in names if n not in watch], watch


def sides(sources, held, labels, role):
    """(fit, monitor, validation) of one role. labels: of the source tools, which say which of them have a usable endpoint."""
    fit, monitor = [], []
    for d in sources:
        mine = [n for n in d.tools if n in labels.tails]
        a, b = (mine, []) if role == "refit" else split(mine, int(role[5:]))
        fit, monitor = fit + a, monitor + b
    return tuple(sorted(fit)), tuple(sorted(monitor)), tuple(sorted(held.tools))


def roles(sources, held, role, weighting="tool", **options):
    """(role, monitor, validation) for one held-out dataset. sources, held: `Domain`s. validation: every tool of the held-out dataset."""
    union = Union([*sources, held], weighting)
    labels = union.labels([n for d in sources for n in d.tools])                   # never those of the held-out dataset
    fit, monitor, validation = sides(sources, held, labels, role)
    used = {*fit, *monitor}
    ids = {str(i) for n in used for i in union.series[n].ids}
    labels = Labels({n: labels.tails[n] for n in sorted(used)}, {e: v for e, v in labels.eligible.items() if e in ids},
                    {e: v for e, v in labels.wear.items() if e in ids}, {})
    return Mixed(union, fit, labels, **options), monitor, validation


# ---- the datasets that are here --------------------------------------------------------------------------------------------------------------------------
@lru_cache(maxsize=4)
def dataset(name, number, report="clauses"):
    """The `Domain` of one released dataset with all of its tools. Its source holds no outcome."""
    if name == "nonastreda":
        from data.endpoints import wear
        from v3.training import cohorts
        from v21.training.roles import source, test_tools

        return Domain(name, number, source(0, report), wear, {u for f in cohorts.FOLDS[name] for u in test_tools(f)})
    if name == "matwi":
        from v3.training import cohorts
        from v21.matwi import roles as own

        s = own.source(0, "last", False, report)
        s.name += f"/{cohorts.matwi_code()}"
        return Domain(name, number, s, own.wear, {u for f in cohorts.FOLDS[name] for k in ("train", "test") for u in own.released_folds()[f][k]})
    raise FileNotFoundError(f"the release of {name} is not here; a dataset joins as a `Domain` with a source, its wear readings in um and its tools")


def blocked(holdout):
    """The datasets that this holdout needs and that are not here."""
    sources, held = HOLDOUTS[holdout]
    return [n for n in (*sources, held) if n in MISSING]


def domains(holdout, report="clauses"):
    sources, held = HOLDOUTS[holdout]
    return [dataset(n, i, report) for i, n in enumerate(sources)], dataset(held, len(sources), report)


def material(holdout, role, weighting="tool", report="clauses", version="wear110", **options):
    if version != "wear110":
        raise ValueError(f"the datasets do not share the endpoint {version}")
    return roles(*domains(holdout, report), role, weighting, **options)


def rotations(holdout, count=ROTATIONS):
    """[(fit, monitor, validation)] of the registered roles."""
    sources, held = domains(holdout)
    labels = Union([*sources, held]).labels([n for d in sources for n in d.tools])
    return [sides(sources, held, labels, f"inner{k}") for k in range(count)]


def outcomes(holdout, names=None):
    """Labels of tools of the held-out dataset. The caller records the look."""
    sources, held = domains(holdout)
    return Union([*sources, held]).labels(names or held.tools)
