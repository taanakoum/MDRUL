"""What a few readings of a new tool are worth: adaptation of a finished network (V3 handbook 13.2 and "V3 · Adaptation boundary").

Two questions with separate names. "tools": complete lifecycles of support tools, forecasts for other tools (transfer to a new tool).
"prefix": the first readings of the tool itself, two passes left out, forecasts for the rest of its life (personalization, never an
unseen-tool test). "wp09" is the historical diagnostic: operations 1-10, embargo 11-12, forecasts from 13.

The network, the streams and the forecasts come from a role that holds no outcome of any target tool. `Reader` is the only door to outcomes:
it hands out the wear readings of the support, and the endpoint of a support tool that has finished, and counts them. That a tool goes on
running proves nothing about a wear limit (9.7): for a running tool the direct experts learn only what its own readings say about the limit.
Forecasts are made before anything else about the target tools is read. The router never moves.

    python -m v3.evaluation.adaptation full --folds 0 --only 0          writes adaptation.npz and adaptation.json beside the run"""
import argparse
import contextlib
import copy
import json
import math
import os
import time
from dataclasses import dataclass, field

import data.source  # noqa: F401
import numpy as np
import torch
from torch import nn

from data.censoring import crossing
from data.cohort import Labels
from data.endpoints import WEAR_UM
from objectives.survival import CENSORED
from v3.encoders.adaptive import LowRank
from v3.evaluation import deployment, records
from v3.training.course import ADAPT, DIRECT, WEAR
from v3.training.keys import same
from v21.objectives import supervised as loss
from v21.training import targets
from v21.training.stages import resting

BUDGETS, STEPS, USUAL, EMBARGO = (5, 10, 20), (1, 5, 20), 10, 2
RATE, FOUNDATION, WHOLE, DECAY, CLIP, PROX = 1e-4, 1e-5, 1e-6, 0.01, 1.0, 0.01
UPSTREAM = ("ref.adapters.", "ref.factors.", "ref.operating.", "ref.bypass.", "ref.bottleneck.", "ref.bridge.", "ref.gates.", "ref.attention.", "graph.", "memory.")
NOTHING = (CENSORED, math.nan, 0.0, math.inf)   # an endpoint after time zero: no information
NEVER = ("router.",)   # its inputs would have to be forecasts of tools that the experts never saw


@dataclass(frozen=True)
class Level:
    name: str
    level: str            # row of the table of 13.2, or "V3" for the four arms of the adaptation boundary
    free: bool = False    # uses no outcome at all
    lives: bool = False   # also learns from the endpoint of finished support tools, or from what the readings of a running one say about the limit
    encoder: bool = False # needs a network whose encoders carry low-rank updates


LEVELS = {k.name: k for k in (
    Level("zero", "L0", free=True), Level("no speed", "L0", free=True), Level("inputs", "L1", free=True), Level("bias", "L1"), Level("speed", "V3"), Level("projection", "V3"),
    Level("adapters", "L2"), Level("reliability", "L3"), Level("attention", "L4"), Level("attention8", "L4"), Level("foundation", "L5", encoder=True),
    Level("encoder", "V3", encoder=True), Level("encoder and decoder", "V3", lives=True, encoder=True), Level("whole", "comparator", lives=True))}


class Unsupported(ValueError):
    """The record cannot carry this comparison, for example a tool with fewer readings than the budget."""


# ---- outcomes, and only those that the comparison allows -----------------------------------------------------------------------------------------
class Reader:
    """The only door to the outcomes of target tools."""

    def __init__(self, labels):
        self.labels, self.given = labels, dict(wear=0, lives=0)
        self.known = {str(k).split("/")[0]: float(v) for k, v in labels.wear.items()}

    def measured(self, passes):
        """Which of these passes were followed by a reading. That a tool was inspected is no outcome."""
        return [p for p in passes if p in self.known]

    def wear(self, passes):
        out = {p: self.known[p] for p in passes}
        self.given["wear"] += len(out)
        return out

    def life(self, u):
        self.given["lives"] += 1
        return self.labels.tails[u]


@dataclass
class Support:
    """What an adaptation may look at. items: streams with these outcomes and no other; cutoff: last operation whose forecasts do not count."""
    kind: str
    items: list
    query: tuple
    cutoff: int
    given: dict
    passes: dict = field(default_factory=dict)
    lost: dict = field(default_factory=dict)


def of_pass(event):
    return str(event).split("/")[0]


def with_outcomes(course, item, wear, record):
    """The item with a few readings joined to it. record: endpoint of a finished tool, or what the readings of a running one say about it."""
    s, u = item.stream, item.tool
    out = copy.copy(item)
    out.memo = {}
    known = Labels({u: record}, {str(e): 0.0 for e, q in zip(s["events"], s["query"]) if q}, {f"{p}/end": w for p, w in wear.items()}, {})
    out.target = targets.outcome(u, s, None, known)
    out.record, out.inside = record, len(s["time"])
    return out


def prefix(course, reader, u, budget=None, operations=None, limit=WEAR_UM):
    """Support from the beginning of the tool that is forecast afterwards. budget: number of readings; operations: number of operations."""
    item = deployment.first(course, course.item(u), 10**6)
    s = item.stream
    ends = [i for i in range(len(s["time"])) if s["query"][i]]
    op = np.asarray(s["operation"])
    if operations is None:
        have = reader.measured([of_pass(s["events"][i]) for i in ends])
        if len(have) < budget:
            raise Unsupported(f"{u} has {len(have)} readings, {budget} are needed")
        last = max(op[i] for i in ends if of_pass(s["events"][i]) == have[budget - 1])
    else:
        last = operations
    cutoff = last + EMBARGO
    after = [i for i in ends if op[i] > cutoff]
    if not after:
        raise Unsupported(f"{u} has no pass after operation {cutoff}")
    n = int((op <= last).sum())
    cut = deployment.first(course, item, n)
    passes = reader.measured([of_pass(s["events"][i]) for i in ends if op[i] <= last])
    if not passes:
        raise Unsupported(f"{u} has no reading up to operation {last}")
    before, t = dict(reader.given), np.asarray(s["time"], float)
    wear, at = reader.wear(passes), {of_pass(s["events"][i]): t[i] for i in ends}
    try:
        record = crossing([at[p] for p in passes], [wear[p] for p in passes], limit)
    except ValueError:                                                        # above the limit from the first reading on: nothing usable
        record = NOTHING
    joined = with_outcomes(course, cut, wear, record)
    gone = [i for i in ends if op[i] <= cutoff]
    lost = dict(forecasts=len(gone) / len(ends), exposure=float(t[gone[-1]] / t[ends[-1]]), events=[str(s["events"][i]) for i in ends])
    return Support("prefix" if operations is None else "wp09", [joined], (u,), int(cutoff), {k: reader.given[k] - before[k] for k in before}, {u: passes}, {u: lost})


def tools(course, reader, support, query, budget, lives=False):
    """Support from finished tools, forecasts for others. The readings are spread evenly over the lives of the support tools."""
    if set(support) & set(query):
        raise ValueError("a support tool cannot be forecast as a new one")
    before, items, passes = dict(reader.given), [], {}
    records_ = {u: reader.life(u) for u in support} if lives else {}
    for j, u in enumerate(support):
        item = deployment.first(course, course.item(u), 10**6)
        have = reader.measured([of_pass(e) for e, q in zip(item.stream["events"], item.stream["query"]) if q])
        share = budget // len(support) + (j < budget % len(support))
        if len(have) < share or not share:
            raise Unsupported(f"{u} has {len(have)} readings, {share} are needed")
        passes[u] = [have[i] for i in np.unique(np.round(np.linspace(0, len(have) - 1, share)).astype(int))]
        items.append(with_outcomes(course, item, reader.wear(passes[u]), records_.get(u, NOTHING)))
    return Support("tools", items, tuple(query), 0, {k: reader.given[k] - before[k] for k in before}, passes, {u: dict(forecasts=0.0, exposure=0.0, events=[]) for u in query})


# ---- one adaptation --------------------------------------------------------------------------------------------------------------------------------
@contextlib.contextmanager
def another(course, net):
    """The course with another network, for as long as this lasts."""
    own = course.net
    course.net = net
    course.forget()
    try:
        yield net
    finally:
        course.net = own
        course.forget()


def twin(net):
    """A copy of the network. Some parts keep what their last pass has seen, for a loss that asks for it; the copy starts without a pass."""
    kept = []
    for m in net.modules():
        for k, v in list(vars(m).items()):
            some = [v] if torch.is_tensor(v) else list(v.values()) if isinstance(v, dict) else list(v) if isinstance(v, (list, tuple)) else []
            if k not in ("_parameters", "_buffers", "_modules") and any(torch.is_tensor(x) and not x.is_leaf for x in flat(some)):
                kept.append((m, k, v))
                setattr(m, k, type(v)() if isinstance(v, (dict, list, tuple)) else None)
    try:
        return copy.deepcopy(net)
    finally:
        for m, k, v in kept:
            setattr(m, k, v)


def flat(values):
    for v in values:
        if isinstance(v, dict):
            yield from flat(v.values())
        elif isinstance(v, (list, tuple)):
            yield from flat(v)
        else:
            yield v


def trained(net, name):
    """{parameter name: rate} of a level. The rank-limited levels put their factors into the copy first."""
    names = [n for n, _ in net.named_parameters()]
    starting = lambda *k: {n: RATE for n in names if n.startswith(k)}  # noqa: E731
    if name in ("attention", "attention8"):
        a, rank = net.ref.attention, 4 if name == "attention" else 8
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(61)
            a.from_gate = LowRank(a.from_gate, rank)
            for i in range(len(a.val)):
                a.val[i] = LowRank(a.val[i], rank)
        return {n: RATE for n, _ in net.named_parameters() if n.startswith("ref.attention.") and (".a." in n or ".b." in n)}
    if name == "bias":
        return {n: r for n, r in starting(*UPSTREAM, *WEAR).items() if n.endswith("bias")}
    if name == "projection":
        norms = {f"{m}." for m, k in net.named_modules() if isinstance(k, nn.LayerNorm) and m.startswith(UPSTREAM)}
        return starting(*norms, "ref.adapters.proj.")
    if name == "adapters":
        return starting(*ADAPT)
    if name == "reliability":
        return starting(*ADAPT, "ref.gates.integrity.")
    low = {n: FOUNDATION for n in names if n.startswith("encoders.tails.") and (".a." in n or ".b." in n)}
    if name == "foundation":
        return low
    if name in ("encoder", "encoder and decoder"):
        return {**low, **starting("encoders.mixes."), **(starting(*DIRECT) if name.endswith("decoder") else {})}
    if name == "whole":
        frozen = tuple(f"encoders.tails.{k}." for k in ("force", "image", "text"))
        return {n: WHOLE for n in names if not n.startswith((*NEVER, *frozen)) or n in low}
    raise ValueError(name)


def cost(course, support, lives):
    """L_wear on the readings of the support; with lives also what the direct experts are told by endpoints or by survival."""
    x, o = course.learn(support.items, 0)
    v, inside = course.view(o, x), dict(x["b"], valid=x["inside"])
    w = course.how.weights
    wear, parts = loss.progression(v, x["y"], inside, x["weight"], course.facts, course.net.ref)
    state = loss.state_wear(v, x["y"], inside, x["weight"], course.facts)
    if wear is None:
        raise Unsupported("no reading lies before the endpoint")
    total = w.progression * wear + w.state_wear * state
    record = dict(wear=float(wear.detach()), level=float(parts["level"].detach()), state_wear=float(state.detach()))
    if lives:
        on = inside["valid"] & x["b"]["query"]
        value, known = course.nll(course.laws(o, x, on, router=False), x, on, "N")
        if known.any():
            life = loss.reduce(torch.zeros(on.shape, dtype=torch.float64).index_put((on,), value), torch.zeros(on.shape, dtype=torch.bool).index_put((on,), known), x["weight"])
            total, record["life"] = total + life, float(life.detach())
    return total, record


def adapt(course, name, support, steps=(USUAL,), prox=PROX, seed=0):
    """{number of updates: (network, record)}: copies of the course's network after each of these numbers of updates on the support. Dropout acts
    on the low-rank factors only; every other part computes as it will while forecasting."""
    begun, source, level = time.monotonic(), course.net, LEVELS[name]
    if level.encoder and source.encoders is None:
        raise Unsupported(f"{name} needs a network with low-rank updates in its encoders")
    net = twin(source)
    net.zero_grad(set_to_none=True)
    record = dict(level=level.level, name=name, support=support.kind, given=dict(support.given), passes=support.passes, prox=prox, seed=seed)
    if name in ("zero", "no speed", "inputs", "speed"):
        with another(course, net), torch.no_grad(), resting(net):
            extra = dict(zero=lambda *_: {}, inputs=rescaled, speed=reweighted, **{"no speed": equal_speeds})[name](course, net, support)
        return {0: (net, dict(record, updates=0, trained=0, seconds=time.monotonic() - begun, **extra))}
    rates = trained(net, name)
    if not rates or any(n.startswith(NEVER) for n in rates):
        raise AssertionError(f"{name}: {sorted(rates)[:3]}")
    if name == "whole" and max(steps) > 10:
        steps = tuple(s for s in steps if s <= 10)
    named = [(n, p, rates[n]) for n, p in net.named_parameters() if n in rates]
    for n, p in net.named_parameters():
        p.requires_grad_(n in rates)
    start = [p.detach().clone() for _, p, _ in named]
    size = sum(p.numel() for p in start)
    opt = torch.optim.AdamW([dict(params=[p for _, p, k in named if k == r], lr=r) for r in sorted(set(rates.values()))], weight_decay=DECAY)
    out, history = {}, []
    with another(course, net), torch.random.fork_rng(devices=[]):
        torch.manual_seed(7000 + seed)
        net.eval()
        for m in net.modules():
            if isinstance(m, LowRank):
                m.train(any(p.requires_grad for p in m.parameters()))
        course.rest(not level.encoder and name != "whole")
        for k in range(1, max(steps) + 1):
            opt.zero_grad(set_to_none=True)
            value, row = cost(course, support, level.lives)
            far = sum((p - q).square().sum() for (_, p, _), q in zip(named, start)) / size
            (value + prox * far).backward()
            reached = sum(p.numel() for _, p, _ in named if p.grad is not None and bool(p.grad.any()))
            row["gradient"] = float(nn.utils.clip_grad_norm_([p for _, p, _ in named], CLIP, error_if_nonfinite=True))
            opt.step()
            history.append(dict(row, moved=float(far.detach())))
            if k in steps:
                got = twin(net).eval()
                got.zero_grad(set_to_none=True)
                if got.encoders is not None:
                    got.encoders.rest(True)
                out[k] = got, dict(record, updates=k, trained=size, reached=reached, seconds=time.monotonic() - begun, history=list(history))
    course.rest()
    return out


# ---- the levels without an optimizer -------------------------------------------------------------------------------------------------------------
def equal_speeds(course, net, support):
    """The control without personalization: all tools wear at the common speed, so watching the tool cannot change its speed."""
    if net.sampling:
        raise Unsupported("a sampled speed has no fixed nodes")
    net.ref.grid.x.zero_()
    return {}


def rescaled(course, net, support):
    """L1 without labels: the input scales move towards those of the support streams by the weight of one more tool among the fit tools."""
    probe = twin(net)
    with another(course, probe):
        x = {f"{k}": course.batch([i])["b"] for k, i in enumerate(support.items)}
        probe.ref.fit_inputs(x)
    share, changed = len(support.items) / (len(course.role.fit) + len(support.items)), 0
    theirs = dict(probe.named_buffers())
    for n, b in net.named_buffers():
        if b.is_floating_point() and not torch.equal(b.nan_to_num(), theirs[n].nan_to_num()):
            new = b + share * (theirs[n] - b)
            b.copy_(torch.where(new.isfinite(), new, b))
            changed += b.numel()
    return dict(numbers=changed, share=share)


def reweighted(course, net, support, share=1.0):
    """Only the posterior of the speed: each of the nine speeds has its own wear path, and the readings say how well each path fits. The
    spread is the error of the wear estimate on the tools that the source network was not fitted on; `share` < 1 discounts readings of one
    tool that repeat each other's error."""
    if net.sampling:
        raise Unsupported("a sampled speed has no fixed nodes")
    if support.kind == "tools":
        raise Unsupported("the speed of one tool says nothing about the speed of another")
    sd = wear_error(course)
    x = course.batch(support.items)
    o = net(x["b"])
    y = x["y"]["wear"]
    on = y.isfinite() & x["inside"] & x["b"]["query"]
    fit = -0.5 * ((o["state"]["level"].double() - y.nan_to_num()[..., None]) / sd).square()
    gain = (fit * on[..., None]).sum((0, 1)) * share
    before = net.ref.grid.log_weight.softmax(-1)
    net.ref.grid.log_weight.copy_(torch.log_softmax(net.ref.grid.log_weight + gain, -1))
    after = net.ref.grid.log_weight.exp()
    return dict(wear_sd=sd, discount=share, before=before.tolist(), after=after.tolist(), readings=int(on.sum()))


def wear_error(course):
    """Root mean square error in micrometres of the wear estimate on the monitor tools, which the source network was not fitted on."""
    rows = []
    for u in course.monitor or course.role.fit:
        x = course.batch([course.item(u)])
        o, y = course.net(x["b"]), x["y"]["wear"]
        on = y.isfinite() & x["inside"] & x["b"]["query"]
        if on.any():
            rows.append(float((o["state"]["common"].double() - y)[on].square().mean()))
    return max(1.0, math.sqrt(float(np.mean(rows))))


# ---- forecasts and what they are worth -----------------------------------------------------------------------------------------------------------
@torch.no_grad()
def forecasts(course, net, support):
    """{tool: record} after the support has been replayed from the beginning with the adapted network: no state of the old one survives."""
    out = {}
    with another(course, net), resting(net):
        for u in support.query:
            item = deployment.first(course, course.item(u), 10**6)
            x = course.batch([item])
            on = x["b"]["valid"] & x["b"]["query"]
            o = net(x["b"], keep_tasks=True)
            r, = records.of_pass(course, o, x, course.laws(o, x, on), on)
            keep = np.asarray(item.stream["operation"])[np.asarray(item.stream["query"])] > support.cutoff
            out[u] = {k: v[keep] for k, v in r.items()}
    return out


def judged(rows, reader_labels):
    """{tool: measures} of forecasts joined with the outcomes of their own tools; called after every forecast is made."""
    from v21.evaluation import analysis

    return analysis.measures({0: [{(u, "natural"): r for u, r in rows.items()}]}, reader_labels.eligible, reader_labels.wear)


def at_home(course, net):
    """{tool: measures} in the domain that the network came from: the tools that chose its epochs, or the fit tools of a refit."""
    rows = forecasts(course, net, Support("home", [], tuple(course.monitor or course.role.fit), -1, {}))
    return {u: {k: r.get(k) for k in ("mae_s", "nll", "wear_now_um")} for u, r in judged(rows, course.role.labels).items()}


# ---- the comparison ---------------------------------------------------------------------------------------------------------------------------------
def supports(course, reader, names, kind, budget, lives=False):
    """The support/query pairs that a set of tools offers for one kind of question."""
    if kind == "tools":
        if len(names) < 2:
            raise Unsupported("transfer to a new tool needs a support tool and another one")
        return [tools(course, reader, (u,), tuple(v for v in names if v != u), budget, lives) for u in names]
    out = []
    for u in names:
        with contextlib.suppress(Unsupported):
            out.append(prefix(course, reader, u, budget, 10 if kind == "wp09" else None))
    if not out:
        raise Unsupported(f"no tool of {names} has {budget} readings and passes after them")
    return out


def rehearse(course, name, kind, budget, steps=(*STEPS, USUAL), measure="mae_s"):
    """Chooses the number of updates in the source domain alone: its monitor tools play the new tools. Without a rehearsal the usual 10 stay."""
    level = LEVELS[name]
    if level.free or name == "speed" or not course.monitor:
        return USUAL, []
    try:
        plays = supports(course, Reader(course.role.labels), course.monitor, kind, budget, level.lives)
    except Unsupported as e:
        return USUAL, [dict(unsupported=str(e))]
    rows = []
    for s in plays:
        for k, (net, _) in adapt(course, name, s, steps).items():
            got = judged(forecasts(course, net, s), course.role.labels)
            rows += [dict(tool=u, updates=k, **{m: r.get(m) for m in ("mae_s", "nll", "wear_now_um")}) for u, r in got.items()]
    mean = {k: np.mean([r[measure] for r in rows if r["updates"] == k and r[measure] is not None] or [math.inf]) for k in sorted({r["updates"] for r in rows})}
    best = min(mean, key=lambda k: (mean[k], k)) if mean and min(mean.values()) < math.inf else USUAL
    return best, rows


def compare(course, targets_, reader, names=tuple(LEVELS), kinds=("prefix", "tools", "wp09"), budgets=BUDGETS, rehearsal=True, log=print):
    """(forecasts {(tool, cell): record}, cells): every level, question and budget, all from the same source network and each with a new
    optimizer. Nothing here has seen an outcome that `cells` does not list."""
    if course.choosing:
        raise ValueError("an arm that refuses evidence rebuilds its streams from the source; adapt its parent")
    held = [u for u in targets_ if u in course.role.fit or course.role.labels is not None and u in course.role.labels.tails]
    if held:
        raise AssertionError(f"the role holds outcomes of {held}")
    rows, cells = {}, []
    source = copy.deepcopy(course.net.state_dict())
    home = at_home(course, course.net)
    for kind in kinds:
        for budget in (10,) if kind == "wp09" else budgets:
            for name in names:
                cell = dict(level=LEVELS[name].level, name=name, kind=kind, budget=budget)
                try:
                    k, plays = rehearse(course, name, kind, budget) if rehearsal else (USUAL, [])
                    for j, s in enumerate(supports(course, reader, targets_, kind, budget, LEVELS[name].lives)):
                        (net, record), = adapt(course, name, s, (k,)).values()
                        mark = f"{kind}{budget}/{name}/{j}"
                        rows.update({(u, mark): r for u, r in forecasts(course, net, s).items()})
                        cells.append(dict(cell, mark=mark, query=s.query, cutoff=s.cutoff, lost=s.lost, record=record, rehearsal=plays, home=dict(before=home, after=at_home(course, net))))
                except Unsupported as e:
                    cells.append(dict(cell, unsupported=str(e)))
                log(f"{kind} {budget} {name}: {'; '.join(c.get('unsupported', 'done') for c in cells[-1:])}")
    if not all(same(v, source[n]) for n, v in course.net.state_dict().items()):
        raise AssertionError("an adaptation has changed the source network")
    return rows, cells


def table(rows, cells, labels):
    """{mark: {tool: {before, after, eligible_lost}}}: scores of the frozen source and of the adapted network on the same forecasts, and the share
    of the eligible forecasts of the tool that the support has used up."""
    out, plain = {}, {}
    for c in cells:
        if "mark" in c:
            got = judged({u: rows[u, c["mark"]] for u in c["query"]}, labels)
            if c["name"] == "zero":
                plain[c["kind"], c["budget"], c["mark"].rsplit("/", 1)[1]] = got
            for u in c["query"]:
                r = got.get(u)                                                # None: the support has used up every forecast that counts
                eligible = [e for e in c["lost"][u]["events"] if e in labels.eligible]
                left = [e for e in rows[u, c["mark"]]["events"] if e in labels.eligible]
                out.setdefault(c["mark"], {})[u] = dict(after=r, before=plain.get((c["kind"], c["budget"], c["mark"].rsplit("/", 1)[1]), {}).get(u),
                                                        eligible_lost=1 - len(left) / len(eligible) if eligible else 0.0)
    return out


def run(one, root=None, budgets=BUDGETS, log=print):
    from v3 import device
    from v3.evaluation.compare import exposed
    from v3.training import keys, tasks
    from v21.evaluation import records as files
    from v21.training import roles

    root = tasks.home() if root is None else root
    out = tasks.folder(one, root)
    if (out / "adaptation.json").exists():
        return out
    course, names, out = deployment.finished(one, root)
    exposed(f"adaptation of {one['arm']} s{one['seed']} f{one['fold']} {one['role']}: wear readings of up to {max(budgets)} passes and endpoints of support tools among {len(names)} inner validation tools")
    labels = roles.outcomes(names)
    reader = Reader(labels)
    rows, cells = compare(course, names, reader, budgets=budgets, log=log)
    path = out / "adaptation.npz"
    path.unlink(missing_ok=True)                                              # left by a job that ended between the two files
    sha = files.write(path, dict(one, code=keys.code(), what="forecasts after adaptation", cells=cells), rows)
    exposed(f"scores of the adaptations of {one['arm']} s{one['seed']} f{one['fold']} {one['role']}")
    got = dict(one, code=keys.code(), device=device.name(), sha256=sha, cells=cells, scores=table(rows, cells, labels), labels_given=reader.given)
    side = out / "adaptation.tmp"
    side.write_text(json.dumps(got, default=float), encoding="utf8")
    os.replace(side, out / "adaptation.json")
    return out


def main():
    from v3 import device
    from v3.training import tasks

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("arms", nargs="+")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--folds", type=int, nargs="+", default=list(range(10)))
    p.add_argument("--rotations", type=int, default=4, choices=(4, 9))
    p.add_argument("--only", type=int, nargs="+")
    p.add_argument("--element", action="store_true", help="the fold is the number of this array element")
    p.add_argument("--part", type=int, nargs=2, default=(0, 1), help="every n-th run, for many processes")
    a = p.parse_args()
    folds = [int(os.environ["SLURM_ARRAY_TASK_ID"])] if a.element else a.folds
    device.use()
    every = [tasks.run_of(arm, s, f, f"inner{k}", a.rotations) for arm in a.arms for s in a.seeds for f in folds for k in a.only or range(a.rotations)]
    for one in every[a.part[0]::a.part[1]]:
        print(run(one), flush=True)


if __name__ == "__main__":
    main()
