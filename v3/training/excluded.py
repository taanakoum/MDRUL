"""Stages that learn from forecasts of a tool by networks that never saw it (V3 handbook 10, "No stacking leakage"; stages P7c, P8a, P9c).

For every fit tool i the whole recipe is run again on the other fit tools, for lengths fixed in advance, and that network forecasts i. Such a
teacher needs teachers of its own for its router; they are again named by their tools, so {a, b} left out by one and by the other is one
network. Where too few tools remain the router inside a teacher keeps its equal weights, which the record says. The forecasts are made and
kept before the outcomes of i are joined, and no teacher ever holds an outcome of the tool it judges."""
import itertools

import numpy as np
import torch
from torch.nn import functional as F

from v3 import device
from v3.dynamics import structural
from v3.fusion.utility import PAIRS, interactions, over_opportunities
from v3.objectives import forecast
from v3.training import loop
from v3.training.keys import digest
from v21.data.streams import take
from v21.objectives import supervised as loss
from v21.training import targets
from v21.training.crossfit import without_force
from v21.training.replays import monitor_views
from v21.training.usefulness import independent, shapley

KEEPS = list(itertools.product((True, False), repeat=3))
FEWEST = 4       # a teacher learns from at least this many tools: the physical forecast of each of them needs three others
REPLAYS = 6      # altered views of every excluded tool, besides the undamaged one
CHUNK = 3, 14    # streams per pass, on a processor and on a card


def views(role, u):
    return [role.item(u).spec, *(role.altered(u, k).spec for k in range(min(REPLAYS, role.size)))]


def outcomes(items, tool, labels, length):
    """Outcomes of one tool for finished forecasts."""
    return dict(records=[labels.tails[tool]] * len(items), y=targets.stack([targets.outcome(tool, i.stream, None, labels) for i in items], length))


def rows_of(course, u, until, make, name, specs, judge=None):
    """Rows {field: [Q, ...]} of tool u, from the teacher without u (or from `judge`, a course that never learned from u). Written once."""
    key = None
    if judge is None:
        judge = course.without((u,), until)
    if u in judge.role.fit:
        raise AssertionError("a network may not judge a tool it learned from")
    key = digest(dict(rows=name, teacher=judge.keys[until], stage=until, tool=u, views=[repr(s) for s in specs], settings=repr(course.settings), inputs=course.how.value_inputs, device=device.tag()))
    if course.disk.has(key):
        return course.disk.load(key)["rows"]
    parts, chunk = [], device.batch(*CHUNK)
    for lo in range(0, len(specs), chunk):
        items = [judge.item(u, s) for s in specs[lo: lo + chunk]]
        if judge is not course and any(i.record is not None for i in items):
            raise AssertionError("a teacher holds an outcome of the tool it judges")
        with torch.no_grad():
            r = make(judge, items, lambda n, items: outcomes(items, u, course.role.labels, n), course)
        r["stream"] = r["stream"] + lo
        parts.append(r)
    rows = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
    course.disk.save(key, dict(rows=rows, tool=u, fit=judge.role.fit, stage=until, teacher=judge.keys[until]))
    return rows


def share(stream, on):
    """Weights [Q, ...] under which each tool counts once: half its undamaged stream, half its altered ones."""
    w, natural = torch.zeros(on.shape, dtype=torch.float64), (stream == 0).view(-1, *[1] * (on.ndim - 1)).expand_as(on)
    for part in (natural, ~natural):
        hit = on & part
        w = w + torch.where(hit, 0.5 / hit.sum(0).clamp_min(1), 0.0)
    return w


def gather(rows):
    """One table from {tool: rows}, with the tool's place as `unit`."""
    first = next(iter(rows.values()))
    out = {k: torch.cat([r[k] for r in rows.values()]) for k in first}
    return dict(out, unit=torch.cat([torch.full((len(r["stream"]),), i) for i, r in enumerate(rows.values())]))


def supported(course):
    """Can this course have teachers? Teachers themselves may be told to go without (`teacher_router` uniform)."""
    return len(course.role.fit) - 1 >= FEWEST and not (course.inner and course.how.teacher_router == "uniform")


def weighs(course):
    """Has this arm branch weights that are learned? Asked of a course or of its facts alone."""
    return course.settings.branch_routing != "equal" and len(structural.answering(course)) > 1


UNTIL = dict(P7c="P7b", P8a="P7c", P9c="P9b")  # how far a teacher is trained before it judges


def needs(course, stage):
    """The last stage of the teachers this stage learns from, one teacher per fit tool, or None. Asked of a course or of its facts alone."""
    if stage not in UNTIL or not supported(course):
        return None
    wanted = course.settings.utility != "none" if stage == "P8a" else weighs(course) and not course.held
    return UNTIL[stage] if wanted else None


# ---- weights of the branches (P7c, P9c) --------------------------------------------------------------------------------------
def branch_rows(judge, items, join, course):
    """What the router reads at every forecast, and the log score that every branch would have earned."""
    x = judge.batch(items)
    x.pop("y", None)
    on = x["b"]["valid"] & x["b"]["query"]
    o = judge.net(x["b"])
    laws = judge.laws(o, x, on, router=False)
    if judge.structural:
        laws.update(structural.branch(judge, o, on))
    q = judge.routing_inputs(laws, o, x, on)
    x.update(join(on.shape[1], x["items"]))                          # the forecasts are finished
    scores = []
    for which in "PNS":
        law = laws.get(which)
        if law is None:
            scores.append((None, torch.full((int(on.sum()),), -torch.inf, dtype=torch.float64), None))
        elif laws["part"] is None:
            value, known = judge.nll(laws, x, on, which)
            scores.append((torch.full_like(value, -torch.inf), -value, known))
        else:
            scores.append(forecast.sides(laws["part"], law, x["b"]["time"][on], *forecast.ends(x["records"], on)))
    behind, known = scores[1][0], scores[1][2]
    ahead = torch.stack([s[1] for s in scores], -1)
    ahead = torch.where(q["use"], ahead, -torch.inf)                  # a branch without a path left to speak earns nothing
    return dict(q, x=laws["x"], behind=behind, ahead=ahead, known=known & ahead.isfinite().any(-1), stream=on.nonzero()[:, 0])


def routed(d, log_weight):
    """[Q] minus the log score of the mixture."""
    some = d["known"]
    inner = torch.where(d["ahead"].isfinite() & log_weight.isfinite(), d["ahead"], 0.0) + torch.where(log_weight.isfinite(), log_weight, 0.0)
    inner = torch.where(d["ahead"].isfinite() & log_weight.isfinite(), inner, -torch.inf)
    total = forecast.either(d["behind"], torch.logsumexp(torch.where(some[:, None], inner, 0.0), -1))
    return torch.where(some, -total, 0.0)


def constant(d, w, steps=500):
    """The best fixed weights of the branches: the likelihood is concave in them, and every step of this fixed-point rule raises it."""
    on = d["known"] & (w > 0)
    use = (d["use"][on] & d["ahead"][on].isfinite()).any(0)
    p = use.double() / use.sum()
    for _ in range(steps):
        part = torch.where(use, p.clamp_min(1e-300).log() + d["ahead"][on], -torch.inf)
        r = (part - forecast.either(d["behind"][on], torch.logsumexp(part, -1))[:, None]).exp()
        p = (w[on, None] * r).sum(0)
        p = p / p.sum()
    return p


def fit_router(course, name):
    """P7c: weights of the branches, learned from forecasts of tools that were left out. P9c: once more after joint training."""
    net, how, until = course.net, course.how, UNTIL[name]
    if not weighs(course) or course.fixed("router."):
        course.report[name] = dict(stage=name, skipped="nothing to weigh")
        return
    if course.held:                                                    # latent router: the trunk itself never saw these tools
        rows = {u: rows_of(course, u, until, branch_rows, "branches", [course.item(u).spec, *(course.altered(u, k).spec for k in range(REPLAYS))], judge=course) for u in course.held}
    elif needs(course, name):
        rows = {u: rows_of(course, u, until, branch_rows, "branches", views(course.role, u)) for u in course.role.fit}
    else:
        course.report[name] = dict(stage=name, skipped="equal weights: too few tools for teachers, or not asked for")
        return
    d, watch = gather(rows), None
    weight = lambda t: torch.cat([share(t["stream"][t["unit"] == k], t["known"][t["unit"] == k]) for k in t["unit"].unique()])  # noqa: E731
    w = weight(d)
    if course.monitor and course.epochs is None:
        watch = gather({u: rows_of(course, u, until, branch_rows, "branches", monitor_views(), judge=course) for u in course.monitor})
        v = weight(watch)

    def log_weight(t, some=slice(None)):
        return net.router(t["invariant"][some], t["quality"][some], t["summaries"][some], t["use"][some], latent=t["x"][some])
    count, per = len(rows), -(-len(rows) // 2)

    def step(update, _):
        e, i = divmod(update, per)
        pair = torch.from_numpy(np.random.default_rng([course.seed, 57, e]).permutation(count)[2 * i: 2 * i + 2])
        some = torch.isin(d["unit"], pair) & d["known"]
        part = {k: t[some] for k, t in d.items()}
        return (w[some] * routed(part, log_weight(part))).sum() / len(pair), {}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7000 + course.seed + (1 if name == "P9c" else 0))
        fixed = None if course.epochs is None else dict(how.ceilings).get(name, course.epochs[name])
        out = loop.run(name, net, {n: 1e-4 for n, _ in net.named_parameters() if n.startswith("router.")}, step, per, how.ceiling(name),
                       None if watch is None else lambda: float((v * routed(watch, log_weight(watch))).sum() / len(course.monitor)), epochs=fixed, start=True, log=course.log)
    best = constant(d, w)
    fixed = dict(constant=best.log(), equal=torch.log_softmax(torch.where(d["use"].any(0), 0.0, -torch.inf).double(), -1),
                 physical=torch.tensor([0.0, -torch.inf, -torch.inf], dtype=torch.float64), neural=torch.tensor([-torch.inf, 0.0, -torch.inf], dtype=torch.float64))
    with torch.no_grad():
        for side, t, s, n in (("fit", d, w, count), ("watched", watch, None if watch is None else v, len(course.monitor))):
            if t is not None:
                out[side] = dict(gate=float((s * routed(t, log_weight(t))).sum() / n), **{k: float((s * routed(t, p.expand(len(s), 3))).sum() / n) for k, p in fixed.items()},
                                 mean_weight=(s[:, None] * log_weight(t).exp()).sum(0).div(s.sum()).tolist())
    out.update(constant=best.tolist(), rows=len(w), excluded=sorted(rows))
    course.report[name] = out


# ---- usefulness of a source (P8a) ----------------------------------------------------------------------------------------------
def numbers(judge, o, x, laws, on):
    """[S, L, 4] what the audited value network reads beside the evidence: rate and its spread at the last forecast, distance of the two
    physical forecasts, and the 300 s risk the last forecast gives now."""
    b, base, net = x["b"], x["base"], judge.net
    st, at = o["state"], b["last_query"]
    w = o["node"].to(st["rate"].dtype)
    mean = (w * st["rate"]).sum(-1)
    sd = (w * (st["rate"] - mean[..., None]).square()).sum(-1).clamp_min(1e-12).sqrt()
    place = torch.where(on, (on.flatten().cumsum(0) - 1).view(on.shape), -1)
    old, gap = take(place, at), b["time"] - take(b["time"], at)
    law = laws["mix"][old.clamp_min(0)]
    alive = law.sf(gap[..., None])[..., 0]
    later = 1 - law.sf((gap + 300)[..., None])[..., 0] / alive.clamp_min(1e-12)
    from v3.distributions.law import Lognormal, Mixture

    age = Mixture(torch.zeros((*at.shape, 1), dtype=torch.float64), Lognormal(base["age_mu"][..., None], base["age_sd"][..., None]))
    first = 1 - age.sf((b["time"] + 300)[..., None])[..., 0] / age.sf(b["time"][..., None])[..., 0].clamp_min(1e-12)
    risk = torch.where((at >= 0) & (alive > 1e-6), later, first).clamp(0, 1)
    return torch.stack((take(mean, at).double() / net.facts["rate"], take(sd, at).double() / net.facts["rate"], (base["log_a"] - base["log_age"]).abs(), risk), -1).float()


def value_rows(judge, items, join, course):
    """Per forecast: what the usefulness networks read, and what each source gained on this and on the next two scheduled forecasts."""
    net, hops = judge.net, 2 if course.settings.opportunities > 1 else 0
    x = judge.batch(items)
    x.pop("y", None)
    b, base = x["b"], x["base"]
    on = b["valid"] & b["query"]
    o = net(b, keep_tasks=True)
    own = judge.laws(o, x, on)
    bank, made = net.alternatives(b, o["encoded"]), {}
    for keep in KEEPS:
        if all(keep):
            r, laws, held = None, own, base
        else:
            r, held = net.branch(b, o, keep, bank=bank), base if keep[0] else without_force(base)
            laws = judge.laws(dict(r, who=o["who"]), dict(x, base=held), on)
        made[keep] = [(on, torch.arange(on.shape[1]).expand(on.shape), x, laws)]
        later = net.follow(b, o, r if r is not None else dict(o, bank=bank), keep, hops) if hops else ()
        for here, row in later:
            on2 = on & (here >= 0)
            y = dict(x, b=dict(b, time=take(b["time"], here), gap=take(b["gap"], here)), base={k: take(v, here) for k, v in base.items()})
            made[keep].append((on2, here, y, judge.laws(dict(row, who=o["who"]), y, on2) if on2.any() else None))
    joined = join(on.shape[1], x["items"])                              # every forecast is finished
    cost = {}
    for keep, forecasts in made.items():
        for h, (on2, here, y, laws) in enumerate(forecasts):
            full = torch.full(on.shape, torch.nan, dtype=torch.float64)
            if laws is not None:
                y = dict(y, records=joined["records"], y={k: take(v, here) if h else v for k, v in joined["y"].items()})
                y["b"] = dict(y["b"], valid=on2, query=on2)
                value, known = judge.nll(laws, y, on2, "mix")
                full = full.index_put((on2,), torch.where(known, value, torch.nan))
            cost[keep, h] = full
    now = {k: cost[k, 0] for k in KEEPS}
    new = independent(b, o["encoded"]) & now[KEEPS[0]].isfinite()[..., None]
    v = {tuple(m for m in range(3) if k[m]): now[(False,) * 3] - now[k] for k in KEEPS}
    pair = torch.stack([interactions(v)[p] for p in PAIRS], -1)
    both = torch.stack([new[..., m] & new[..., n] for m, n in PAIRS], -1)
    gain = shapley(now)
    if hops:
        exists = torch.stack([cost[KEEPS[0], h].isfinite() for h in range(3)], -1)
        mean = {k: over_opportunities(torch.stack([cost[k, h] for h in range(3)], -1), exists) for k in KEEPS}
        later = shapley(mean)
    else:
        later = torch.full_like(gain, torch.nan)
    who, evidence = o, torch.cat((o["read"]["evidence"], numbers(judge, o, x, own, on)[..., None, :].expand(*on.shape, 3, 4)), -1)
    if course.how.value_inputs == "student":                             # targets from the teacher, inputs from the network that will use them
        z = course.batch([course.item(i.tool, i.spec) for i in items])
        who = course.net(z["b"], keep_tasks=True)
    return dict(context=who["b_context"][on], memory=who["b_faded"][on], v=who["source_v"][on], there=who["source_on"][on], quality=who["source_quality"][on],
                evidence=evidence[on], gain=gain[on], later=later[on], pair=pair[on], new=new[on], both=both[on], stream=on.nonzero()[:, 0])


def fit_usefulness(course):
    """L_value + L_U + 0.2 Huber(I) + 0.25 L_U3 on gains measured by networks that never saw the tool."""
    net, u, how = course.net, course.net.utility, course.how
    if u is None:
        course.report["P8a"] = dict(stage="P8a", skipped="no usefulness network in this arm")
        return
    if not needs(course, "P8a"):
        course.report["P8a"] = dict(stage="P8a", skipped="too few tools for teachers")
        return
    fit = gather({t: rows_of(course, t, UNTIL["P8a"], value_rows, "usefulness", views(course.role, t)) for t in course.role.fit})
    tables = dict(fit=fit)
    if course.monitor and course.epochs is None:
        tables["monitor"] = gather({t: rows_of(course, t, UNTIL["P8a"], value_rows, "usefulness", monitor_views(), judge=course) for t in course.monitor})
    gains = fit["gain"][fit["new"]]
    limits = torch.quantile(gains, torch.tensor([0.01, 0.99], dtype=torch.float64)) if how.clip else torch.tensor([-torch.inf, torch.inf], dtype=torch.float64)
    scale = max(0.01, 1.4826 * float((gains - gains.median()).abs().median()))
    net.ref.gates.value_scale.fill_(scale)
    for t in tables.values():
        each = [t["unit"] == k for k in t["unit"].unique()]
        three = t["new"] & t["later"].isfinite()
        t.update({f"w_{k}": torch.cat([share(t["stream"][e], on[e]) for e in each]) for k, on in (("new", t["new"]), ("both", t["both"]), ("three", three))}, count=len(each))

    def terms(t, some):
        """Mean over the sources of the weighted mean over their rows."""
        s = {k: v[some] for k, v in t.items() if torch.is_tensor(v)}
        x = u.inputs(s["context"], s["memory"], s["v"], s["there"], s["quality"])
        point = torch.cat([f(s["evidence"][:, m]) for m, f in enumerate(net.ref.gates.value)], -1).double()
        d = s["gain"].clamp(*limits)

        def mean(value, w):
            parts = [(w[:, m] * torch.where(w[:, m] > 0, value[:, m], 0.0)).sum() / w[:, m].sum() for m in range(3) if w[:, m].sum() > 0]
            return torch.stack(parts).mean() if parts else None
        raw = u(x)
        out = dict(value=mean(loss.huber((point - d) / scale), s["w_new"]), useful=mean(u.loss(raw, d / scale), s["w_new"]))
        if course.settings.interactions:
            out["interaction"] = mean(F.huber_loss(u.interaction(s["v"]).double(), s["pair"].nan_to_num(0.0) / scale, reduction="none"), s["w_both"])
        if u.later is not None:
            out["three"] = mean(u.loss(u(x, later=True), s["later"].nan_to_num(0.0).clamp(*limits) / scale), s["w_three"])
        yes = (s["gain"] > 0).double()
        with torch.no_grad():
            out["sign"] = mean((u.parts(raw)[2] - yes).square(), s["w_new"])
        return out
    count, per = fit["count"], -(-fit["count"] // 2)
    parts = dict(value=1.0, useful=1.0, interaction=0.2, three=0.25)

    def step(update, _):
        e, i = divmod(update, per)
        pair = torch.from_numpy(np.random.default_rng([course.seed, 51, e]).permutation(count)[2 * i: 2 * i + 2])
        return loss.total(terms(fit, torch.isin(fit["unit"], pair)), parts)

    def monitor():
        t = terms(tables["monitor"], slice(None))
        return float(t["useful"]), {k: float(v) for k, v in t.items() if v is not None}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(9000 + course.seed)
        fixed = None if course.epochs is None else dict(how.ceilings).get("P8a", course.epochs["P8a"])
        out = loop.run("P8a", net, {n: 3e-4 for n, _ in net.named_parameters() if n.startswith(("utility.", "ref.gates.value.")) and not course.fixed(n)}, step, per, how.ceiling("P8a"),
                       monitor if "monitor" in tables else None, epochs=fixed, log=course.log)
    with torch.no_grad():
        for side, t in tables.items():
            out[dict(fit="fit", monitor="watched")[side]] = assess(u, net, t, scale)
    out.update(scale=scale, limits=limits.tolist(), excluded=list(course.role.fit))
    course.report["P8a"] = out


def assess(u, net, t, scale):
    """Per source: how many rows, the mean gain, errors of the predicted gain and of predicting none, and how well its sign is known."""
    a, _, p = u.parts(u(u.inputs(t["context"], t["memory"], t["v"], t["there"], t["quality"])))
    out = []
    for m, name in enumerate(("force", "photo", "chip")):
        w, d = t["w_new"][:, m], t["gain"][:, m]
        if not w.sum() > 0:
            out.append(dict(source=name, rows=0))
            continue
        mean = lambda v: float((w * torch.where(w > 0, v, 0.0)).sum() / w.sum())  # noqa: E731,B023
        yes = (d > 0).double()
        out.append(dict(source=name, rows=int((w > 0).sum()), gain=mean(d), error=mean((scale * a[:, m] - d).abs()), error_of_zero=mean(d.abs()),
                        brier=mean((p[:, m] - yes).square()), brier_of_share=mean((yes - mean(yes)).square()), useful=mean(yes), predicted=mean(p[:, m])))
    return out
