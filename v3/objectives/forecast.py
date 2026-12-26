"""Losses of the V3 stages on whole laws (V3 handbook 9.7 and 10). Rows are the chosen events [Q]; every term averages over the events
of a stream first and over streams by weight afterwards, as in V2.1 (`supervised.reduce`). A term without support is None."""
import math

import numpy as np
import torch

from objectives.survival import EXACT, INTERVAL
from v3.dynamics import filtering
from v3.models import routing
from v21.data.streams import take
from v21.models import joint_filter
from v21.objectives.supervised import BINS_S, GRID_S, RISK_S, distance, reduce, trapezoid  # noqa: F401

DEADLINES_S = (100.0, 300.0, 600.0)


def spread(value, on):
    """[Q, ...] -> [S, L, ...], zero elsewhere."""
    return value.new_zeros((*on.shape, *value.shape[1:])).index_put((on,), value)


def ends(records, on):
    """What is known about the endpoint time of every row: it lies in (lower, upper]; both are equal for an exact time and upper is
    infinite for a tool that was still sound at its last reading. records: one (kind, exact, lower, upper) per stream."""
    s = on.nonzero()[:, 0]
    lower = torch.tensor([r[1] if r[0] == EXACT else r[2] for r in records], dtype=torch.float64)
    upper = torch.tensor([r[1] if r[0] == EXACT else r[3] if r[0] == INTERVAL else math.inf for r in records], dtype=torch.float64)
    return lower[s], upper[s]


NODES, WEIGHTS = (torch.from_numpy(v) for v in np.polynomial.legendre.leggauss(64))
FAR = 30.0  # |logit| beyond which the closed form of the tail is used


def beta_mass(x0, x1, a, b):
    """Integral of the beta density from x0 to x1, differentiable in the shapes (integrated over logit x, 8 x 64 nodes)."""
    logit = lambda x: torch.log(x.clamp(1e-300, 1)) - torch.log1p(-x.clamp(0, 1 - 1e-16))  # noqa: E731
    norm = torch.lgamma(a + b) - torch.lgamma(a) - torch.lgamma(b)
    lo, hi = torch.where(x0 > 0, logit(x0), -1e6), torch.where(x1 < 1, logit(x1), 1e6)  # an infinite logit would make 0 * inf in the gradient
    edge = torch.linspace(0, 1, 9, dtype=torch.float64)
    l, h = lo.clamp(-FAR, FAR), hi.clamp(-FAR, FAR)
    at = l[..., None] + (h - l)[..., None] * edge
    mid, half = (at[..., 1:] + at[..., :-1]) / 2, (at[..., 1:] - at[..., :-1]) / 2
    y = mid[..., None] + half[..., None] * NODES
    f = torch.exp(-a[..., None, None] * torch.nn.functional.softplus(-y) - b[..., None, None] * torch.nn.functional.softplus(y) + norm[..., None, None])
    inside = (f * WEIGHTS).sum(-1).mul(half).sum(-1)
    left = (torch.exp(a * hi.clamp_max(-FAR)) - torch.exp(a * lo.clamp_max(-FAR))) / a      # x^a / a near zero
    right = (torch.exp(-b * lo.clamp_min(FAR)) - torch.exp(-b * hi.clamp_min(FAR))) / b     # (1 - x)^b / b near one
    return inside + torch.exp(norm) * (left + right)


def sides(part, law, now, lower, upper):
    """log density of the absolute endpoint, or log probability of the interval (lower, upper], split into what lies behind `now` and what
    lies ahead of it (minus infinity where nothing does), and which rows say something. The positive law only enters the second."""
    exact, whole, none = lower == upper, ~upper.isfinite(), torch.full_like(now, -math.inf)
    passed, late = exact & (upper <= now), lower >= now
    e = now.clamp_min(1e-9)
    point = -routing.absolute_nll(part, law, torch.where(exact, lower, now + 1.0), now)
    ahead, behind = torch.where(exact & ~passed, point, none), torch.where(passed, point, none)
    if not exact.all():
        gap = (lower - now).clamp_min(0)
        beyond = part["log_not"] + law.log_sf(gap[..., None])[..., 0]
        band = part["log_not"] + law.log_interval(gap.clamp_min(1e-9)[..., None], torch.where(whole, 2e9, upper - now).clamp_min(2e-9)[..., None])[..., 0]
        until = part["log_not"] + torch.where(whole, 0.0, law.log_cdf(torch.where(whole, 1.0, upper - now).clamp_min(1e-9)[..., None])[..., 0])
        future = torch.where(late & whole, beyond, torch.where(late, band, torch.where(upper > now, until, none)))
        past = part["log_pi"] + beta_mass((lower / e).clamp(0, 1), (upper / e).clamp(0, 1), part["alpha"], part["beta"]).clamp_min(1e-300).log()
        ahead, behind = torch.where(exact, ahead, future), torch.where(exact, behind, torch.where(late, none, past))
    return behind, ahead, exact | (lower > 0) | upper.isfinite()


def either(a, b):
    """log(exp a + exp b) with a finite gradient where one of them, or neither, is possible."""
    top = torch.maximum(a, b)
    there = top.isfinite()
    low = torch.minimum(a, b)
    both = there & low.isfinite()
    return torch.where(both, top + torch.log1p(torch.exp(torch.where(both, low - top, -1.0))), top)


def endpoint_nll(part, law, now, lower, upper):
    """Minus the log score of the absolute endpoint, both sides added where an interval spans now, and which rows say something."""
    behind, ahead, known = sides(part, law, now, lower, upper)
    return torch.where(known, -either(behind, ahead), 0.0), known


def early(part, law, now, lower, upper, horizons=RISK_S):
    """Cross-entropy of P(endpoint <= now + h) at 100, 300, 600 s from the same law. [Q, H] values and which are known."""
    h = torch.tensor(horizons, dtype=torch.float64)
    yes = (upper - now)[:, None] <= h
    no = torch.where((lower == upper)[:, None], ~yes, (lower - now)[:, None] >= h)
    grid = h.expand(len(now), len(h))
    log_ahead = torch.log_softmax(torch.stack((part["log_not"], part["log_pi"]), -1), -1)
    log_f = torch.logsumexp(torch.stack((log_ahead[:, 1:].expand(-1, len(h)), log_ahead[:, :1] + law.log_cdf(grid)), -1), -1)
    log_s = log_ahead[:, :1] + law.log_sf(grid)
    return -torch.where(yes, log_f, torch.where(no, log_s, 0.0)).clamp_min(-60), yes | no


def early_loss(value, known, on, weight):
    rows = [reduce(spread(value[:, j], on), spread(known[:, j], on), weight) for j in range(value.shape[1])]
    rows = [r for r in rows if r is not None]
    return sum(rows) / len(rows) if rows else None


def positive_nll(law, y, on):
    """Observed-data score of the positive remaining life for the original control, [Q]."""
    return law.nll(y["kind"][on], y["exact"][on], y["lower"][on], y["upper"][on])


def ahead(part, law, now, deadline):
    """P(T <= D) at absolute deadlines that lie ahead of now, differentiable everywhere. deadline [Q, H]."""
    return part["log_pi"].exp()[:, None] + part["log_not"].exp()[:, None] * law.cdf((deadline - now[:, None]).clamp_min(1e-9))


def consecutive(part, law, b, on, gamma, scale):
    """Differences F_new(u) - F_old(u) at the deadlines 100, 300 and 600 s after the previous forecast, with the four numbers known
    then: one, F_old(u), log(1 + E / 100) and the entropy of the state, the last two standardized on the fit tools.

    gamma [S, L, 4]; scale: ((mean, sd), (mean, sd)). Returns d, basis [S, L, H, 4], valid [S, L, H]. No gradient in the old forecast."""
    t, at = b["time"], b["last_query"]
    u = torch.tensor(DEADLINES_S, dtype=torch.float64)
    q = t[on]
    here = spread(ahead(part, law, q, take(t, at)[on][:, None] + u), on)          # now, at the deadlines of the previous forecast
    there = spread(ahead(part, law, q, q[:, None] + u), on).detach()              # each forecast at its own deadlines
    old = take(there, at)
    valid = (on & (at >= 0) & take(on.long(), at).bool())[..., None] & (take(t, at)[..., None] + u > t[..., None])
    entropy = -(gamma * gamma.clamp_min(1e-300).log()).sum(-1)
    late = (torch.log1p(take(t, at) / 100) - scale[0][0]) / scale[0][1]
    mixed = (take(entropy, at) - scale[1][0]) / scale[1][1]
    basis = torch.stack((torch.ones_like(old), old, late[..., None].expand_as(old), mixed[..., None].expand_as(old)), -1).detach()
    return here - old, basis, valid


def moments(d, basis, valid, unit):
    """L_mom: squared norm of the mean over tools of the mean of basis times difference, averaged over deadlines."""
    out = []
    for h in range(d.shape[-1]):
        rows = [(d[unit == u][..., h][valid[unit == u][..., h]][:, None] * basis[unit == u][..., h, :][valid[unit == u][..., h]]).mean(0)
                for u in unit.unique() if valid[unit == u][..., h].any()]
        if len(rows) > 1:
            out.append(torch.stack(rows).mean(0).square().sum())
    return torch.stack(out).mean() if out else None


def withheld(full, empty, info, on, at, weight):
    """The zero-gap term of L_rev: the same cutoff with and without what just arrived. full, empty: laws of the same rows."""
    r = torch.tensor(GRID_S, dtype=torch.float64).expand(len(info), len(GRID_S))
    value = (1 - info.detach()).square() * distance(full.sf(r), empty.sf(r).detach())
    return reduce(spread(value, on), on & (at >= 0), weight)


def masses(law):
    """[Q, 6] probabilities of the six bands of L_rob."""
    s = law.sf(torch.tensor(BINS_S, dtype=torch.float64).expand(*law.shape, len(BINS_S)))
    s = torch.cat((torch.ones_like(s[..., :1]), s, torch.zeros_like(s[..., :1])), -1)
    p = (s[..., :-1] - s[..., 1:]).clamp_min(1e-8)
    return p / p.sum(-1, keepdim=True)


def same_forecast(clean, altered):
    """KL per row of an altered wording from the undamaged forecast, which is a fixed target."""
    p, q = masses(clean).detach(), masses(altered)
    return (p * (p / q).log()).sum(-1)


# ---- the state model on fixed memories -------------------------------------------------------------------------------
def endpoint_tail(log_w, generator, end):
    """log density (or probability) of what followed the last event of every training stream. log_w [S, D, 8] with no mass at the
    endpoint, generator [S, D, 8, 8] at the last event."""
    return joint_filter.tail(log_w[..., :-1].exp(), generator[..., :-1, :-1], end["kind"], end["gap"], end["lower"], end["upper"])


def filtered(net, b, z, now, memory, who, start):
    """The sequence likelihood of the learned dynamics while memories, context and expected wear are held at stored values.

    Fit streams end before the endpoint, which is verified afterwards, so training conditions on survival and keeps its probability in
    the score (handbook 7). memory: slow (after the last news), faded (before this event), context, common, gamma, all as they stood
    before each event; after_...: the same after the last one. who: one row per stream; start: its log mass [S, D, 8]. Returns the log evidence of every event [S, L], the last log mass and the generators [S, L, D, 8, 8]."""
    from v3.dynamics.neural_generator import build, kernel, rates

    s, r = net.settings, net.ref
    n, length = b["valid"].shape
    speed, shift = who["speed"].expand(-1, length, -1), who["shift"]
    g = net.adjust(memory["slow"], memory["context"], memory["common"] / net.facts["wear_sd"], speed, memory["gamma"])
    q = build(rates(r.generator.alpha, r.generator.beta, r.governed(b["regime"])[0], speed, g + shift), tuple(r.design.phases),
              net.adjust.skip if s.generator == "skip" else None)
    moving = b["valid"] & (b["gap"] > 0)
    k = torch.eye(q.shape[-1], dtype=torch.float64).expand(q.shape).clone()
    if moving.any():
        k = k.index_put((moving,), kernel(q[moving], b["gap"][moving][:, None].expand(-1, q.shape[-3])))
    like = net.emission(r.emission, z, now["pattern"], now["quality"], memory["faded"], memory["context"])
    like = filtering.phases_of(torch.where(now["any"][..., None], like, 0.0), r.generator.state)
    log_w, rows = start, []
    for i in range(length):
        prior, survive = filtering.predict(log_w, k[:, i], survived=True)
        after, evidence = filtering.assimilate(prior, like[:, i])
        on = b["valid"][:, i]
        log_w = torch.where(on[:, None, None], after, log_w)
        rows.append(torch.where(on, survive + evidence, 0.0))
    # what follows the last event is governed by the memory that this event left
    at = torch.arange(n), b["valid"].sum(1) - 1
    g_after = net.adjust(memory["after_slow"], memory["after_context"], memory["after_common"] / net.facts["wear_sd"], who["speed"], memory["after_gamma"])
    tail = build(rates(r.generator.alpha, r.generator.beta, r.governed(b["regime"])[0][at][:, None], who["speed"], g_after + shift), tuple(r.design.phases),
                 net.adjust.skip if s.generator == "skip" else None)[:, 0]
    return torch.stack(rows, 1), log_w, dict(generator=q, adjust=g, tail=tail)


def sequence(net, b, evidence, last, extra, end, n_fit, only=None):
    """L5 with the learned dynamics: length-normalized likelihood and endpoint, the weak priors of V2.1, 0.001 of the mean squared rate
    adjustment and 0.001 of the mean squared log scale of the couplings."""
    n = b["valid"].sum(1)
    each = -(evidence.sum(1) / n + endpoint_tail(last, extra["tail"], end))
    data = each.mean() if only is None else each[only].mean() if only.any() else None
    if data is None:
        return None, {}
    e, r = net.ref.emission, net.ref
    prior = 0.01 * e.offset.square().mean() * e.offset.requires_grad + 0.001 * e.nu().square().mean() + r.grid.penalty() / n_fit
    size = 0.001 * extra["adjust"].square().mean()
    stretch = 0.001 * net.emission.last_scale.square().mean() if net.emission.coupled else 0.0
    return data + prior + size + stretch, dict(sequence=float(data.detach()), adjust=float(size.detach()), each=each.detach())


def importance_bound(log_ratio, evidence, tails, count):
    """L_IW of one prefix per tool: -log mean(prior p(z | u) / proposal), divided by its number of observations. All [S, N]."""
    total = torch.logsumexp(log_ratio + evidence + tails, -1) - math.log(log_ratio.shape[-1])
    return -(total / count.clamp_min(1)).mean()


def entropy_scale(times, entropies):
    """((mean, sd), (mean, sd)) of log(1 + E / 100) and of the state entropy, equal weight per fit tool."""
    out = []
    for rows in (times, entropies):
        mean = torch.stack([v.mean() for v in rows]).mean()
        out.append((float(mean), float(torch.stack([(v - mean).square().mean() for v in rows]).mean().sqrt().clamp_min(1e-3))))
    return tuple(out)
