"""Supervised losses of stages P4 to P9 (handbook 5.4, 6.7 to 6.10, 7.2 to 7.8, 8.7 to 8.9, 9.5 to 9.7, 10.4).

Every term first averages over the usable events of one stream, then combines streams by weight, so a long tool counts as
much as a short one, and a tool with an altered copy gives half its weight to it. A term without support returns None:
missing evidence is counted, never replaced by zero."""
import math

import torch
from torch.nn import functional as F

from objectives.survival import CENSORED, EXACT, INTERVAL, NONE
from v21.data.streams import take
from v21.models import joint_filter

RISK_S = (100.0, 300.0, 600.0)
GRID_S = (25, 50, 100, 150, 200, 300, 450, 600, 900, 1200, 1800, 2400)
BINS_S = (100.0, 300.0, 600.0, 1200.0, 2400.0)


def reduce(value, keep, weight):
    """value, keep [S, L], weight [S] -> weighted mean over streams of their event means, or None without support."""
    keep = torch.broadcast_to(keep, value.shape)
    n = keep.flatten(1).sum(1)
    w = weight * (n > 0)
    if not bool(w.sum() > 0):
        return None
    mean = torch.where(keep, value, torch.zeros((), dtype=value.dtype)).flatten(1).sum(1) / n.clamp_min(1)
    return (w * mean).sum() / w.sum()


def huber(x):
    return F.huber_loss(x, torch.zeros_like(x), reduction="none")


def total(terms, weights):
    """Sum of weight * term over the supported terms; returns it with the plain numbers for the log."""
    out, log = 0.0, {}
    for k, w in weights.items():
        x = terms.get(k)
        log[k] = None if x is None else float(x.detach())
        if x is not None and w:
            out = out + w * x
    return out, log


# ---- remaining life ----------------------------------------------------------------------------------------------
def usable(b, y):
    """Queries with an outcome that says something. A censored bound of zero says nothing."""
    return b["valid"] & b["query"] & (y["kind"] != NONE) & ~((y["kind"] == CENSORED) & (y["lower"] <= 0))


def observed(life, y, keep):
    """Minus log likelihood per event, zero where nothing is usable."""
    out = torch.zeros(keep.shape, dtype=torch.float64)
    if not keep.any():
        return out
    return out.index_put((keep,), life[keep].nll(y["kind"][keep], y["exact"][keep], y["lower"][keep], y["upper"][keep]))


def known_risk(y, horizons=RISK_S):
    """(label, known) [..., H]: does the endpoint fall within h seconds? Unknown where the record cannot tell."""
    h = torch.tensor(horizons, dtype=torch.float64)
    kind, exact, lower, upper = (y[k][..., None] for k in ("kind", "exact", "lower", "upper"))
    yes = ((kind == EXACT) & (exact <= h)) | ((kind == INTERVAL) & (upper <= h))
    no = ((kind == EXACT) & (exact > h)) | ((kind == INTERVAL) & (lower >= h)) | ((kind == CENSORED) & (lower >= h))
    return yes, yes | no


def risk(life, y, keep, weight, horizons=RISK_S):
    """Cross-entropy of the early probabilities of the same distribution, each horizon averaged on its own labels."""
    label, known = known_risk(y, horizons)
    known = known & keep[..., None]
    if not known.any():
        return None
    h = torch.tensor(horizons, dtype=torch.float64)
    part = life[keep]
    grid = h.expand(int(keep.sum()), len(horizons))
    ce = -torch.where(label[keep], part.log_cdf(grid), part.log_sf(grid)).clamp_min(-60)
    full = torch.zeros((*keep.shape, len(horizons)), dtype=torch.float64).index_put((keep,), ce)
    terms = [reduce(full[..., j], known[..., j], weight) for j in range(len(horizons))]
    terms = [t for t in terms if t is not None]
    return sum(terms) / len(terms)


def tilt_cost(life, keep, weight):
    """KL divergence of the adjusted time bands from the original ones."""
    if life.eta is None:
        return None
    log_p, log_q, _ = life.bands()
    return reduce((log_q.exp() * (log_q - log_p)).sum(-1), keep, weight)


# ---- wear, state, class ------------------------------------------------------------------------------------------
def pairs(p, node, y, b):
    """Change and mean rate between two visits to the same location: predicted and measured, um and um per 100 s."""
    on = (y["pair"] >= 0) & b["valid"]
    j = y["pair"]
    gap = (b["time"] - take(b["time"], j)).clamp_min(1e-9)
    drift = p["drift"] - take(p["drift"], j)
    w = node.to(drift.dtype)
    return dict(on=on, change=p["common"] - take(p["common"], j), true_change=y["wear"] - take(y["wear"].nan_to_num(0.0), j),
                rate=100 * (w * drift).sum(-1) / gap, true_rate=100 * (y["wear"] - take(y["wear"].nan_to_num(0.0), j)) / gap)


def progression(o, y, b, weight, facts, net):
    """L_prog of handbook 7.8: level, same-location change, rate, and small location offsets."""
    p = o["wear"]
    if p is None:  # factor B off: the level-only model learns wear from its state head
        return None, {}
    on = y["wear"].isfinite() & b["valid"]
    level = reduce(huber((p["wear"] - y["wear"].nan_to_num(0.0)) / facts["wear_sd"]), on, weight)
    q = pairs(p, o["state"]["node"], y, b)
    known = q["on"] & y["wear"].isfinite()
    change = reduce(huber((q["change"] - q["true_change"].nan_to_num(0.0)) / facts["change_scale"]), known, weight)
    rate = reduce(huber((q["rate"] - q["true_rate"].nan_to_num(0.0)) / facts["rate_scale"]), known, weight)
    if level is None:
        return None, {}
    offset = (net.progression.offsets() / facts["wear_sd"]).square().sum()
    out = level + 0.01 * offset + (0.0 if change is None else 0.3 * change) + (0.0 if rate is None else 0.1 * rate)
    return out, dict(level=level, change=change, rate=rate, offset=offset)


def state_wear(o, y, b, weight, facts):
    return reduce(huber((o["state_wear"] - y["wear"].nan_to_num(0.0)) / facts["wear_sd"]).double(), y["wear"].isfinite() & b["valid"], weight)


def classes(o, y, b, weight):
    """Cross-entropy of the sharp/used reading of the state posterior."""
    on = y["used"].isfinite() & b["valid"]
    p = o["used"].clamp(1e-9, 1 - 1e-9)
    return reduce(-torch.where(y["used"] > 0.5, p.log(), torch.log1p(-p)), on, weight)


def sequence(s, b, end, net, n_fit, only=None, exact=False):
    """L5: length-normalized likelihood of the fresh measurements and the endpoint, plus the weak priors of handbook 10.4.
    exact: the joint likelihood of the whole recording, without that normalization (7.6).

    end: tensors kind, gap, lower, upper per stream. only: which streams count (the undamaged ones)."""
    f, valid = s["filtered"], b["valid"]
    n = valid.sum(1)
    last = n - 1
    t = s["transient"][torch.arange(len(n)), last]
    log_end = joint_filter.tail(f.final, t, end["kind"], end["gap"], end["lower"], end["upper"])
    each = -(f.log_step.sum(1) / (1 if exact else n) + log_end)
    only = torch.ones(len(n), dtype=torch.bool) if only is None else only
    data = each[only].mean()
    e = net.emission
    prior = 0.01 * e.offset.square().mean() * e.offset.requires_grad + 0.001 * e.nu().square().mean() + net.grid.penalty() / n_fit \
        + 1e-4 * net.generator.beta.square().sum()
    return data + prior, dict(sequence=data, prior=prior, each=each)


# ---- sources -----------------------------------------------------------------------------------------------------
def integrity(o, b, damage, match, weight):
    """Is a recording sound? damage [S, L, 3]: 0 sound, 0.5 moderate, 1 severe, NaN unknown or absent; match [S, L]: the
    same event in the undamaged stream of the same tool, as (stream, event), or -1 (handbook 6.10)."""
    r = o["read"]["r"].double().clamp(1e-6, 1 - 1e-6)
    fresh = b["fresh"] & b["valid"][..., None]
    known = fresh & damage.isfinite()
    c = damage.nan_to_num(0.0)
    bce = reduce(-((1 - c) * r.log() + c * torch.log1p(-r)), known, weight)
    if bce is None:
        return None
    s, i = match[..., 0], match[..., 1]
    clean = r[s.clamp_min(0), i.clamp_min(0)]
    both = known & (c > 0) & (i >= 0)[..., None] & fresh[s.clamp_min(0), i.clamp_min(0)]
    rank = reduce((0.1 - clean + r).clamp_min(0), both, weight)
    return 0.5 * bce + (0.0 if rank is None else rank)


def bin_masses(life):
    """Probabilities of 0-100, 100-300, 300-600, 600-1200, 1200-2400 s and later, floored and normalized."""
    s = life.sf(torch.tensor(BINS_S, dtype=torch.float64).expand(*life.shape, len(BINS_S)))
    s = torch.cat((torch.ones_like(s[..., :1]), s, torch.zeros_like(s[..., :1])), -1)
    p = (s[..., :-1] - s[..., 1:]).clamp_min(1e-8)
    return p / p.sum(-1, keepdim=True)


def robust(clean, altered, keep, weight):
    """Redundant report edits must not move the forecast. clean: detached masses at the same forecasts, from evaluation mode."""
    if not keep.any():
        return None
    p, q = clean.detach(), bin_masses(altered)
    return reduce((p * (p / q).log()).sum(-1), keep, weight)


def unimodal(o, y, keep, weight, start):
    """Each source on its own: mean of the available single-source likelihoods."""
    from v21.models.lifetime import Lifetime

    uni, on = o["read"]["uni"].double(), o["read"]["available"] & keep[..., None]
    if not on.any():
        return None
    sd = 0.05 + 1.95 * torch.sigmoid(uni[..., 1])
    each = torch.zeros(on.shape, dtype=torch.float64)
    for m in range(3):
        k = on[..., m]
        if k.any():
            life = Lifetime(torch.zeros((int(k.sum()), 1), dtype=torch.float64), start + uni[..., m, 0][k][:, None], sd[..., m][k][:, None])
            each[..., m] = each[..., m].index_put((k,), life.nll(y["kind"][k], y["exact"][k], y["lower"][k], y["upper"][k]))
    return reduce(each.sum(-1) / on.sum(-1).clamp_min(1), on.any(-1), weight)


def cross_covariance(a, b):
    """||Cov(a, b)||^2 / (widths), centred within the group, denominator n - 1."""
    a, b = a - a.mean(0), b - b.mean(0)
    return (a.T @ b / (len(a) - 1)).square().sum() / (a.shape[1] * b.shape[1])


def separation(e, b, unit, fewest=8):
    """Weak decorrelation of shared from private (0.05) and from context parts (0.02), within each tool.

    unit [S]: a number per stream, equal for streams of one tool."""
    fresh = b["fresh"] & b["valid"][..., None]
    sp, sc = [], []
    for u in unit.unique():
        rows = unit == u
        a, c = [], []
        for m in range(3):
            on = fresh[rows][..., m]
            if on.sum() >= fewest:
                s = e["s"][rows][:, :, m][on]
                a.append(cross_covariance(s, e["v"][rows][:, :, m][on]))
                c.append(cross_covariance(s, e["c"][rows][:, :, m][on]))
        if a:
            sp.append(sum(a)), sc.append(sum(c))
    return (torch.stack(sp).mean(), torch.stack(sc).mean()) if sp else (None, None)


def rebuilt(e, b, net, reference, weight):
    """The three parts together must still hold what the adapters held after P1 (frozen copy `reference` [S, L, 3, 64])."""
    fresh = b["fresh"] & b["valid"][..., None]
    x = torch.stack([net.factors.rebuild[m](torch.cat((e["s"][:, :, m], e["v"][:, :, m], e["c"][:, :, m]), -1)) for m in range(3)], 2)
    return reduce(F.smooth_l1_loss(x, reference.detach(), reduction="none").mean(-1), fresh, weight)


def settings(e, b, net, weight):
    """L_ctx: the context part must tell the measured operating conditions (standardized; constant or unmeasured ones are left
    out). The release records no speed, feed or depth, so these are the measured ones of V21-D3."""
    fresh = b["fresh"] & b["valid"][..., None]
    known = b["regime"].isfinite() & (net.regime_sd > 0.02)
    y = ((b["regime"] - net.regime_mean) / net.regime_sd).nan_to_num(0.0).float()[:, :, None]
    x = torch.stack([net.factors.controls[m](e["c"][:, :, m]) for m in range(3)], 2)
    keep = fresh[..., None] & known[:, :, None]
    each = torch.where(keep, huber(x - y), 0.0).sum(-1) / keep.sum(-1).clamp_min(1)
    return reduce(each, keep.any(-1), weight)


def factors(e, b, net, reference, weight, unit, covariance=True):
    """L_fact of handbook 5.4. covariance=False: without the two separation penalties (R6)."""
    recon = rebuilt(e, b, net, reference, weight)
    if net.design.factors == "single":  # one map without separation (R4)
        return recon, dict(recon=recon, private=None, context=None, settings=None)
    sp, sc = separation(e, b, unit) if covariance else (None, None)
    told = settings(e, b, net, weight) if net.design.factors != "no_context" else None
    parts = [x * w for x, w in ((recon, 1.0), (told, 0.25), (sp, 0.05), (sc, 0.02)) if x is not None]
    return (sum(parts) if parts else None), dict(recon=recon, private=sp, context=sc, settings=told)


# ---- revisions ---------------------------------------------------------------------------------------------------
def trapezoid(grid=GRID_S):
    r = torch.tensor(grid, dtype=torch.float64)
    v = torch.zeros_like(r)
    v[1:] += (r[1:] - r[:-1]) / 2
    v[:-1] += (r[1:] - r[:-1]) / 2
    return r, v / v.sum()


def evidence(u, r, new, scale, largest=False):
    """I_t: 1 - prod(1 - r (1 - exp(-u+ / s))) over sources that arrived since the previous forecast. largest: only the
    strongest source counts, so related sources cannot add up."""
    gain = torch.where(new, r.double() * -torch.expm1(-u.double().clamp_min(0) / scale), 0.0)
    return gain.amax(-1) if largest else 1 - (1 - gain).prod(-1)


def distance(a, b, grid=GRID_S):
    """Weighted squared gap between two survival curves given on the grid."""
    return (trapezoid(grid)[1] * (a - b).square()).sum(-1)


def curve(life, grid=GRID_S):
    r = torch.tensor(grid, dtype=torch.float64)
    return life.sf(r.expand(*life.shape, len(grid)))


def transported_curve(life, at, gap, grid=GRID_S, least=1e-6):
    """Previous forecasts carried to the present given survival over `gap`, without gradient, and where that is defined."""
    r = torch.tensor(grid, dtype=torch.float64)
    index = (torch.arange(len(at))[:, None].expand_as(at), at.clamp_min(0))
    old = life[index].detach()
    now = old.log_sf(gap[..., None])
    later = old.log_sf(gap[..., None] + r.expand(*gap.shape, len(grid)))
    ok = (at >= 0) & (now[..., 0] > math.log(least))
    return torch.where(ok[..., None], torch.exp(later - now), 0.0).detach(), ok


def revision(full, empty, info, at, gap, keep, weight, survived=None):
    """L_rev of handbook 9.5 with the audited mask of 9.7.

    full, empty: forecasts with and without what just arrived. survived [S, L]: True only where the tool is independently
    known to be below its endpoint and nothing else changed. A recorded pass is not such knowledge, so by default the
    transport term is off and only the zero-gap term remains: same cutoff, with and without the new evidence."""
    a, e = curve(full), curve(empty)
    out = (1 - info.detach()).square() * distance(a, e.detach())
    log = dict(withheld=reduce(out.detach(), keep, weight), transport=None, eligible=0, skipped=0)
    if survived is not None:
        old, ok = transported_curve(full, at, gap)
        on = keep & survived & ok
        log.update(eligible=int((keep & survived).sum()), skipped=int((keep & survived & ~ok).sum()))
        drift = torch.where(on, distance(e, old), 0.0)
        log["transport"] = reduce(drift.detach(), on, weight)
        out = out + drift
    return reduce(out, keep & (at >= 0), weight), log


def moments(p_now, p_before, phi, on, stream_tool):
    """Squared mean of phi (P_t(D) - P_{t-1}(D)) over tools: calibrated revisions average to zero (handbook 9.7).

    p_now, p_before [S, L, D] at the same absolute deadlines; phi [S, L, K] known before the new evidence."""
    d = (p_now - p_before.detach())[..., None] * phi[..., None, :].detach()
    rows = [d[stream_tool == u][on[stream_tool == u]].mean((0, 1)) for u in stream_tool.unique() if on[stream_tool == u].any()]
    return torch.stack(rows).mean(0).square().sum() if len(rows) > 1 else None


def wider(clean_sd, bad_sd, lost, weight):
    """L_unc: losing informative evidence should not make the forecast narrower (a soft hypothesis, its own arm)."""
    return reduce((torch.log(clean_sd.detach() + 1e-6) - torch.log(bad_sd + 1e-6)).clamp_min(0), lost, weight)


def value(u, d, on, scale, limits, weight):
    """L_value: predicted against realized improvement in nats, clipped at the fit percentiles."""
    return reduce(huber((u.double() - d.clamp(*limits)) / scale), on, weight)
