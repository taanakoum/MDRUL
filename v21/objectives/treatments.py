"""Losses that belong to registered comparisons, all off in the reference model (handbook 6.11, 8.10, 9.2, 9.3, 9.7)."""
import torch

from v21.data.streams import take
from v21.models import joint_filter
from v21.objectives import supervised as loss

DEADLINES_S = (100.0, 300.0, 600.0)


def seconds(o, x):
    """(predicted mean, true remaining seconds, where it is exact), all in units of 100 s."""
    y = x["y"]["exact"]
    return o["life"].mean() / 100, y.nan_to_num(0.0) / 100, y.isfinite()


def steps(o, b):
    """Change of the predicted life between two forecasts beyond the time that passed, in 100 s, and where it exists."""
    at = b["last_query"]
    r = o["life"].mean() / 100
    passed = (b["time"] - take(b["time"], at)) / 100
    return r - take(r, at), passed, b["valid"] & b["query"] & (at >= 0)


def lost(b, match, natural):
    """[S, L] forecasts of an altered stream whose newest direct capture is older than in the undamaged one, and the
    position (stream, event) of that forecast there."""
    s, i = match[..., 0], match[..., 1]
    newest = torch.stack([take(b["capture"][..., m], b["latest"][..., m]) * (b["latest"][..., m] >= 0) for m in range(2)], -1)
    there = newest[s.clamp_min(0), i.clamp_min(0)]
    return (newest < there - 1e-9).any(-1) & (s >= 0) & (i >= 0) & ~natural[:, None] & b["valid"] & b["query"]


def revisions(life, b, facts):
    """Differences P_t(D) - P_{t-1}(D | alive now) at deadlines fixed at the previous forecast, the features known then,
    and where both exist. Training forecasts all lie before the endpoint, so the earlier one is conditioned on that."""
    at, h = b["last_query"], torch.tensor(DEADLINES_S, dtype=torch.float64)
    gap = b["time"] - take(b["time"], at)
    left = h - gap[..., None]  # seconds from now to each deadline
    index = (torch.arange(len(at))[:, None].expand_as(at), at.clamp_min(0))
    old = life[index].detach()
    now = life.sf(left.clamp_min(0))
    before = torch.exp(old.log_sf(h.expand_as(left)) - old.log_sf(gap[..., None]))
    on = (b["valid"] & b["query"] & (at >= 0))[..., None] & (left > 0) & (old.sf(gap[..., None]) > 1e-6)
    prior = 1 - before.detach()
    seen = take((b["latest"] >= 0).double().mean(-1), at)
    phi = torch.stack((torch.ones_like(prior), prior, (take(b["time"], at) / facts["life_s"]).expand(*left.shape[:-1])[..., None].expand_as(prior),
                       seen[..., None].expand_as(prior)), -1)
    return (1 - now) - prior, phi, on


def terms(course, x, o, keep):
    w, b, out = course.how.weights, x["b"], {}
    r, y, exact = seconds(o, x)
    on = keep & exact
    if w.wider:
        hit = lost(b, x["match"], x["natural"])
        sd = o["life"].variance().clamp_min(1e-9).sqrt()
        clean = sd[x["match"][..., 0].clamp_min(0), x["match"][..., 1].clamp_min(0)]
        out["wider"] = loss.wider(clean, sd, hit, x["weight"])
    if w.clock or w.monotone:
        moved, passed, pair = steps(o, b)
        out["clock"] = loss.reduce(loss.huber(moved + passed), pair, x["weight"]) if w.clock else None
        out["monotone"] = loss.reduce(moved.clamp_min(0).square(), pair, x["weight"]) if w.monotone else None
    if w.late:
        out["late"] = loss.reduce((1 + 2 * (y <= 6)) * (r - y).clamp_min(0).square(), on, x["weight"])
    if w.huber:
        out["huber"] = loss.reduce(loss.huber(r - y), on, x["weight"])
    if w.brier or w.agreement:
        h = torch.tensor(loss.RISK_S, dtype=torch.float64)
        risk = 1 - o["life"].sf(h.expand(*b["valid"].shape, 3))
        if w.brier:
            label, known = loss.known_risk(x["y"], (300.0,))
            out["brier"] = loss.reduce((risk[..., 1] - label[..., 0].double()).square(), known[..., 0] & keep, x["weight"])
        if w.agreement:
            s = o["state"]
            with torch.no_grad():
                structural = 1 - joint_filter.passage_survival(s["filtered"].posterior, s["transient"], loss.RISK_S)
            out["agreement"] = loss.reduce((risk - structural).square().mean(-1), keep, x["weight"])
    if w.moments:
        d, phi, some = revisions(o["life"], b, course.facts)
        rows = []
        for u in x["unit"].unique():
            mine = x["unit"] == u
            if some[mine].any():
                rows.append((d[mine][some[mine]][:, None] * phi[mine][some[mine]]).mean(0))
        out["moments"] = torch.stack(rows).mean(0).square().sum() if len(rows) > 1 else None
    return out, {k: getattr(w, k) for k in out}
