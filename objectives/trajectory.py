"""Optional penalties on a tool's sequence of forecasts (guide 9.2, 9.3). Used one at a time, never together."""
import torch
from torch.nn import functional as F

from objectives.survival import EXACT, per_tool


def _pairs(mean, times, query):
    """Consecutive forecasts of one tool: change in forecast, time between them, and where both exist."""
    previous = torch.where(query, torch.arange(query.shape[1], device=query.device), -1).cummax(1).values
    previous = F.pad(previous[:, :-1], (1, 0), value=-1)
    both = query & (previous >= 0)
    i = previous.clamp_min(0)
    return mean.gather(1, i) - mean, times - times.gather(1, i), both


def clock(mean, times, query):
    """A forecast should fall by the time that passed."""
    drop, dt, both = _pairs(mean, times, query)
    x = (drop - dt) / 100
    return per_tool(F.huber_loss(x, torch.zeros_like(x), reduction="none"), both)


def rising(mean, times, query):
    """Penalizes forecasts that increase. Weak on purpose: new evidence may justify a rise."""
    drop, _, both = _pairs(mean, times, query)
    return per_tool((-drop / 100).clamp_min(0).square(), both)


def optimism(mean, outcome, query, near_s=600.0):
    """Squared excess of the forecast over the true remaining life, three times as heavy in the last 600 s."""
    keep = query & (outcome["kind"] == EXACT)
    y = torch.where(keep, outcome["exact"], 0.0)
    return per_tool((1 + 2 * (y <= near_s)) * (torch.where(keep, mean - y, 0.0) / 100).clamp_min(0).square(), keep)


def risk(weight, mu, sigma, outcome, query, horizon_s=300.0):
    """Squared error of the probability of ending within 300 s, where the record tells whether it did."""
    kind, late = outcome["kind"], torch.full_like(outcome["exact"], horizon_s)
    ends = torch.where(kind == EXACT, outcome["exact"] <= horizon_s, outcome["upper"] <= horizon_s)
    known = query & (kind > 0) & (ends | torch.where(kind == EXACT, True, outcome["lower"] >= horizon_s))
    p = (weight * torch.special.ndtr((torch.log(late / 100)[..., None] - mu) / sigma)).sum(-1)
    return per_tool((p - ends.to(p.dtype)).square(), known)
