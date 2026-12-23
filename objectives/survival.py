"""Log-likelihoods of a lognormal mixture for exact, right-censored and interval outcomes (guide 8.2). Float64.

Times are seconds. Networks predict log(time / 100 s), so an exact density per 100 s differs from the density per second
by log(100). Training uses the first (as WP06 does), reports use the second.
"""
import math

import data.source  # noqa: F401
import torch
from torch.nn import functional as F
from wp03.core import lse, tail_factor
from wp06.model import objective as wp06_objective  # noqa: F401  (kept for the parity test)

NONE, EXACT, CENSORED, INTERVAL = range(4)
KINDS = {EXACT: "exact", CENSORED: "right_censored", INTERVAL: "interval"}


def _z(t, mu, sigma):
    return (torch.log(t / 100)[..., None] - mu) / sigma


def log_cdf(t, mu, sigma):
    """log P(life <= t) per component; t may be 0 or infinite."""
    positive = t > 0
    z = _z(torch.where(positive, t, 1.0), mu, sigma)
    return torch.where(positive[..., None], torch.special.log_ndtr(z), -torch.inf)


def log_survival(t, mu, sigma):
    positive = t > 0
    z = _z(torch.where(positive, t, 1.0), mu, sigma)
    return torch.where(positive[..., None], torch.special.log_ndtr(-z), 0.0)


def log_density(t, mu, sigma):
    """Per second."""
    z = _z(t, mu, sigma)
    return -0.5 * z.square() - sigma.log() - t.log()[..., None] - 0.5 * math.log(2 * math.pi)


def log_difference(a, b):
    """log(exp(a) - exp(b)) for a > b, without losing the small difference."""
    d = b - a
    near = d > -math.log(2)
    return a + torch.where(near, torch.log(-torch.expm1(torch.where(near, d, -1.0))),
                           torch.log1p(-torch.exp(torch.where(near, -1.0, d))))


def log_interval(lower, upper, mu, sigma):
    """log P(lower < life <= upper), taken from whichever tail keeps more digits, per component."""
    if (upper <= lower).any() or (lower < 0).any():
        raise ValueError("interval bounds must satisfy 0 <= lower < upper")
    finite, positive = upper.isfinite(), lower > 0
    hi, lo = torch.where(finite, upper, 1.0), torch.where(positive, lower, 1.0)
    z_lo, z_hi = _z(lo, mu, sigma), _z(hi, mu, sigma)
    both = (finite & positive)[..., None]
    right = z_lo + z_hi > 0  # above the median: subtract survival probabilities instead
    s = torch.where(right, -1.0, 1.0)
    big, small = torch.where(right, z_lo, z_hi), torch.where(right, z_hi, z_lo)
    a, b = torch.special.log_ndtr(torch.where(both, s * big, 1.0)), torch.special.log_ndtr(torch.where(both, s * small, 0.0))
    # for a very narrow interval both tails agree to all digits; the midpoint density is then exact to second order
    # (its width comes from the bounds themselves, because z_hi - z_lo would keep only a few digits)
    width = torch.where(both, torch.log1p((hi - lo) / lo)[..., None] / sigma, 1.0)
    narrow = width < 1e-6
    middle = (z_lo + z_hi) / 2
    safe_b = torch.where(narrow, a - 1.0, b)
    inside = torch.where(narrow, width.clamp_min(1e-300).log() - 0.5 * middle.square() - 0.5 * math.log(2 * math.pi),
                         log_difference(a, safe_b))
    one_sided = torch.where(finite[..., None], torch.special.log_ndtr(torch.where(finite[..., None], z_hi, 0.0)),
                            torch.special.log_ndtr(torch.where(positive[..., None], -z_lo, 0.0)))
    whole = (~finite & ~positive)[..., None]
    return torch.where(both, inside, torch.where(whole, 0.0, one_sided))


def mixture_loss(log_weight, mu, sigma, kind, exact, lower, upper, per_second=False):
    """Negative log-likelihood per event, zero where kind is NONE. Each branch sees only its own events."""
    lead = kind.shape
    mu, sigma = mu.double(), sigma.double()
    out = mu.new_zeros(lead)
    for code in (EXACT, CENSORED, INTERVAL):
        on = kind == code
        if not on.any():
            continue
        m, s, w = mu[on], sigma[on], log_weight[on].double()
        if code == EXACT:
            t = exact[on].double()
            if (t <= 0).any() or not t.isfinite().all():
                raise ValueError("exact outcomes must be positive and finite")
            term = log_density(t, m, s) + (0.0 if per_second else math.log(100))
        elif code == CENSORED:
            term = log_survival(lower[on].double(), m, s)
        else:
            term = log_interval(lower[on].double(), upper[on].double(), m, s)
        value = -lse(w + term, -1)
        if not value.isfinite().all():
            bad = on.nonzero()[(~value.isfinite()).nonzero()[0, 0]].tolist()
            raise ArithmeticError(f"non-finite {KINDS[code]} likelihood at [tool, event] {bad}")
        out[on] = value
    return out


def per_tool(value, keep):
    """Mean over the eligible events of each tool, then over tools that have any. Zero (with a gradient) if none has."""
    count = keep.sum(1)
    if not (count > 0).any():
        return value.sum() * 0
    return (torch.where(keep, value, 0.0).sum(1) / count.clamp_min(1))[count > 0].mean()


def prediction_loss(log_weight, mu, sigma, mean, outcome, query, huber=0.1):
    """Mixture likelihood, plus WP09's Huber term on exact outcomes only."""
    keep = query & (outcome["kind"] != NONE)
    kind = torch.where(keep, outcome["kind"], NONE)
    value = mixture_loss(log_weight, mu, sigma, kind, outcome["exact"], outcome["lower"], outcome["upper"])
    exact = kind == EXACT
    y = torch.where(exact, outcome["exact"] / 100, 1.0).double()
    value = value + huber * torch.where(exact, F.huber_loss(torch.where(exact, mean.double() / 100, y), y, reduction="none"), 0.0)
    # a censored record whose bound is zero says nothing, so it does not dilute the tool's mean either
    silent = (kind == CENSORED) & (outcome["lower"] <= 0)
    return per_tool(value, keep & ~silent)


def sequence_loss(filtered, generator, regularizer, tail):
    """Length-normalized HMM criterion with one endpoint factor per tool. tail: kind, gap, lower, upper per tool."""
    lengths = filtered.valid.sum(1)
    if (lengths == 0).any():
        raise ValueError("every tool needs at least one real event")
    last = generator[torch.arange(len(lengths)), lengths - 1]
    ends = []
    for code in (EXACT, CENSORED, INTERVAL):
        on = tail["kind"] == code
        if on.any():
            bounds = (dict(lower_s=tail["lower"][on], upper_s=tail["upper"][on]) if code == INTERVAL
                      else dict(gap_s=(tail["gap"] if code == EXACT else tail["lower"])[on]))
            ends.append(lse(filtered.final[on] + tail_factor(last[on], KINDS[code], **bounds), -1))
    if sum(map(len, ends)) != len(lengths):
        raise ValueError("a tool has no endpoint record")
    data_term = -(filtered.log_likelihood / lengths).mean() - torch.cat(ends).mean()
    return data_term + 1e-4 * regularizer, data_term
