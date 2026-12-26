"""How many new tools would confirm a contrast? (handbook 16.6.7, V21-N7)

The per-tool differences of this study are the only source of variance. The effect was found on the same tools, so it is also
shrunk; a part of new tools may be censored, and tools may come from strata whose effects differ. The signed-rank test judges
the typical tool, not the mean: if a few tools carry the effect, the two disagree. Nothing here is evidence for the effect: it
says what a confirmation would cost if the effect is real."""
import numpy as np
from scipy.stats import rankdata

SHRINK, CENSORED, STRATA, TARGET, MOST = (0.0, 0.25, 0.5), (0.0, 0.2), (0.0, 0.5), 0.8, 200
SIZES = (*range(6, 31, 2), *range(35, 101, 5), *range(110, 201, 10))


def signed_rank(d):
    """Two-sided p values of the signed-rank test by its normal approximation with tie correction, rows are samples; zeros drop
    out. Exact enough from about ten pairs; below six pairs no two-sided 5% test can reject at all."""
    from scipy.special import ndtr

    d = np.atleast_2d(d)
    p = np.ones(len(d))
    for i, row in enumerate(d):
        x = row[(row != 0) & np.isfinite(row)]
        n = len(x)
        if n < 6:
            continue
        r = rankdata(abs(x))
        w, var = r[x > 0].sum(), n * (n + 1) * (2 * n + 1) / 24
        _, ties = np.unique(r, return_counts=True)
        var -= (ties**3 - ties).sum() / 48
        z = max(0.0, abs(w - n * (n + 1) / 4) - 0.5) / np.sqrt(var)
        p[i] = 2 * ndtr(-z)
    return p


def power(d, n, shrink=0.0, censored=0.0, strata=0.0, draws=1000, seed=0):
    """Share of studies with n new tools that reject at 5% in the direction of the mean of d. New tools: resampled centred
    differences, slightly smoothed (Silverman's rule for ten points would otherwise repeat the same values), plus the shrunk mean;
    half of them shifted by +- strata standard deviations; a censored tool yields no difference."""
    d, rng = np.asarray(d, float), np.random.default_rng([seed, n])
    mean, sd = d.mean(), d.std(ddof=1)
    h = 1.06 * len(d) ** -0.2
    noise = (rng.choice(d - mean, (draws, n)) + h * sd * rng.normal(size=(draws, n))) / np.sqrt((len(d) - 1) / len(d) + h**2)
    x = (1 - shrink) * mean + noise + strata * sd * rng.choice((-1.0, 1.0), (draws, n))
    x = np.where(rng.random((draws, n)) < censored, 0.0, x)
    return float(np.mean((signed_rank(x) < 0.05) & (np.sign(x.sum(1)) == np.sign(mean))))


def needed(d, target=TARGET, sizes=SIZES, **k):
    """Smallest listed number of tools with the target power, None if none has it."""
    lo, hi = 0, len(sizes) - 1
    if power(d, sizes[hi], **k) < target:
        return None
    while lo < hi:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if power(d, sizes[mid], **k) >= target else (mid + 1, hi)
    return sizes[lo]


def table(d, draws=1000):
    d = np.asarray(d, float)
    return dict(observed_mean=float(d.mean()), observed_sd=float(d.std(ddof=1)), standardized=float(d.mean() / d.std(ddof=1)), tools=len(d),
                needed=[dict(shrink=s, censored=c, strata=t, tools=needed(d, shrink=s, censored=c, strata=t, draws=draws)) for s in SHRINK for c in CENSORED for t in STRATA])
