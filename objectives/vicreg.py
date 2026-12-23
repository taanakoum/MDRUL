"""S1b: two mildly relit versions of a photo should agree, without collapsing to one point."""
import torch


def variance(z):
    return (1 - (z.var(0) + 1e-4).sqrt()).clamp_min(0).mean()


def covariance(z):
    c = torch.cov(z.T)
    return (c - torch.diag(c.diagonal())).square().sum() / z.shape[1]


def loss(a, b):
    """a, b: [photo, 32]. Weights 25, 25 and 1 as in the guide."""
    same = (a - b).square().mean(0).sum() / a.shape[1]
    return 25 * same + 25 * (variance(a) + variance(b)) / 2 + (covariance(a) + covariance(b)) / 2


def effective_rank(z):
    v = torch.linalg.eigvalsh(torch.cov(z.double().T)).clamp_min(0)
    return float(v.sum() ** 2 / v.square().sum().clamp_min(1e-30))
