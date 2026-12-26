"""One posterior over susceptibility nodes and phases, endpoint included (V3 handbook 7, V3.7a)."""
import math

import torch

from v3.distributions.law import lse

TINY = 1e-10


def start(log_weight, phases=8):
    """A new tool: all mass in the first phase. log_weight [..., D]."""
    out = torch.full((*log_weight.shape, phases), -math.inf, dtype=torch.float64)
    out[..., 0] = log_weight
    return out


def safe_log(p):
    on = p > 0
    return torch.where(on, torch.log(torch.where(on, p, 1.0)), -math.inf)


def predict(log_w, kernel, survived=False):
    """Mass after an interval, [..., D, J], and the log probability of what is conditioned on. survived=True: the tool is
    independently known to be before its endpoint, so that mass leaves and the normalizer is kept; otherwise nothing is lost."""
    w = (log_w.exp()[..., None, :] @ kernel)[..., 0, :]
    if not survived:
        return safe_log(w), torch.zeros(w.shape[:-2], dtype=torch.float64)
    w = torch.cat((w[..., :-1], torch.zeros_like(w[..., :1])), -1)
    total = w.sum((-1, -2))
    return safe_log(w / total[..., None, None]), total.log()


def assimilate(log_w, log_like):
    """log_like [..., J] or [..., D, J]. Returns the normalized log mass and the log evidence."""
    joint = log_w + (log_like if log_like.ndim == log_w.ndim else log_like[..., None, :])
    z = lse(joint.flatten(-2))
    return joint - z[..., None, None], z


def phases_of(log_macro, state, endpoint="shared"):
    """[..., 4] or [..., 5] log densities per macro state -> per phase [..., 8]. The endpoint shares the last state's density
    unless a fifth one is supplied."""
    last = log_macro[..., 4:] if log_macro.shape[-1] == 5 else log_macro[..., 3:4]
    return torch.cat((log_macro[..., :4][..., state], last), -1)


def read(log_w, group, speeds):
    """What the rest of the model sees. group [J - 1, 4]; speeds [D] or [..., D].

    crossed: probability that the endpoint is behind. macro [..., D, 4], gamma [..., 4]: conditional on being before it;
    where less than 1e-10 is, the last state stands in and `fallback` says so."""
    w = log_w.exp()
    alive, crossed = w[..., :-1], w[..., -1].sum(-1)
    left = alive.sum((-1, -2))
    fallback = left < TINY
    node = w.sum(-1)
    macro = alive @ group.to(w.dtype)
    stand_in = torch.zeros_like(macro)
    stand_in[..., -1] = node
    macro = torch.where(fallback[..., None, None], stand_in, macro / torch.where(fallback, 1.0, left)[..., None, None])
    gamma = macro.sum(-2)
    mean = (node * speeds).sum(-1)
    entropy = -(gamma * gamma.clamp_min(1e-300).log()).sum(-1) / math.log(4)
    return dict(macro=macro, gamma=gamma, node=node, speed_mean=mean, speed_var=(node * (speeds - mean[..., None]).square()).sum(-1),
                entropy=entropy, crossed=crossed, fallback=fallback)
