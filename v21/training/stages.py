"""Stages P0 and P4 to P9 of one role (handbook 10.3, 10.4)."""
import numpy as np
import torch

from v21.data import streams
from v21.models.network import Network
from v21.training import targets


def facts(role):
    """Numbers the network starts from, all from the fit tools with equal weight."""
    w = targets.wear_facts(role.labels, role.fit, role.source.series)
    gaps = []
    for u in role.fit:
        g = np.diff(role.source.series[u].tau, prepend=0.0)
        gaps.append(np.median(g[g > 0]))
    return dict(w, gap_s=float(np.median(gaps)), life_s=float(np.exp(role.life.mu)))


def build(role, design, seed):
    """P0: a new network with the role's scales. The same seed gives the same start in every arm that has the same parts."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = Network(design, facts(role))
    net.fit_inputs({u: streams.collate([role.item(u).stream]) for u in role.fit})
    return net.eval()
