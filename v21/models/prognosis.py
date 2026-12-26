"""Remaining life: a calibrated physical forecast corrected by four state experts, then four time bands (handbook 8.8, 8.9)."""
import copy

import torch
from torch import nn

from v21.models.factors import start
from v21.models.lifetime import EDGES, Lifetime

SLICES = dict(observation=(0, 16), readout=(16, 48), bypass=(48, 64), context=(64, 80), state=(80, 84), entropy=(84, 85), clocks=(85, 87),
              speed=(87, 90), change=(90, 106), change_valid=(106, 107), reliability=(107, 110), observed=(110, 111), anchors=(111, 114),
              base=(114, 116), wear=(116, 120))
SCALED = [84, 85, 86, 87, 88, 111, 112, 113, 114, 116, 117, 118]  # numbers in physical units, scaled on the fit tools


class Trunk(nn.Module):
    """120 -> 64 -> 64: 11,904 parameters."""

    def __init__(self):
        super().__init__()
        self.net = start(nn.Sequential(nn.Linear(120, 64), nn.GELU(), nn.Dropout(0.1), nn.Linear(64, 64), nn.GELU()))

    def forward(self, x):
        return self.net(x)


def zero(layer):
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class Experts(nn.Module):
    """anchor=True: corrections of the physical forecast that start at zero, so the forecast starts as that baseline.
    anchor=False: the direct control with its own location and bounded spread. gate=False fixes the correction size at one."""

    def __init__(self, heads=4, gate=True, anchor=True):
        super().__init__()
        self.trunk = Trunk()
        self.heads = nn.ModuleList(zero(nn.Linear(64, 2)) for _ in range(heads))
        self.gate = start(nn.Sequential(nn.Linear(8, 16), nn.GELU(), nn.Linear(16, 1))) if gate else None
        if gate:
            zero(self.gate[-1])
        self.anchor = anchor
        self.register_buffer("start", torch.zeros((), dtype=torch.float64))

    def forward(self, x, evidence, base):
        """x [..., D, 120]; evidence [..., 8]; base: log_a (log of seconds), m, s. Returns mu, sd [..., D, K] and parts."""
        h = self.trunk(x)
        raw = torch.stack([head(h) for head in self.heads], -2).double()
        g = torch.sigmoid(self.gate(evidence)).double() if self.gate is not None else raw.new_ones(*evidence.shape[:-1], 1)
        shift, spread = raw[..., 0], raw[..., 1].clamp(-1, 1)
        if self.anchor:
            mu = (base["log_a"] - torch.log(torch.tensor(100.0, dtype=torch.float64)) + base["m"])[..., None, None] + g[..., None] * shift
            sd = (base["s"][..., None, None] * torch.exp(g[..., None] * spread)).clamp(0.02, 4)
        else:
            mu, sd = self.start + shift, 0.05 + 1.95 * torch.sigmoid(raw[..., 1])
        return dict(mu=mu, sd=sd, hidden=h, gate=g[..., 0], shift=shift, spread=raw[..., 1])


class Tilt(nn.Module):
    """Moves probability between 0-100, 100-300, 300-600 s and later, up to a fixed bound; zero at the start.

    kind "bands"; "single": one adjustment of the first 300 s; "global": four numbers that do not depend on the input."""

    def __init__(self, kind="bands", bound=2.0, edges=EDGES):
        super().__init__()
        self.kind, self.bound, self.edges = kind, bound, tuple(edges)
        self.net = start(nn.Sequential(nn.Linear(64, 16), nn.GELU(), nn.Linear(16, 1 if kind == "single" else 3)))
        zero(self.net[-1])
        self.shared = nn.Parameter(torch.zeros(3), requires_grad=kind == "global")

    def forward(self, h):
        """h [..., 64] averaged over speeds. Returns eta [..., 4], last entry zero."""
        z = self.shared.expand(*h.shape[:-1], 3) if self.kind == "global" else self.net(h)
        if self.kind == "single":
            z = torch.cat((z, z, z * 0), -1)
        eta = self.bound * torch.tanh(z).double()
        return torch.cat((eta, torch.zeros_like(eta[..., :1])), -1)


def forecast(log_weight, mu, sd, eta=None, edges=EDGES):
    """36 components (nine speeds, four states) as one distribution."""
    return Lifetime(log_weight.flatten(-2), mu.flatten(-2), sd.flatten(-2), eta, edges)


class Prospective(nn.Module):
    """Auxiliary distribution of the absolute endpoint, including "already reached" (handbook 9.7).

    A wear threshold fitted afterwards can be passed unnoticed, so survival up to now is not known in use. Probability pi
    that the endpoint lies behind, spread over the past by a beta density; the rest follows the usual residual forecast,
    made here by the arm's own copy of the experts. The benchmark forecast is left as it is."""

    def __init__(self, experts, tilt, free_gate, width):
        super().__init__()
        self.experts, self.tilt, self.free_gate = copy.deepcopy(experts), copy.deepcopy(tilt), copy.deepcopy(free_gate)
        self.past = start(nn.Sequential(nn.Linear(64, 16), nn.GELU(), nn.Linear(16, 1)))
        self.shape = start(nn.Linear(64, 2))
        self.register_buffer("mean", torch.zeros(1, width, dtype=torch.float64))   # what measurements after the endpoint look like
        self.register_buffer("log_sd", torch.zeros(1, width, dtype=torch.float64))

    @torch.no_grad()
    def begin(self, net, by_tool):
        """Starts from the finished network. by_tool: observations after the endpoint without their source shift, [N, width] each."""
        for mine, theirs in ((self.experts, net.experts), (self.tilt, net.tilt), (self.free_gate, net.free_gate)):
            if mine is not None:
                mine.load_state_dict(theirs.state_dict())
        mean = torch.stack([v.mean(0) for v in by_tool]).mean(0)
        var = torch.stack([(v - mean).square().mean(0) for v in by_tool]).mean(0)
        self.mean.copy_(mean), self.log_sd.copy_(0.5 * var.clamp(0.05**2, 100).log())

    def forward(self, h, exposure_s):
        logit = self.past(h)[..., 0].double()
        log_pi = torch.where(exposure_s > 0, nn.functional.logsigmoid(logit), -torch.inf)
        log_not = torch.where(exposure_s > 0, nn.functional.logsigmoid(-logit), 0.0)
        shape = nn.functional.softplus(self.shape(h)).double() + 0.1
        return dict(log_pi=log_pi, log_not=log_not, alpha=shape[..., 0], beta=shape[..., 1])


def log_beta_pdf(x, a, b):
    return (a - 1) * torch.log(x) + (b - 1) * torch.log1p(-x) + torch.lgamma(a + b) - torch.lgamma(a) - torch.lgamma(b)


def absolute_nll(part, life, end_s, exposure_s):
    """Minus log density per second of the endpoint time, before or after the current exposure."""
    past = end_s <= exposure_s
    x = (torch.where(past, end_s, 0.5) / exposure_s.clamp_min(1e-9)).where(past, torch.tensor(0.5, dtype=torch.float64)).clamp(1e-6, 1 - 1e-6)
    behind = part["log_pi"] + log_beta_pdf(x, part["alpha"], part["beta"]) - torch.log(exposure_s.clamp_min(1e-9))
    ahead = part["log_not"] + life.log_pdf(torch.where(past, 1.0, end_s - exposure_s))
    return -torch.where(past, torch.where(exposure_s > 0, behind, 0.0), ahead)


def absolute_late(part, life, beyond_s):
    """-log P(endpoint > now + beyond_s) for beyond_s >= 0: what a tool that was still sound at its last reading tells."""
    return -(part["log_not"] + life.log_sf(beyond_s[..., None])[..., 0])


def absolute_cdf(part, life, deadline_s, exposure_s):
    """P(endpoint <= deadline) at fixed absolute deadlines [..., H]; not differentiable in the beta shape."""
    from scipy.special import betainc

    e = exposure_s[..., None]
    x = (deadline_s / e.clamp_min(1e-9)).clamp(0, 1)
    past = torch.as_tensor(betainc(part["alpha"][..., None].detach().numpy(), part["beta"][..., None].detach().numpy(), x.numpy()))
    after = (1 - life.sf((deadline_s - e).clamp_min(0))).clamp_min(0)  # rounding may leave -1e-16
    return part["log_pi"].exp()[..., None] * torch.where(deadline_s >= e, 1.0, past) + part["log_not"].exp()[..., None] * after
