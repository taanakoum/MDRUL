"""Weights of the state experts, weights of the three branches, and the wrapper for an endpoint that may lie behind (V3 handbook
8 and 9.7). Every step returns a law with the same interface; probabilities and moments are recomputed from it afterwards."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from v21.models.prognosis import absolute_cdf, absolute_late, absolute_nll  # noqa: F401  the audited formulas, used unchanged
from v3.distributions.law import EDGES, Blend, Law, lse, seconds
from v3.dynamics.neural_generator import mlp

STATE = ("posterior", "corrected", "free", "direct")
BRANCHES = ("P", "N", "S")


def log0(p):
    """log p with minus infinity at zero and a finite gradient elsewhere."""
    p = p.double()
    on = p > 0
    return torch.where(on, torch.log(torch.where(on, p, 1.0)), -math.inf)


class StateRouting(nn.Module):
    """omega over (node, state). `open` False holds the corrections at zero (first ten epochs of P7b)."""

    def __init__(self, kind="corrected"):
        super().__init__()
        if kind not in STATE:
            raise ValueError(kind)
        self.kind = kind
        self.net = None if kind == "posterior" else mlp(129 if kind == "free" else 128, 64, 4, zero=True)
        self.register_buffer("open", torch.tensor(True))

    def forward(self, x, macro, node_value, log_prior):
        """x [B, 128], macro [B, D, 4] posterior mass summing to one, node_value and log_prior [B, D].
        Returns log omega [B, D, 4]; states without posterior mass get none, except in the free arms."""
        log_g = log0(macro)
        if self.kind == "posterior":
            return log_g
        if self.kind == "corrected":
            a = self.net(x).double() * self.open
            out = log_g + a[:, None]
        elif self.kind == "free":
            wide = torch.cat((x[:, None].expand(-1, node_value.shape[1], -1), node_value.to(x.dtype)[..., None]), -1)
            out = self.net(wide).double() + log_prior[..., None]
        else:
            state = macro.sum(1, keepdim=True)
            speed = torch.where(state > 0, log_g - log0(state), log_prior[..., None])
            out = torch.log_softmax(self.net(x).double(), -1)[:, None] + speed
        return out - lse(out.flatten(1))[:, None, None]

    @staticmethod
    def divergence(log_omega, macro):
        """KL(omega || Gamma) per row; infinite where a free gate uses a state the posterior excludes, so it is counted over the
        states with posterior mass at least 1e-12."""
        g = macro.double().clamp_min(1e-12)
        w = log_omega.exp()
        return torch.where(w > 0, w * (torch.where(w > 0, log_omega, 0.0) - g.log()), 0.0).flatten(1).sum(-1)


def effective(log_omega):
    """exp of the entropy of the four state weights."""
    w = log_omega.exp().sum(1)
    return torch.exp(-(w * w.clamp_min(1e-300).log()).sum(-1))


INVARIANT = 15  # eight quality channels, four prior state probabilities, log gap, log exposure, mean speed


class BranchRouter(nn.Module):
    """kind "gate": [projected invariant inputs 128, quality 8, median and IQR of every branch 6, eligibility 3] -> 64 -> 3.
    "constant": three learned numbers. "equal": one third each. "latent": the frozen trunk's x in place of the projection."""

    def __init__(self, kind="gate"):
        super().__init__()
        if kind not in ("gate", "constant", "equal", "latent"):
            raise ValueError(kind)
        self.kind = kind
        if kind in ("gate", "latent"):
            self.net = mlp(145, 64, 3, zero=True)
        if kind == "gate":
            self.enter = nn.Linear(INVARIANT, 128)
            nn.init.xavier_uniform_(self.enter.weight), nn.init.zeros_(self.enter.bias)
        if kind == "constant":
            self.logits = nn.Parameter(torch.zeros(3))

    @staticmethod
    @torch.no_grad()
    def describe(law, on):
        """[B, 2] median and interquartile range on the scale log(1 + s / 100); zero where the branch is missing."""
        out = torch.zeros(len(on), 2, dtype=torch.float64)
        if on.any():
            q = torch.log1p(law[on].quantile([0.25, 0.5, 0.75]) / 100)
            out[on] = torch.stack((q[:, 1], q[:, 2] - q[:, 0]), -1)
        return out

    def forward(self, invariant, quality, summaries, on, latent=None):
        """summaries [B, 3, 2], on [B, 3] -> log weights [B, 3]; a missing branch gets minus infinity and its numbers are zeroed
        before the network sees them."""
        if not on.any(-1).all():
            raise ValueError("a forecast needs at least one branch")
        if self.kind in ("gate", "latent"):
            x = self.enter(invariant.float()) if self.kind == "gate" else latent.detach()
            s = (summaries.detach() * on[..., None]).flatten(1)
            logits = self.net(torch.cat((x, quality.float(), s.float(), on.float()), -1)).double()
        else:
            logits = (self.logits if self.kind == "constant" else torch.zeros(3)).double().expand(len(on), 3)
        return torch.log_softmax(logits.masked_fill(~on, -math.inf), -1)


def combine(laws, log_weight):
    """F+ = sum of pi_b F_b over the eligible branches."""
    return Blend(laws, log_weight)


class Tilted(Law):
    """A law whose probability is moved between bands by bounded factors, for the comparison of the tilt on N alone and on the
    completed mixture. eta [..., 4]."""

    def __init__(self, law, eta, edges=EDGES):
        self.law, self.eta, self.edges = law, eta.double(), torch.tensor(edges, dtype=torch.float64)
        lead = self.shape
        low = torch.cat((torch.zeros(1, dtype=torch.float64), self.edges)).expand(*lead, len(edges) + 1)
        s = law.log_sf(low[..., 1:])
        first = torch.cat((torch.zeros((*lead, 1), dtype=torch.float64), s), -1)
        inner = law.log_interval(low[..., :-1], low[..., 1:])
        mass = torch.cat((inner, s[..., -1:]), -1) + self.eta
        self.log_z = lse(mass)
        self.mass, self.first = mass, first
        after = torch.flip(torch.logcumsumexp(torch.flip(mass, (-1,)), -1), (-1,))
        self.after = torch.cat((after[..., 1:], torch.full((*lead, 1), -math.inf, dtype=torch.float64)), -1)
        self.before = torch.cat((torch.full((*lead, 1), -math.inf, dtype=torch.float64), torch.logcumsumexp(mass, -1)[..., :-1]), -1)

    @property
    def shape(self):
        return self.law.shape

    def __getitem__(self, i):
        return Tilted(self.law[i], self.eta[i], tuple(self.edges.tolist()))

    def _band(self, r):
        return torch.bucketize(r, self.edges)  # an edge belongs to the band below it

    def _sides(self, r):
        r = seconds(r, self.shape)
        on, r = r > 0, torch.where(r > 0, r, 1.0)
        j = self._band(r)
        low = torch.cat((torch.zeros(1, dtype=torch.float64), self.edges))[j]
        high = torch.cat((self.edges, self.edges.new_tensor([1e15])))[j]
        eta = self.eta.gather(-1, j)
        above = lse(torch.stack((eta + self.law.log_interval(r, high), self.after.gather(-1, j))), 0) - self.log_z[..., None]
        below = lse(torch.stack((eta + self.law.log_interval(low, r), self.before.gather(-1, j))), 0) - self.log_z[..., None]
        return on, above, below

    def log_sf(self, r):
        on, a, _ = self._sides(r)
        return torch.where(on, a, 0.0)

    def log_cdf(self, r):
        on, _, b = self._sides(r)
        return torch.where(on, b, -1e300)

    def log_pdf(self, t):
        t = torch.as_tensor(t, dtype=torch.float64)
        return self.law.log_pdf(t) + self.eta.gather(-1, self._band(t)[..., None])[..., 0] - self.log_z


class Endpoint(nn.Module):
    """Probability that the endpoint is already behind and where in the past, from the direct context (handbook 9.7): 128 -> 64,
    then the audited heads. The positive law is wrapped once; the filter's own crossing probability is reported beside it and never
    multiplied in."""

    def __init__(self):
        super().__init__()
        self.enter = mlp(128, 64)
        self.past, self.shape = mlp(64, 16, 1, zero=True, act=nn.GELU), mlp(64, 2, zero=True)

    def forward(self, x, exposure_s):
        h = F.silu(self.enter(x))
        logit = self.past(h)[..., 0].double()
        shape = F.softplus(self.shape(h)).double() + 0.1
        return dict(log_pi=torch.where(exposure_s > 0, F.logsigmoid(logit), -torch.inf), log_not=torch.where(exposure_s > 0, F.logsigmoid(-logit), 0.0),
                    alpha=shape[..., 0], beta=shape[..., 1])


def within(part, law, horizon_s):
    """P(endpoint <= now + h | history) = pi + (1 - pi) F+(h), differentiable. horizon_s [H] -> [..., H]."""
    return part["log_pi"].exp()[..., None] + part["log_not"].exp()[..., None] * law.cdf(horizon_s)


def clipped_quantile(part, law, q):
    """Quantiles of max(T - E, 0): an atom at zero of the size of the past mass, then the positive law."""
    q = torch.as_tensor(q, dtype=torch.float64)
    pi, rest = part["log_pi"].exp(), part["log_not"].exp()
    out = []
    for level in q:
        inner = ((level - pi) / rest.clamp_min(1e-300)).clamp(0, 1 - 1e-12)
        # one level per row: read the law at its own level by bisection
        lo, hi = torch.full_like(pi, math.log(1e-6)), torch.full_like(pi, math.log(1e12))
        for _ in range(80):
            mid = (lo + hi) / 2
            low = law.cdf(mid.exp()[..., None])[..., 0] < inner
            lo, hi = torch.where(low, mid, lo), torch.where(low, hi, mid)
        out.append(torch.where(level <= pi, 0.0, hi.exp()))
    return torch.stack(out, -1)
