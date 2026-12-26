"""What a fresh direct measurement says about the macro state (handbook 6.3, 6.10, 7.7). Reports never enter here."""
import math

import torch
from torch import nn

from v21.models.factors import start


class Bottleneck(nn.Module):
    """83 -> 64 -> 16, then centre and scale fitted on the fit tools' fresh events with equal tool weight. pca: the control
    whose projection is the leading principal directions of the fit tools and never learns (handbook 6.3)."""

    def __init__(self, width=16, pca=False):
        super().__init__()
        self.net = nn.Linear(83, width).requires_grad_(False) if pca else \
            start(nn.Sequential(nn.Linear(83, 64), nn.GELU(), nn.Dropout(0.1), nn.Linear(64, width)))
        self.register_buffer("center", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))

    @torch.no_grad()
    def fit_directions(self, by_tool):
        """by_tool: rows [N, 83] of each fit tool; every tool counts the same."""
        mean = torch.stack([v.mean(0) for v in by_tool]).mean(0)
        cov = torch.stack([(v - mean).T @ (v - mean) / len(v) for v in by_tool]).mean(0).double()
        w = torch.linalg.eigh(cov).eigenvectors.flip(-1)[:, : self.net.out_features]
        w = w * torch.sign(w.gather(0, w.abs().argmax(0, keepdim=True)))  # the sign of a direction is arbitrary: fix it
        self.net.weight.copy_(w.T), self.net.bias.copy_(-(w.T @ mean.double()))

    @torch.no_grad()
    def fit(self, by_tool, floor=1e-3):
        means = torch.stack([v.mean(0) for v in by_tool])
        self.center.copy_(means.mean(0))
        self.scale.copy_(torch.stack([(v - self.center).square().mean(0) for v in by_tool]).mean(0).sqrt().clamp_min(floor))

    def forward(self, x):
        return (self.net(x) - self.center) / self.scale


class Emission(nn.Module):
    """Diagonal Gaussians, one per macro state. Fresh-source patterns shift the mean; poor acquisition adds variance.

    decoder (handbook 7.9): "wear" lets the mean of every number also follow the wear expected before the measurement;
    "factored" first turns the numbers so that the first one is the direction measured wear follows, and only that one does.
    Either way there is one density of the 16 numbers and one update."""

    def __init__(self, width=16, states=4, inflate=True, shift=True, decoder="states"):
        super().__init__()
        if decoder not in ("states", "wear", "factored"):
            raise ValueError(decoder)
        self.decoder = decoder
        if decoder != "states":
            self.slope = nn.Parameter(torch.zeros(1 if decoder == "factored" else width, dtype=torch.float64))  # per wear SD
            self.register_buffer("turn", torch.eye(width, dtype=torch.float64))
        self.mean = nn.Parameter(torch.zeros(states, width, dtype=torch.float64))
        self.log_sd = nn.Parameter(torch.zeros(states, width, dtype=torch.float64))
        self.offset = nn.Parameter(torch.zeros(3, width, dtype=torch.float64), requires_grad=shift)  # force, photo, both
        self.spread = nn.Parameter(torch.full((width,), math.log(0.25 / 1.75), dtype=torch.float64), requires_grad=inflate)
        self.inflate = inflate

    def nu(self):
        return 2 * torch.sigmoid(self.spread) * self.inflate

    @torch.no_grad()
    def start_means(self, v, exposure, shuffle=None):
        """Quartiles of elapsed cutting time on fit observations: a starting point only. shuffle: generator, breaks the
        link to age for the control run."""
        order = torch.argsort(exposure) if shuffle is None else torch.randperm(len(v), generator=shuffle)
        for k, part in enumerate(order.tensor_split(len(self.mean))):
            self.mean[k] = v[part].double().mean(0)

    def follow(self, level):
        """Shift of the mean by the expected wear, in SDs of measured wear: [...] -> [..., 16]."""
        return nn.functional.pad(self.slope * level.double()[..., None], (0, self.mean.shape[1] - len(self.slope)))

    def forward(self, v, pattern, quality, states=None, level=None):
        """v [..., 16]; pattern 1 force, 2 photo, 3 both (0: nothing, ignored); quality in [0, 1]. Returns [..., states].
        states: (means, log_sd) of other states read under the same source shifts and noise.
        level [..., D]: wear expected by each speed node before this measurement; then returns [..., D, states]."""
        mean, log_sd = (self.mean, self.log_sd) if states is None else states
        mean, v = mean + self.offset[(pattern - 1).clamp_min(0)][..., None, :], v.double()
        var = log_sd.exp().clamp(0.05, 10).square() + (self.nu() * (1 - quality.double())[..., None, None]).square()
        if level is not None:
            v = (v @ self.turn.T)[..., None, :] - self.follow(level)
            mean, var = mean[..., None, :, :], var[..., None, :, :]
        return -0.5 * ((v[..., None, :] - mean).square() / var + var.log() + math.log(2 * math.pi)).sum(-1)

    @torch.no_grad()
    def start_decoder(self, rows):
        """Closed-form start from the fit tools, each with equal weight. rows, one dictionary per tool: v [N, 16], pattern
        [N], gamma [N, 4] state posterior, level [N] expected wear and wear [N] measured wear (NaN where none), in SDs."""
        w = torch.cat([torch.full((len(r["v"]),), 1.0 / max(1, len(r["v"])), dtype=torch.float64) for r in rows])
        v, pattern, gamma, level, wear = (torch.cat([r[k] for r in rows]) for k in ("v", "pattern", "gamma", "level", "wear"))
        v, level = v.double(), level.double()
        if self.decoder == "factored":
            on = wear.isfinite()
            if not on.any():
                raise ValueError("no measured wear: the direction that follows it is not defined")
            p = w[on] / w[on].sum()
            x, y = v[on] - p @ v[on], wear[on].double() - p @ wear[on].double()
            a = torch.linalg.solve((x * p[:, None]).T @ x + 0.1 * torch.eye(v.shape[1], dtype=torch.float64), x.T @ (p * y))
            u = a / a.norm() - torch.eye(v.shape[1], dtype=torch.float64)[0]
            if u.norm() > 1e-12:  # the reflection that carries this direction to the first axis
                self.turn.copy_(torch.eye(len(u), dtype=torch.float64) - 2 * torch.outer(u, u) / u.square().sum())
            square = self.turn.square().T
            self.mean.copy_(self.mean @ self.turn.T), self.offset.copy_(self.offset @ self.turn.T)
            self.log_sd.copy_(0.5 * (self.log_sd.exp().square() @ square).log())
            if self.inflate:
                self.spread.copy_(torch.logit(((self.nu().square() @ square).sqrt() / 2).clamp(1e-6, 1 - 1e-6)))
        z = v @ self.turn.T - self.offset[(pattern - 1).clamp_min(0)]
        g = gamma * w[:, None]
        mass = g.sum(0).clamp_min(1e-12)
        middle, centre = (g * level[:, None]).sum(0) / mass, g.T @ z / mass[:, None]
        dl, dz = level[:, None] - middle, z[:, None, :] - centre  # [N, 4], [N, 4, 16]: within each state
        slope = (g[..., None] * dl[..., None] * dz).sum((0, 1)) / ((g * dl.square()).sum() + 0.1 * g.sum())
        self.slope.copy_(slope[: len(self.slope)])
        self.mean -= self.follow(middle)
