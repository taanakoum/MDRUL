"""Generative wear process and the two alternative path samplers (V3 handbook 7, V3.7c).

Wear is counted in units of the fit wear scale, time in 100 cutting seconds. A path keeps one speed node for its whole length,
its phase is simulated with the learned generator, and no future observation enters anywhere. Damage (`level`) never falls;
a noisy reading of it may."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from v3.distributions import spline
from v3.dynamics.neural_generator import mlp

KINDS = ("full", "deterministic", "diffusion", "jumps")
MOST_JUMPS = 24


def gauss(x, mean, sd):
    return -0.5 * ((x - mean) / sd).square() - sd.log() - 0.5 * math.log(2 * math.pi)


def kl(mean_q, sd_q, mean_p, sd_p):
    return (sd_p.log() - sd_q.log() + (sd_q.square() + (mean_q - mean_p).square()) / (2 * sd_p.square()) - 0.5).mean(-1)


class WearProcess(nn.Module):
    """latent 16, rate and jump law from 37 -> 96 -> 64 -> 36; observation 33 -> 32 -> 2."""

    def __init__(self, kind="full", rate=0.05):
        """rate: median fit rate in wear scales per 100 s, where the drift of a new process starts."""
        super().__init__()
        if kind not in KINDS:
            raise ValueError(kind)
        self.kind = kind
        self.prior, self.posterior = mlp(114, 64, 32), mlp(116, 64, 32)
        self.step, self.look = mlp(37, 96, 64, 36), mlp(33, 32, 2)
        with torch.no_grad():
            for net in (self.step, self.look):
                net[-1].weight *= 0.01
            for net in (self.prior, self.posterior):
                net[-1].weight *= 0.1
            b = self.step[-1].bias
            b[16:32] = -4.0
            b[32], b[33], b[34], b[35] = math.log(math.expm1(max(rate, 1e-4))), -5.0, -3.0, 0.0
            self.look[-1].bias[1] = math.log(math.expm1(0.1))

    def latent(self, net, x):
        m, s = net(x).chunk(2, -1)
        return m, 0.02 + F.softplus(s)

    def coefficients(self, z, macro, context, node):
        """macro [..., 4] one-hot, context [..., 16], node [...]. Returns drift, noise, rate and the jump law per 100 s."""
        out = self.step(torch.cat((macro.to(z.dtype), context, z, node[..., None].to(z.dtype)), -1))
        rate, shock = F.softplus(out[..., 32]), F.softplus(out[..., 33])
        noise = 0.001 + F.softplus(out[..., 16:32])
        if self.kind in ("deterministic", "jumps"):
            noise = noise * 0
        if self.kind in ("deterministic", "diffusion"):
            shock = shock * 0
        return dict(drift=out[..., :16], noise=noise, rate=rate, shock=shock, size=out[..., 34], spread=0.02 + 0.98 * torch.sigmoid(out[..., 35]))

    def reading(self, z, context, level):
        """Shift and spread of a normal reading of `level`, before the offset of its location."""
        out = self.look(torch.cat((z, context, level[..., None]), -1))
        return 0.05 * torch.tanh(out[..., 0]), 0.01 + F.softplus(out[..., 1])


def jumps(count, size, spread, noise):
    """Sum of `count` lognormal jumps; noise [..., MOST_JUMPS]. Returns the single jumps too."""
    j = torch.arange(noise.shape[-1])
    each = torch.exp(size[..., None] + spread[..., None] * noise) * (j < count[..., None])
    return each.sum(-1), each


def rollout(process, start, context, times, phase_step=None, draws=None, posterior=None, threshold=None):
    """Simulates N paths per forecast.

    start: h [B, 96], context [B, 16], wear [B] (scales), nodes [B, N] speed of each path, phase [B, N] (0 to 7).
    context [B, S, 16] or None: the settings of each step (a declared schedule); None holds the last ones.
    times [B, S]: ends of the steps, 100 s, increasing; readings are taken there.
    phase_step(phase, level, delta, s) -> [B, N, 8] probabilities of the phase after the step.
    draws: uniform and normal numbers, so that counterfactuals can share them. posterior: extra inputs [B, 2] of the training
    posterior. threshold [B] in scales: also returns the first crossing inside each path.
    Returns readings' laws, levels, phases and the log-probability of the discrete draws."""
    h, wear, nodes, phase = start["h"], start["wear"], start["nodes"], start["phase"]
    b, n = nodes.shape
    steps = times.shape[1]
    draws = draws or noise(b, n, steps)
    wide = lambda x: x[:, None].expand(b, n, *x.shape[1:])  # noqa: E731
    given = torch.cat((wide(h), wide(start["context"]), nodes[..., None].to(h.dtype), wide(wear)[..., None].to(h.dtype)), -1)
    mean, sd = process.latent(process.prior, given)
    cost = None
    if posterior is not None:
        mq, sq = process.latent(process.posterior, torch.cat((given, wide(posterior).to(h.dtype)), -1))
        cost = kl(mq, sq, mean, sd).mean(-1)
        mean, sd = mq, sq
    z, level = mean + sd * draws["latent"].to(h.dtype), wide(wear).to(h.dtype)
    macro_of = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
    absorbed = torch.where(phase == 7, 0.0, math.inf).double()
    crossed = None if threshold is None else torch.where(level >= threshold[:, None], 0.0, math.inf).double()
    last_state = macro_of[phase.clamp(max=6)]
    log_p, before = torch.zeros(b, n, dtype=torch.float64), torch.zeros(b, dtype=torch.float64)
    out = dict(level=[], mean=[], sd=[], phase=[], count=[], rate=[], jump_rate=[])
    for s in range(steps):
        delta = (times[:, s] - before)[:, None].expand(b, n)
        d = delta.to(h.dtype)
        c = wide(start["context"] if context is None else context[:, s])
        k = process.coefficients(z, F.one_hot(last_state, 4), c, nodes)
        z = z + d[..., None] * k["drift"] + d[..., None].sqrt() * k["noise"] * draws["diffusion"][:, :, s].to(h.dtype)
        mean_count = (d * k["shock"]).double()
        count = torch.poisson(mean_count.detach(), generator=draws.get("generator")).clamp(max=MOST_JUMPS) if "count" not in draws else number(mean_count.detach(), draws["count"][:, :, s])
        if process.kind in ("full", "jumps"):
            log_p = log_p + torch.special.xlogy(count, mean_count) - mean_count - torch.lgamma(count + 1)
        jump, each = jumps(count, k["size"], k["spread"], draws["jump"][:, :, s].to(h.dtype))
        if threshold is not None:
            at = first_crossing(level, d * k["rate"], each, draws["when"][:, :, s].to(h.dtype), count, threshold[:, None].to(h.dtype))
            crossed = torch.where(crossed.isinf() & at.isfinite(), before[:, None] + delta * at.double(), crossed)
        level = level + d * k["rate"] + jump
        if phase_step is not None:
            p = phase_step(phase, level, delta, s)
            edge = torch.cumsum(p.detach(), -1)
            new = (draws["phase"][:, :, s, None] > edge).sum(-1).clamp(max=7)
            log_p = log_p + torch.log(p.gather(-1, new[..., None])[..., 0].clamp_min(1e-300))
            absorbed = torch.where((new == 7) & absorbed.isinf(), times[:, s, None], absorbed)
            phase = new
            last_state = torch.where(new < 7, macro_of[new.clamp(max=6)], last_state)
        shift, spread = process.reading(z, c, level)
        for name, x in dict(level=level, mean=level + shift, sd=spread, phase=phase, count=count, rate=k["rate"], jump_rate=k["shock"]).items():
            out[name].append(x)
        before = times[:, s]
    out = {k: torch.stack(v, 2) for k, v in out.items()}
    return dict(out, log_p=log_p, kl=cost, absorbed=absorbed, crossed=crossed, noise=draws["reading"], nodes=nodes, latent=draws["latent"])


def number(mean, u):
    """Poisson numbers up to MOST_JUMPS by their distribution function, from uniform numbers that forecasts can share."""
    k = torch.arange(MOST_JUMPS, dtype=torch.float64)
    p = torch.exp(torch.special.xlogy(k, mean[..., None]) - mean[..., None] - torch.lgamma(k + 1))
    return (u[..., None] > p.cumsum(-1)).sum(-1).double()


def noise(b, n, steps, generator=None):
    normal = lambda *s: torch.randn(*s, generator=generator)  # noqa: E731
    uniform = lambda *s: torch.rand(*s, generator=generator, dtype=torch.float64)  # noqa: E731
    return dict(latent=normal(b, n, 16), diffusion=normal(b, n, steps, 16), jump=normal(b, n, steps, MOST_JUMPS), when=uniform(b, n, steps, MOST_JUMPS),
                phase=uniform(b, n, steps), reading=normal(b, n, steps), generator=generator)


def first_crossing(level, smooth, each, when, count, threshold):
    """Fraction of the step at which level + smooth t + jumps first reaches the threshold; infinite if it does not. Jumps fall
    at uniform times given their number, the drift is linear in between."""
    on = torch.arange(each.shape[-1]) < count[..., None]
    order = torch.where(on, when, 2.0).argsort(-1)
    t = torch.where(on, when, 1.0).gather(-1, order)
    size = each.gather(-1, order)
    need = threshold - level
    before = torch.cumsum(size, -1) - size                     # jumps already made when the j-th one comes
    t0 = torch.cat((torch.zeros_like(t[..., :1]), t), -1)      # pieces between jumps
    t1 = torch.cat((t, torch.ones_like(t[..., :1])), -1)
    have = torch.cat((before, size.sum(-1, keepdim=True)), -1)
    ramp = (need[..., None] - have) / smooth.clamp_min(1e-30)[..., None]
    glide = torch.where((ramp <= t1) & (ramp >= t0), ramp, math.inf)
    glide = torch.where((ramp < t0) & (t0 <= t1), t0, glide)   # reached by the jump that starts this piece
    return torch.where(need <= 0, 0.0, glide.amin(-1))


# ---- losses --------------------------------------------------------------------------------------------------------------
def distance(a, b, on):
    """Mean-square distance over the observed coordinates; [..., S]. Zero has a zero gradient."""
    d = ((a - b).square() * on).sum(-1) / on.sum(-1).clamp_min(1)
    return torch.sqrt(torch.where(d > 0, d, 1.0)) * (d > 0)


def energy(x, y, on):
    """x [B, N, S], y and on [B, S] -> the score [B] with disjoint pairs, and the share each path has in it [B, N]."""
    n = x.shape[1] // 2 * 2
    x, near = x[:, :n], None
    near = distance(x, y[:, None], on[:, None])
    apart = distance(x[:, 0::2], x[:, 1::2], on[:, None])
    each = (near - apart.repeat_interleave(2, 1)) / n
    return near.mean(1) - 0.5 * apart.mean(1), each


def energy_all_pairs(x, y, on):
    """The same with every pair of paths, for evaluation."""
    n = x.shape[1]
    near = distance(x, y[:, None], on[:, None]).mean(1)
    apart = torch.stack([distance(x, x[:, [i]], on[:, None]).sum(1) for i in range(n)]).sum(0)
    return near - apart / (2 * n * (n - 1))


def reading_nll(paths, offset, y, on):
    """Minus log of the equal mixture of the per-path densities, averaged over the observed horizons: [B]."""
    log_p = gauss(y[:, None], paths["mean"] + offset[:, None], paths["sd"])
    mix = torch.logsumexp(log_p.double(), 1) - math.log(log_p.shape[1])
    return -(mix * on).sum(-1) / on.sum(-1).clamp_min(1)


class Baseline(nn.Module):
    """Running mean of a sampled cost, never differentiated."""

    def __init__(self, decay=0.95):
        super().__init__()
        self.decay = decay
        self.register_buffer("value", torch.zeros((), dtype=torch.float64))
        self.register_buffer("seen", torch.zeros((), dtype=torch.long))

    def forward(self, cost):
        """cost [...] detached -> cost minus the mean of earlier costs; then learns from it."""
        out = cost.detach() - self.value
        w = max(1 - self.decay, 1 / (int(self.seen) + 1))
        self.value.mul_(1 - w).add_(w * cost.detach().double().mean())
        self.seen += 1
        return out


def score_gradient(cost, log_p):
    """Zero in value; its gradient is (cost) grad log p of the discrete draws."""
    g = cost.detach() * log_p
    return (g - g.detach()).sum()


def path_loss(paths, offset, y, on, last, base_energy, base_reading, aux=None):
    """L_path per forecast, averaged: ES + 0.2 L_read + 0.01 KL + 0.1 L_inc, with the score-function terms of the discrete draws.

    y, on [B, S]: readings in wear scales at the times of `paths`; offset [B, S]: their location's offset. last: [B, S] previous
    reading at the same location (NaN without one) with its own offset removed, and the level then. aux: paths under the
    training posterior, whose reading term counts a tenth."""
    draws = paths["mean"] + offset[:, None] + paths["sd"] * paths["noise"].to(paths["mean"].dtype)
    es, each = energy(draws, y, on)
    some = on.any(-1)
    n = each.shape[1]
    nll = reading_nll(paths, offset, y, on)
    out = dict(energy=es[some].double().mean(), reading=nll[some].mean())
    loss = out["energy"] + 0.2 * out["reading"]
    if paths["log_p"].requires_grad:
        k = 1.0 / int(some.sum())
        loss = loss + k * score_gradient(base_energy(each[some] * n) / n, paths["log_p"][:, :n][some])
        loss = loss + 0.2 * k * score_gradient(base_reading(nll[some])[:, None], paths["log_p"][some])
    known = on & last["reading"].isfinite()
    if known.any():
        change = paths["level"].mean(1) - last["level"]
        want = (y - offset - last["reading"]).nan_to_num(0.0)
        inc = F.huber_loss(change / last["scale"], want.to(change.dtype) / last["scale"], reduction="none")
        out["increment"] = inc[known].double().mean()
        loss = loss + 0.1 * out["increment"]
    if aux is not None:
        out["kl"], out["auxiliary"] = aux["kl"][some].double().mean(), reading_nll(aux, offset, y, on)[some].mean()
        loss = loss + 0.01 * out["kl"] + 0.1 * out["auxiliary"]
    return loss, {k: float(v.detach()) for k, v in out.items()}


# ---- alternative samplers ------------------------------------------------------------------------------------------------
class Autoregressive(nn.Module):
    """Positive log increments one after the other: GRU(35, 64) and an eight-bin spline per step."""

    def __init__(self):
        super().__init__()
        self.first, self.cell, self.out = mlp(96, 64), nn.GRUCell(35, 64), mlp(64, spline.width(8), zero=True)
        self.register_buffer("mean", torch.zeros((), dtype=torch.float64))
        self.register_buffer("sd", torch.ones((), dtype=torch.float64))

    def _next(self, state, latent, context, previous, gap, node):
        x = torch.cat((latent, context, torch.stack((previous, torch.log(gap), node), -1).to(latent.dtype)), -1)
        return self.cell(x, state)

    def log_prob(self, h, latent, context, gaps, node, y):
        """y [N, T] log increments (100 s units inside `gaps`) -> [N]."""
        state, previous, total = self.first(h), torch.zeros_like(y[:, 0]), 0.0
        for t in range(y.shape[1]):
            state = self._next(state, latent, context, previous, gaps[:, t], node)
            e, slope = spline.inverse(spline.knots(self.out(state)), ((y[:, t] - self.mean) / self.sd)[:, None])
            total = total + (gauss(e, torch.zeros_like(e), torch.ones_like(e)) - slope)[:, 0] - self.sd.log()
            previous = y[:, t].exp()
        return total

    @torch.no_grad()
    def sample(self, h, latent, context, gaps, node, noise):
        state, previous, out = self.first(h), torch.zeros(len(h), dtype=torch.float64), []
        for t in range(gaps.shape[1]):
            state = self._next(state, latent, context, previous, gaps[:, t], node)
            y = self.mean + self.sd * spline.forward(spline.knots(self.out(state)), noise[:, [t]].double())[0][:, 0]
            out.append(y)
            previous = y.exp()
        return torch.stack(out, 1)


class FlowMatching(nn.Module):
    """Four log increments at once, moved from noise along a learned velocity: input 4 + 4 + 96 + 16 + 8 = 128, four residual blocks."""

    def __init__(self):
        super().__init__()
        self.enter, self.leave = mlp(128, 128), mlp(128, 4, zero=True)
        self.blocks = nn.ModuleList(nn.Sequential(nn.LayerNorm(128), mlp(128, 128, 128)) for _ in range(4))
        self.register_buffer("mean", torch.zeros((), dtype=torch.float64))
        self.register_buffer("sd", torch.ones((), dtype=torch.float64))

    def velocity(self, x, t, h, context, gaps):
        w = 2 * math.pi * t[:, None] * torch.tensor([1.0, 2.0, 4.0, 8.0])
        z = self.enter(torch.cat((x, torch.log(gaps).to(x.dtype), h, context, w.sin(), w.cos()), -1).to(h.dtype))
        for block in self.blocks:
            z = z + block(z)
        return self.leave(z)

    def loss(self, y, h, context, gaps, t, e):
        """y [N, 4]; t [N] uniform; e [N, 4] normal."""
        y = ((y - self.mean) / self.sd).to(h.dtype)
        x = (1 - t[:, None]) * e + t[:, None] * y
        return (self.velocity(x, t, h, context, gaps) - (y - e)).square().mean()

    @torch.no_grad()
    def sample(self, h, context, gaps, e, steps=32):
        x, dt = e.to(h.dtype), 1.0 / steps
        for i in range(steps):
            t = torch.full((len(h),), i * dt)
            half = x + dt / 2 * self.velocity(x, t, h, context, gaps)
            x = x + dt * self.velocity(half, t + dt / 2, h, context, gaps)
        return self.mean + self.sd * x.double()
