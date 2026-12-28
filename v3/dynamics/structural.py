"""Branch S (V3 handbook 8, "Three independent branches"): when does simulated wear first cross the limit that ends a tool's life?

The branch may answer only where the endpoint is such a crossing. A source says so by `wear_limit_um`. Where the endpoint was fitted after the
recording (Nonastreda) or is only the end of the recording (MATWI as released) the branch has no weight and no gradient; its forecast against a
stand-in limit is kept beside the published one as a diagnostic, never inside it.

The law comes from paths of the learned wear process, started at the joint posterior of speed and phase: bins of 100 s up to 12,800 s and an
exponential tail. All forecasts share their random numbers, so two of them differ by what the model knows and by nothing else, and packet by
packet gives what a whole pass gives. No gradient passes through a simulation."""
import math

import numpy as np
import torch
from torch.nn import functional as F

from data.endpoints import WEAR_UM
from v3.distributions.law import Histogram
from v3.dynamics.neural_generator import advance
from v3.dynamics.stochastic_dynamics import first_crossing, jumps, noise, number

BINS, WIDTH_S, PSEUDO, SEED = 128, 100.0, 0.5, 424
CHUNK = 32, 256   # forecasts simulated at once, on a processor and on a card


def limit(role):
    """The wear in micrometres whose first crossing is the endpoint of this data, or None."""
    um = getattr(role.source, "wear_limit_um", None)
    return None if um is None else float(um)


def active(course):
    """Does S answer in this arm on this data? Asked of a course or of its facts alone."""
    return "S" in course.settings.branches and course.settings.anchored and course.how.trajectory != "none" and limit(course.role) is not None


def answering(course):
    """The branches of an arm that may answer on its endpoint, in the order P, N, S. Asked of a course or of its facts alone."""
    s = course.settings
    return "".join(b for b in "PNS" if b in s.branches and (b != "P" or s.anchored) and (b != "S" or active(course)))


def excess(role):
    """Mean life beyond the last bin among the fit tools, at least 100 s; 1,000 s where none got that far."""
    beyond = [t - BINS * WIDTH_S for t in role.lives if t > BINS * WIDTH_S]
    return max(100.0, float(np.mean(beyond))) if beyond else 1000.0


@torch.no_grad()
def first_passage(course, w, paths, steps, seed, threshold):
    """[n, paths] when simulated wear first reaches `threshold` (scales), in steps of 100 s: 0 where it is over it now, infinite where it does not
    within `steps`. The same paths as `course.simulate(..., common=True)`; one that has crossed is not followed any further."""
    process, g, n = course.wear, torch.Generator().manual_seed(int(seed)), len(w["h"])
    p = w["log_w"].exp()
    d, j = p.shape[1:]
    u = torch.rand(1, paths, 1, generator=g, dtype=torch.float64) * p.sum((1, 2))[:, None, None]
    drawn = (u > p.flatten(1).cumsum(-1)[:, None]).sum(-1).clamp(max=d * j - 1)
    draws = {k: v[0] for k, v in noise(1, paths, steps, g).items() if torch.is_tensor(v)}
    uniform = torch.rand(1, paths, steps, generator=g, dtype=torch.float64)[0]
    out = torch.where(w["common"][:, None] >= threshold, 0.0, math.inf).double().repeat(1, paths)
    row, path = out.isinf().nonzero().unbind(1)                              # the paths that are still below
    if not len(row):
        return out
    h = w["h"]
    speed, shift = w["speed"].gather(1, drawn // j), w["shift"].gather(1, (drawn // j)[..., None].expand(-1, -1, 4))
    speed, shift, phase, level = speed[row, path], shift[row, path], (drawn % j)[row, path], w["common"][row].to(h.dtype)
    mean, sd = process.latent(process.prior, torch.cat((h[row], w["context"][row], speed[:, None].to(h.dtype), level[:, None]), -1))
    z, macro_of = mean + sd * draws["latent"][path].to(h.dtype), torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
    state = macro_of[phase.clamp(max=6)]
    for s in range(steps):
        k = process.coefficients(z, F.one_hot(state, 4), w["context"][row], speed)
        z = z + k["drift"] + k["noise"] * draws["diffusion"][path, s].to(h.dtype)
        count = number(k["shock"].double(), uniform[path, s])
        jump, each = jumps(count, k["size"], k["spread"], draws["jump"][path, s].to(h.dtype))
        at = first_crossing(level, k["rate"], each, draws["when"][path, s].to(h.dtype), count, torch.full_like(level, threshold))
        done = at.isfinite()
        out[row[done], path[done]] = s + at[done].double()
        go = ~done
        if not go.any() or s + 1 == steps:
            break
        row, path, z, speed, shift, phase, state, level = (v[go] for v in (row, path, z, speed, shift, phase, state, level + k["rate"] + jump))
        q = course.path_generator(h[row], w["context"][row], level, speed, F.one_hot(macro_of[phase], 4).double(), w["controls"][row], shift)
        q = advance(F.one_hot(phase, 8).double(), q, torch.full((len(row),), WIDTH_S, dtype=torch.float64))
        phase = (draws["phase"][path, s, None] > torch.cumsum(q, -1)).sum(-1).clamp(max=7)
        state = torch.where(phase < 7, macro_of[phase.clamp(max=6)], state)
    return out


@torch.no_grad()
def crossings(course, o, on, limit_um, paths, bins=BINS, seed=SEED):
    """counts [Q, bins + 1] of paths by the bin of their first crossing after now, the last for none; past [Q], share of paths that are over the
    limit already. on [B, L]: the forecasts."""
    from v3 import device

    st, scale, (k, j) = o["state"], course.facts["wear_sd"], on.nonzero().unbind(1)
    who, q = course.who(o, len(on)), len(k)
    pick = lambda v: v.expand(*on.shape, *v.shape[2:])[k, j]  # noqa: E731
    w = dict(h=st["slow"][k, j], context=st["context"][k, j], common=st["common"][k, j] / scale, log_w=st["log_w"][k, j], controls=st["told"][k, j, :3], speed=pick(who["speed"]),
             shift=pick(who["shift"]))
    counts, past, size = [], [], device.batch(*CHUNK)
    for lo in range(0, q, size):
        got = first_passage(course, {n: v[lo: lo + size] for n, v in w.items()}, paths, bins, seed, limit_um / scale)
        place = torch.where(got.isinf(), float(bins), torch.ceil(got).clamp(1, bins) - 1).long()
        over = got <= 0
        counts.append(torch.zeros(len(got), bins + 1, dtype=torch.float64).scatter_add_(1, place, (~over).double()))
        past.append(over.double().mean(1))
    if not counts:
        return torch.zeros(0, bins + 1, dtype=torch.float64), torch.zeros(0, dtype=torch.float64)
    return torch.cat(counts), torch.cat(past)


def law(course, counts, pseudo=PSEUDO):
    return Histogram.from_counts(counts, pseudo, excess_s=excess(course.role))


def branch(course, o, on, limit_um=None):
    """dict(S: law of the first crossing that is still to come, s_use [Q]: is there any path left to say it, s_past [Q])."""
    counts, past = crossings(course, o, on, limit(course.role) if limit_um is None else limit_um, course.how.structural_paths)
    return dict(S=law(course, counts), s_use=counts.sum(-1) > 0, s_past=past, s_counts=counts)


def disagreement(course, laws, o, on):
    """([Q] mean squared distance over `how.agree_at` between the published risk and that of simulated wear, which gets no gradient; [Q] which forecasts
    count: those with a path that is still below the limit). Handbook 8.10."""
    at = course.how.agree_at
    if any(h % WIDTH_S or h <= 0 for h in at):
        raise ValueError(f"horizons are whole steps of {WIDTH_S:g} s: {at}")
    bins = int(max(at) // WIDTH_S)
    counts, _ = crossings(course, o, on, limit(course.role) or WEAR_UM, course.how.structural_paths, bins)
    left = counts.sum(-1)
    risk = counts.cumsum(-1)[:, [int(h // WIDTH_S) - 1 for h in at]] / left.clamp_min(1.0)[:, None]
    mine = laws["mix"].cdf(torch.tensor(at, dtype=torch.float64).expand(len(left), -1))
    return (mine - risk).square().mean(-1), left > 0


def diagnostic(course, o, on):
    """What is reported beside a forecast in which S has no part, and how much of it rests on choices: the mass beyond the last bin, a smaller
    pseudo-count, a horizon twice as long. The stand-in limit is the 110 um to which the published endpoints were fitted."""
    um = limit(course.role) or WEAR_UM
    far, past = crossings(course, o, on, um, course.how.structural_paths, 2 * BINS)        # one simulation answers for both horizons
    counts = torch.cat((far[:, :BINS], far[:, BINS:].sum(1, keepdim=True)), 1)
    own = law(course, counts)
    n = lambda v: v.detach().double().numpy()  # noqa: E731
    return dict(s_log_mass=n(own.log_mass).astype(np.float32), s_excess=np.full(len(counts), float(own.excess)), s_past=n(past), s_tail=n(own.log_mass[:, -1].exp()), s_mean_s=n(own.mean()),
                s_mean_small_pseudo_s=n(law(course, counts, 0.01).mean()), s_mean_long_s=n(law(course, far).mean()), s_limit_um=np.full(len(counts), um))
