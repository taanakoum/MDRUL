"""One filter over tool speed and phase together (handbook 7.2, 7.6). Float64 throughout.

Mass is [batch, nodes, phases] and is normalized over both axes at once: normalizing each node separately would throw
away the evidence for its speed."""
from dataclasses import dataclass

import torch

from v21.models.phase_generator import exits, kernel

EXACT, CENSORED, INTERVAL = 1, 2, 3


@dataclass
class Filtered:
    prior: torch.Tensor      # [B, L, D, J] after the elapsed cutting time, before this event's measurement
    posterior: torch.Tensor  # [B, L, D, J]
    log_step: torch.Tensor   # [B, L] log probability of surviving the gap and of the measurement; zero where padded
    log_survival: torch.Tensor  # [B, L] its first part
    final: torch.Tensor      # [B, D, J] after the last real event


def initial(log_weight, phases, batch, start=None):
    """Every tool starts new: all mass in the first phase, unless a start distribution over phases is given."""
    first = torch.zeros(phases, dtype=torch.float64) if start is None else start.double()
    if start is None:
        first[0] = 1.0
    return (log_weight.exp()[:, None] * first).expand(batch, -1, -1)


def run(start, kernels, log_emission, state, fresh, valid):
    """start [B, D, J]; kernels [B, L, D, J, J]; log_emission [B, L, K] per macro state, or [B, L, D, K] where it also
    depends on the speed node; state [J] maps phase to state.

    fresh: events with a measurement. An event without one only lets time pass; a padded event does nothing."""
    if log_emission.ndim == 3:
        log_emission = log_emission[:, :, None]
    log_b = torch.where(fresh[..., None, None], log_emission.double(), 0.0)[..., state]
    top = log_b.amax((-1, -2)).detach()
    b = (log_b - top[..., None, None]).exp()
    mass, priors, posts, steps, survivals = start, [], [], [], []
    for i in range(valid.shape[1]):
        moved = torch.einsum("bdl,bdlj->bdj", mass, kernels[:, i])
        s = moved.sum((1, 2))
        prior = moved / s[:, None, None]
        joint = prior * b[:, i]
        z = joint.sum((1, 2))
        post = joint / z[:, None, None]
        on = valid[:, i]
        keep = on[:, None, None]
        prior, post = torch.where(keep, prior, mass), torch.where(keep, post, mass)
        log_s = torch.where(on, s.log(), 0.0)
        priors.append(prior)
        posts.append(post)
        survivals.append(log_s)
        steps.append(log_s + torch.where(on, z.log() + top[:, i], 0.0))
        mass = post
    out = Filtered(torch.stack(priors, 1), torch.stack(posts, 1), torch.stack(steps, 1), torch.stack(survivals, 1), mass)
    if not out.log_step.isfinite().all():
        raise ArithmeticError("the filter lost all probability mass: split the longest gaps or check the emission scale")
    return out


def tail(final, transient, kind, gap_s, lower_s, upper_s):
    """log probability (density per second for an exact end) of what follows the last event, summed over nodes first.

    final [B, D, J]; transient [B, D, J, J] under the settings known at the last event."""
    out = final.new_zeros(len(final))
    leave = exits(transient)

    def survive(t, on):
        return torch.einsum("bdj,bdjk->bdk", final[on], kernel(transient[on], t[:, None]))
    for code in (EXACT, CENSORED, INTERVAL):
        on = kind == code
        if not on.any():
            continue
        if code == EXACT:
            p = (survive(gap_s[on].double(), on) * leave[on]).sum((1, 2)) / 100
        elif code == CENSORED:
            p = survive(lower_s[on].double(), on).sum((1, 2))
        else:
            upper = upper_s[on].double()
            late = torch.where(upper.isfinite(), survive(torch.where(upper.isfinite(), upper, 0.0), on).sum((1, 2)), 0.0)
            p = survive(lower_s[on].double(), on).sum((1, 2)) - late
        out[on] = p.log()
    return out


def passage_survival(mass, transient, horizons_s):
    """P(no failure within h) from the state model alone, [..., H]; mass [..., D, J], transient [..., D, J, J]."""
    rows = [torch.einsum("...dj,...djk->...", mass, kernel(transient, torch.as_tensor(float(h)))) for h in horizons_s]
    return torch.stack(rows, -1)


def passage_mean(mass, transient):
    """Expected seconds to absorption, by a triangular solve."""
    one = torch.ones((*transient.shape[:-1], 1), dtype=transient.dtype)
    hours = torch.linalg.solve_triangular(-transient, one, upper=True)[..., 0]
    return 100 * (mass * hours).sum((-1, -2))


def speed_moments(mass, speeds):
    """Weight of each node, mean and variance of the speed."""
    p = mass.sum(-1)
    mean = (p * speeds).sum(-1)
    return p, mean, (p * (speeds - mean[..., None]).square()).sum(-1)
