"""Training views of the robustness arm: 50% untouched, 30% outages, 20% damaged recordings or photos (guide 6.4)."""
from dataclasses import replace

from wp05.replay import SUBSETS, Sampler, View

from data.endpoints import before_end
from data.events import deliver
from objectives.robustness import damaged_flags  # noqa: F401

HELD_OUT = {("force", "drift"), ("image", "obstruction")}  # never trained on; kept to test unfamiliar damage


def view(seed, digests, epoch, tool, families):
    """(view, sampler, damage) where damage is None or (family, level, first operation, length)."""
    sampler = Sampler(["robust", seed, *digests, epoch, tool])
    rng, eta = sampler.rng, min(1, (epoch + 1) / 5)
    policy = str(rng.choice(["feed", "physical"]))
    p = rng.random()
    if p < 0.3 * eta:
        mode = str(rng.choice(["permanent", "block", "packet"], p=[1 / 2, 1 / 3, 1 / 6]))
        return View(policy, mode, str(rng.choice(SUBSETS[:-1])) if mode == "permanent" else "FIT"), sampler, None
    if p < 0.5 * eta and families:
        family, level = families[int(rng.integers(len(families)))]
        return View(policy), sampler, (family, level, int(rng.integers(1, 20)), int(rng.choice([3, 5, 10, 60])))
    return View(policy), sampler, None


def damage(events, bank, first, length):
    """The same events with the readings of some operations replaced by their damaged versions."""
    return [replace(bank[e.key], query=e.query) if first <= e.op < first + length and e.key in bank else e for e in events]


def draw(fit, epoch, u):
    """(trace, clean trace). Both are the same object unless something was damaged."""
    families = sorted(k for k in fit.cohort.damaged if tuple(k[0].split("/")) not in HELD_OUT)
    v, sampler, spec = view(fit.seed, fit.digests, epoch, u, families)
    if spec is None:
        trace = fit.replay(u, v, sampler, train=True)
        return trace, trace
    events = damage(fit.cohort.events[u], fit.cohort.damaged[spec[:2]][u], *spec[2:])
    tail = fit.labels.tails[u]
    return deliver(before_end(events, tail), v), deliver(before_end(fit.cohort.events[u], tail), v)
