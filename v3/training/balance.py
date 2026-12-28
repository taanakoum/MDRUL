"""Two ways of weighing losses that pull on the same representation (V3 handbook 10, "Adaptive optimization experiment"; study N12).

GradNorm learns four positive weights so that groups that lag behind get larger gradients. The projection rule removes from each group's
gradient the part that works against another group. Both act on the parameters that several groups share, and only while those learn (P9b)."""
import numpy as np
import torch
from torch.nn import functional as F

GROUPS = dict(representation=("divergence", "innovation"), state=("sequence", "path", "progression", "classes", "state_wear", "order"),
              prognosis=("mix", "neural", "risk", "moments", "routing", "revision", "agreement"), robustness=("robust", "integrity", "diversity"))
SHARED = ("ref.adapters.", "ref.factors.", "ref.attention.", "ref.bottleneck.", "ref.bridge.", "graph.", "memory.", "encoders.")
POWER, RATE = 1.5, 1e-3


def grouped(terms, weights):
    out = {}
    for name, members in GROUPS.items():
        rows = [weights[k] * terms[k] for k in members if terms.get(k) is not None and weights.get(k)]
        if rows:
            out[name] = sum(rows)
    left = set(k for k, v in terms.items() if v is not None and weights.get(k)) - {k for m in GROUPS.values() for k in m}
    if left:
        raise KeyError(f"terms without a group: {sorted(left)}")
    return out


def gradients(value, params):
    got = torch.autograd.grad(value, params, retain_graph=True, allow_unused=True)
    return [torch.zeros_like(p) if g is None else g for g, p in zip(got, params)]


def dot(a, b):
    return float(sum((x.double() * y.double()).sum() for x, y in zip(a, b)))


def combine(course, terms, weights, name, record):
    groups = grouped(terms, weights)
    params = [p for n, p in course.net.named_parameters() if p.requires_grad and n.startswith(SHARED)]
    groups = {k: v for k, v in groups.items() if v.requires_grad}
    total = sum(groups.values())
    if not params or len(groups) < 2:
        return total, record
    grads = {k: gradients(v, params) for k, v in groups.items()}
    size = {k: max(dot(g, g), 0.0) ** 0.5 for k, g in grads.items()}
    keys = list(groups)
    for i, a in enumerate(keys):
        record[f"size_{a}"] = size[a]
        for b in keys[i + 1:]:
            record[f"cosine_{a}_{b}"] = dot(grads[a], grads[b]) / (size[a] * size[b] + 1e-12)
    if course.how.combine == "gradnorm":
        w = balance(course.weighing.setdefault(name, {}), {k: float(v.detach()) for k, v in groups.items()}, size)
        record.update({f"weight_{k}": v for k, v in w.items()})
        return sum(w[k] * v for k, v in groups.items()), record
    if course.how.combine == "project":
        want = project(grads, np.random.default_rng([course.seed, 71, course.weighing.setdefault(name, {}).get("count", 0)]))
        course.weighing[name]["count"] = course.weighing[name].get("count", 0) + 1
        plain = [sum(g[i] for g in grads.values()) for i in range(len(params))]
        return total + sum(((g - h).detach() * p).sum() for g, h, p in zip(want, plain, params)) - sum(((g - h) * p).sum().detach() for g, h, p in zip(want, plain, params)), record
    raise ValueError(course.how.combine)


def balance(state, value, size):
    """One step on the weights: |w_j g_j - mean(w g) r_j^1.5| with the target held still, r the relative progress of a group. state keeps
    the weights, the first losses and the optimizer's two running means."""
    keys = list(value)
    positive = {k: float(F.softplus(torch.tensor(value[k], dtype=torch.float64))) for k in keys}  # a log score may be negative
    for k in keys:
        state.setdefault("first", {}).setdefault(k, positive[k])
        state.setdefault("weight", {}).setdefault(k, 1.0)
        state.setdefault("m", {}).setdefault(k, 0.0), state.setdefault("v", {}).setdefault(k, 0.0)
    state["t"] = state.get("t", 0) + 1
    ratio = {k: positive[k] / state["first"][k] for k in keys}
    mean_ratio = sum(ratio.values()) / len(keys)
    g = {k: state["weight"][k] * size[k] for k in keys}
    mean = sum(g.values()) / len(keys)
    for k in keys:
        d = size[k] * float(np.sign(g[k] - mean * (ratio[k] / mean_ratio) ** POWER))
        state["m"][k] = 0.9 * state["m"][k] + 0.1 * d
        state["v"][k] = 0.999 * state["v"][k] + 0.001 * d * d
        move = state["m"][k] / (1 - 0.9 ** state["t"]) / ((state["v"][k] / (1 - 0.999 ** state["t"])) ** 0.5 + 1e-8)
        state["weight"][k] = max(1e-3, state["weight"][k] - RATE * move)
    total = sum(state["weight"][k] for k in keys)
    for k in keys:
        state["weight"][k] *= len(keys) / total
    return {k: state["weight"][k] for k in keys}


def project(grads, rng):
    """Mean over the groups of their gradients after removing, in random order, what conflicts with the other groups' gradients."""
    keys, out = list(grads), None
    for a in keys:
        g = [x.clone() for x in grads[a]]
        for b in rng.permutation([k for k in keys if k != a]):
            inner = dot(g, grads[b])
            if inner < 0:
                size = dot(grads[b], grads[b]) + 1e-12
                g = [x - inner / size * y for x, y in zip(g, grads[b])]
        out = g if out is None else [x + y for x, y in zip(out, g)]
    return [x / len(keys) for x in out]
