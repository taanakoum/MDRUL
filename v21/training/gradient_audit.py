"""Do the tasks pull shared parameters in different directions (handbook 10.4)? Measured before clipping; PCGrad on request."""
import torch

GROUPS = dict(quality=("integrity", "robust"), wear=("progression", "state_wear", "classes", "order"),
              prognosis=("nll", "risk", "revision", "tilt", "correction"), transition=("sequence",))
OWN = ("experts.", "tilt.", "free_gate.", "state_wear.", "classes.")  # heads that serve a single task


def shared(net):
    return [(n, p) for n, p in net.named_parameters() if p.requires_grad and not n.startswith(OWN)]


def gradients(net, terms, weights):
    """{task: flat gradient on the shared parameters}; tasks without support are left out."""
    names, out = shared(net), {}
    params = [p for _, p in names]
    for task, members in GROUPS.items():
        value = [weights[k] * terms[k] for k in members if terms.get(k) is not None and weights.get(k)]
        value = sum(value) if value else None
        if value is None or not value.requires_grad:
            continue
        g = torch.autograd.grad(value, params, retain_graph=True, allow_unused=True)
        out[task] = torch.cat([(torch.zeros_like(p) if v is None else v).double().flatten() for v, p in zip(g, params)])
    return out


def conflicts(net, terms, weights):
    """Norm of each task's gradient and the cosine between each pair, over the parameters both of them reach."""
    g, out = gradients(net, terms, weights), {}
    tasks = list(g)
    for i, a in enumerate(tasks):
        out[f"norm_{a}"] = float(g[a].norm())
        for b in tasks[i + 1:]:
            both = (g[a] != 0) & (g[b] != 0)
            out[f"cosine_{a}_{b}"] = float(torch.nn.functional.cosine_similarity(g[a][both], g[b][both], 0)) if both.any() else None
    return out


def projected(net, terms, weights):
    """Zero in value; its gradient replaces the sum of the task gradients on the shared parameters by the average of their
    projections, tasks in random order. The likelihood of the measurements is no task here: it reaches only the state model."""
    g = {k: v for k, v in gradients(net, terms, weights).items() if k != "transition"}
    if len(g) < 2:
        return torch.zeros((), dtype=torch.float64)
    names = list(g)
    order = {a: [b for b in (names[i] for i in torch.randperm(len(names)).tolist()) if b != a] for a in names}
    delta, out, at = project(g, order) - sum(g.values()), 0.0, 0
    for _, p in shared(net):
        d = delta[at: at + p.numel()].view_as(p).to(p.dtype)
        out, at = out + (d * (p - p.detach())).sum().double(), at + p.numel()
    return out


def project(g, order, eps=1e-12):
    """PCGrad: each task's gradient without its component against the other tasks' original gradients. g {task: vector};
    order {task: other tasks in random order}. Returns the average."""
    out = []
    for a, v in g.items():
        x = v.clone()
        for b in order[a]:
            dot = x @ g[b]
            if dot < 0:
                x = x - dot * g[b] / (g[b] @ g[b] + eps)
        out.append(x)
    return torch.stack(out).mean(0)
