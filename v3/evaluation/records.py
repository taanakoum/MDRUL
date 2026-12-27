"""What a finished V3 network said about a tool, on disk (V3 handbook 11, 12; format of `v21.evaluation.records`). Never an outcome.

The published forecast has three parts, kept separately so that every claim can be checked from the file alone: the law N of the direct
branch as a table (`v3.distributions.table`), the physical law P as a lognormal, the weights of the branches; and beside them the law of an
endpoint that may lie behind. Scores read `law`, so a file is scored by what it holds and by nothing that the network knew besides."""
import numpy as np
import torch

from v3.distributions.law import Blend, Histogram, Lognormal, Mixture
from v3.distributions.table import Table, tabulate
from v3.dynamics import structural
from v3.models import routing
from v21.training.stages import resting

LEVELS = (0.05, 0.2, 0.5, 0.95)   # as `v21.evaluation.scores.QUANTILES`: 90% interval, action quantile, median


def branches(r):
    """{N, P, S}: the laws of the branches of a record; P is missing where the arm has none, S where no wear paths were simulated."""
    t = lambda k: torch.from_numpy(np.asarray(r[k], float))  # noqa: E731
    out = dict(N=Table(r["n_tail"], r["n_turn"]))
    if "p_mu" in r:
        out["P"] = Mixture(torch.zeros(len(r["p_mu"]), 1, dtype=torch.float64), Lognormal(t("p_mu")[:, None], t("p_sd")[:, None]))
    if "s_log_mass" in r:
        out["S"] = Histogram(torch.log_softmax(t("s_log_mass"), -1), float(r["s_excess"][0]) if len(r["s_excess"]) else 1000.0)
    return out


def law(r, which="mix"):
    """The published law of the remaining life at every forecast of a record, or that of one branch."""
    each = branches(r)
    if which not in ("mix", "exact"):
        return each[which]
    if "log_branch" not in r:
        return each["N"]
    weight = torch.from_numpy(np.asarray(r["log_branch"], float))
    whole = Blend([each[k] for k in "PNS"[: weight.shape[-1]]], weight)                  # S has a column only where it was allowed to answer
    return whole if which == "exact" else Table(**tabulate(whole))   # one table: every score of it is a sum over its own segments


def endpoint(r):
    """The part of the forecast that lies behind `now`, in the form of `routing.Endpoint`, or None for the arm that takes survival as verified."""
    return {k: torch.from_numpy(np.asarray(r[k], float)) for k in ("log_pi", "log_not", "alpha", "beta")} if "log_pi" in r else None


class Familiar:
    """How unusual an observation is for the fit tools: Mahalanobis distance per dimension with a covariance shrunk by Ledoit and Wolf's
    rule, each tool counting once (handbook 14). 1 is typical; NaN without a fresh measurement."""

    def __init__(self, course):
        from sklearn.covariance import ledoit_wolf

        rows = []
        for u in course.role.fit:
            x, o = course.frozen([course.item(u)])
            rows.append(o["z"][o["any"] & x["b"]["valid"]].double().numpy())
        self.center = np.mean([v.mean(0) for v in rows], 0)
        n = min(map(len, rows))
        even = np.concatenate([v[np.linspace(0, len(v) - 1, n).round().astype(int)] for v in rows]) - self.center
        self.inverse = np.linalg.inv(ledoit_wolf(even, assume_centered=True)[0])

    def __call__(self, z, fresh):
        d = z.double().numpy() - self.center
        return np.where(fresh.numpy(), np.sqrt(np.einsum("...i,ij,...j->...", d, self.inverse, d) / d.shape[-1]), np.nan)


def of_pass(course, o, x, laws, on, familiar=None):
    """One record per stream of a batch from finished laws at the forecasts `on` [B, L]."""
    net, b, items = course.net, x["b"], x["items"]
    keep = lambda v: v.detach()[on].numpy()  # noqa: E731
    q = torch.tensor(LEVELS, dtype=torch.float64)
    st, node = o["state"], o["node"]
    rate = (node.to(st["rate"].dtype) * st["rate"]).sum(-1)
    out = {f"n_{k}": v for k, v in tabulate(laws["N"]).items()}
    out.update(mean_s=laws["mix"].mean().numpy(), quantiles_s=laws["mix"].quantile(q).numpy(), n_mean_s=laws["N"].mean().numpy(), n_quantiles_s=laws["N"].quantile(q).numpy(),
               tau_s=keep(b["time"]), z=keep(o["z"]), gamma=keep(o["gamma"]), prior_gamma=keep(o["prior_gamma"]), speed_mean=keep(o["speed_mean"]), speed_var=keep(o["speed_var"]),
               effective_nodes=keep(1 / node.square().sum(-1).clamp_min(1e-12)), integrity=keep(o["trust"]), weight=keep(o["read"]["w"]), quality=keep(o["quality"]),
               common=keep(st["common"]), mean_rate=keep(rate), rate_sd=keep((node.to(rate.dtype) * (st["rate"] - rate[..., None]).square()).sum(-1).clamp_min(1e-12).sqrt()),
               quiet=keep(o["quiet"]), surprise=keep(o["surprise"]), gain=np.quantile(keep(o["gain"]), (0.1, 0.5, 0.9), axis=-1).T, pattern=keep(o["pattern"]), block=keep(b["block"]),
               new=keep(b["latest"] > b["last_query"][..., None]), fresh=keep(b["fresh"]))
    if "age_mu" in x["base"]:                                              # what cutting time alone says: the control beside every forecast
        out.update({f"alone_{k}": x["base"][f"age_{k}"][on].detach().double().numpy() for k in ("mu", "sd")})
    if laws["P"] is not None:
        out.update(p_mu=laws["P"].part.mu[..., 0].numpy(), p_sd=laws["P"].part.sd[..., 0].numpy(), log_branch=laws["branch"].detach()[:, : 3 if "S" in laws else 2].double().numpy())
    if "S" in laws:
        out.update(s_log_mass=laws["S"].log_mass.numpy().astype(np.float32), s_excess=np.full(int(on.sum()), float(laws["S"].excess)), s_past=laws["s_past"].numpy())
    if laws["part"] is not None:
        out.update({k: laws["part"][k].detach().double().numpy() for k in ("log_pi", "log_not", "alpha", "beta")})
    if laws["log_omega"] is not None:
        out["effective_experts"] = routing.effective(laws["log_omega"]).detach().numpy()
        out["state_weight"] = laws["log_omega"].detach().exp().sum(-2).numpy()
    if "crossed" in o:
        out["crossed"] = keep(o["crossed"])
    if "value" in o:
        u = net.utility
        out["value"] = keep(u.location(o["value"]))
        out["useful"] = keep(u.parts(o["value"])[2])
    if familiar is not None:
        out["distance"] = familiar(o["z"], o["any"])[on.numpy()]
    v = course.view(o, x)
    # `wear` is the wear at the position of this pass, as in the files of V2.1 that the scoring code was written for; `common` is that of the tool
    out.update(used=keep(v["used"]), state_wear=keep(v["state_wear"]), wear=keep(v["wear"]["wear"]))
    rows, stream = [], on.nonzero()[:, 0].numpy()
    for k, i in enumerate(items):
        r = {n: v[stream == k] for n, v in out.items()}
        ends = np.flatnonzero(i.stream["query"])
        r["events"] = np.array([str(i.stream["events"][j]) for j in ends])
        if len(ends) != len(r["tau_s"]):
            raise AssertionError(f"{i.tool}: {len(r['tau_s'])} forecasts for {len(ends)} passes")
        if getattr(i, "offered", None) is not None:                       # that a choice took place, and its result
            r["offered"], r["kept"] = i.offered[ends], i.kept[ends]
        rows.append(r)
    return rows


def wide(course, o, x, laws, on):
    """What the later stages read besides the forecast (P10, P11), for undamaged streams: the neural law given each state, moments of every
    component, the chance of each state after the next pass, and the direct features. {name: [Q, ...]}."""
    from v3.distributions.law import moments_of

    n, net, b = int(on.sum()), course.net, x["b"]
    law, stateful = laws["N"], laws["log_omega"] is not None
    out = dict(x=laws["x"].detach().numpy().astype(np.float32))
    if not stateful:
        return out
    w = laws["log_omega"].detach().double()                                 # [Q, D, 4]
    d = w.shape[1]
    out["state_weight"] = w.exp().sum(1).numpy()
    each = []
    for k in range(4):
        part = Mixture(torch.log_softmax(w[:, :, k], 1), law.part[(slice(None), torch.arange(d) * 4 + k)])
        each.append(tabulate(part))
    out["s_tail"], out["s_turn"] = (np.stack([e[name] for e in each], 1) for name in ("tail", "turn"))
    a, c = (v.detach().numpy() for v in law.part.moments())
    one = lambda v: v.reshape(n, d, 4)  # noqa: E731
    mean, var, weight = [one(a)], [one(c - a**2)], [w.exp().numpy()]
    if laws["P"] is not None:                                                # the physical law has one component: speed and state are not split there
        pm, p2 = (v.detach().numpy()[:, 0] for v in laws["P"].part.moments())
        share = laws["branch"].detach().exp().double().numpy()
        first = np.zeros((n, d, 4))
        first[:, 0, 0] = 1.0
        mean, var, weight = [np.broadcast_to(pm[:, None, None], (n, d, 4)), *mean], [np.broadcast_to((p2 - pm**2)[:, None, None], (n, d, 4)), *var], \
            [first * share[:, 0, None, None], weight[0] * share[:, 1, None, None]]
    if d <= 9:                                                               # hundreds of sampled speeds would fill the disk
        out.update(parts_mean=np.stack(mean, 1), parts_var=np.stack(var, 1), parts_weight=np.stack(weight, 1))
    out["moves"], out["next_s"] = moves(course, o, x, on)
    return out


def moves(course, o, x, on):
    """[Q, 4, 4]: chance of each state after the next pass for a tool now in state k that survives it, by the chain of the network at the
    present memory; and the length of that pass [Q], the usual one of the fit tools."""
    net, st = course.net, o["state"]
    steps = [np.median(np.diff(course.item(u).stream["time"][course.item(u).stream["query"]])) for u in course.role.fit if course.item(u).stream["query"].sum() > 1]
    gap = float(np.mean(steps))
    there = x["b"]["valid"]
    k = net.kernels(st, o["who"], st["told"][..., :3], torch.full(there.shape, gap, dtype=torch.float64), there)[0][..., :-1, :-1]   # [B, L, D, J, J]
    group = net.ref.generator.group.double()                                 # [J, 4]
    now = st["log_w"].exp()                                                  # [B, L, D, J]
    now = now[..., : group.shape[0]]
    out = torch.einsum("bldj,bldji,jk,im->blkm", now, k, group, group)
    whole = out.sum(-1, keepdim=True)
    out = torch.where(whole > 0, out / whole.clamp_min(1e-300), torch.eye(4, dtype=torch.float64))
    return out[on].detach().numpy(), np.full(int(on.sum()), gap)


@torch.no_grad()
def forecasts(course, tools, specs, most=4, check=True, more=("natural",)):
    """{(tool, view): record} of tools whose outcomes the role does not hold. more: the views whose records also hold what P10 and P11 need."""
    rows, familiar, names = {}, Familiar(course), list(specs)
    for u in tools:
        for lo in range(0, len(names), most):
            part = names[lo: lo + most]
            items = [course.item(u, specs[n]) for n in part]
            if check and any(i.target is not None or i.record is not None for i in items):
                raise AssertionError(f"the role holds outcomes of {u}")
            with resting(course.net):
                x = course.batch(items)
                on = x["b"]["valid"] & x["b"]["query"]
                o = course.net(x["b"], keep_tasks=True)
                laws = course.laws(o, x, on)
                got = of_pass(course, o, x, laws, on, familiar)
                stream, extra = on.nonzero()[:, 0].numpy(), None
                for k, n in enumerate(part):
                    if n in more:
                        if extra is None:
                            extra = wide(course, o, x, laws, on)
                            if course.wear is not None and course.paths_ready and "S" not in laws:   # beside the forecast, never inside it
                                extra.update(structural.diagnostic(course, o, on))
                        got[k].update({name: v[stream == k] for name, v in extra.items()})
            rows.update({(u, n): r for n, r in zip(part, got)})
            for n in part:
                course.role.items.pop((u, specs[n], True), None)
    return rows
