"""Is a photo worth taking, and what if it arrives late? (handbook 14.1, V21-Q2)

Before a photo exists only its possible results can be weighed: three wear classes whose chances depend on the present state.
Each result re-weights the 36 components of the forecast. The components keep their masses after the time-band adjustment and
their own truncated distributions, so averaging over the results gives back the forecast exactly; otherwise a photo could look
valuable only because two different distributions were compared."""
from dataclasses import replace

import data.source  # noqa: F401
import numpy as np
import torch
from wp05.replay import Event, Report

from v21.evaluation import policies

CUTS_UM, HORIZON_S = (60.0, 90.0), policies.HORIZON_S


def response(rows, cuts=CUTS_UM, prior=0.5):
    """P(wear class | state) [4, classes] from [(state before the photo [N, 4], wear um [N])] of the fit tools, each tool with
    equal weight; `prior` counts are added to every cell."""
    n = np.mean([len(w) for _, w in rows])
    count = np.full((4, len(cuts) + 1), float(prior))
    for gamma, wear in rows:
        k = np.digitize(wear, cuts)
        for y in range(count.shape[1]):
            count[:, y] += n / len(wear) * gamma[k == y].sum(0)
    return count / count.sum(1, keepdims=True)


def components(life, t):
    """(mass [N, C] after the adjustment, survival [N, C, H] of each component inside the adjusted distribution) at times
    t [H] or [N, H] in seconds."""
    t = life._grid(t)

    def sf(r):  # [N, C, H], before the adjustment
        z = (torch.where(r > 0, r, 1.0).div(100).log()[:, None] - life.mu[..., None]) / life.sd[..., None]
        return torch.where(r[:, None] > 0, torch.special.ndtr(-z), 1.0)
    s, w = sf(t), life.log_weight.exp()
    if life.eta is None:
        return w.numpy(), s.numpy()
    edge = sf(life._grid(life.edges))
    edge = torch.cat((torch.ones_like(edge[..., :1]), edge, torch.zeros_like(edge[..., :1])), -1)  # [N, C, 5]
    e = life.eta.exp()[:, None]
    total = (e * (edge[..., :-1] - edge[..., 1:])).sum(-1)  # [N, C]
    above = sum(e[..., j, None] * (torch.minimum(s, edge[..., j, None]) - edge[..., j + 1, None]).clamp_min(0) for j in range(e.shape[-1]))
    mass = w * total
    return (mass / mass.sum(-1, keepdim=True)).numpy(), (above / total[..., None].clamp_min(1e-300)).numpy()


def lookahead(life, answer, horizon=HORIZON_S, delay=0.0, moves=None):
    """What a photo asked for now would tell: dict(early P(end before it arrives) [N], p [N, Y], risk [N, Y], plain [N]).

    risk: P(end within `horizon` after its arrival | tool still good then, result y); plain: the same without a result.
    answer: P(result | state) [4, Y]. moves [N, D, 4, 4]: how the state changes during the delay, given survival; None: the photo
    shows the present state."""
    mass, s = components(life, torch.tensor([delay, delay + horizon], dtype=torch.float64))
    n, c = mass.shape
    here = s[..., 0] * mass
    alive = here.sum(1)
    w = here / np.maximum(alive, 1e-300)[:, None]  # mass of each component if the tool survives the delay
    later = s[..., 1] / np.maximum(s[..., 0], 1e-300)
    states = np.arange(c) % 4
    if moves is None:
        chance = np.broadcast_to(answer[states], (n, c, answer.shape[1]))
    else:
        chance = np.einsum("ndkj,jy->ndky", moves, answer).reshape(n, c, -1)
    p = np.einsum("nc,ncy->ny", w, chance)
    survive = np.einsum("nc,ncy,nc->ny", w, chance, later) / np.maximum(p, 1e-300)
    return dict(early=1 - alive, p=p, risk=1 - survive, plain=1 - (w * later).sum(1), states=np.stack([(w * (states == k)).sum(1) for k in range(4)], 1))


def value(look, ratio, price, delay_cost=0.0):
    """Expected cost of waiting for the photo against the best action without one (both over the same time): positive means the
    photo pays. Acting costs 1 now or at its arrival; going on costs `ratio` times the risk."""
    best = lambda risk: np.minimum(1.0, ratio * risk)  # noqa: E731
    wait = look["early"] * ratio + (1 - look["early"]) * best(look["plain"])
    without = np.minimum(1.0, wait)  # replace now, or go on and decide later without a photo
    asked = price + delay_cost + look["early"] * ratio + (1 - look["early"]) * (look["p"] * best(look["risk"])).sum(1)
    return without - asked


def state_moves(net, posterior, controls, gap_s):
    """[N, D, 4, 4]: chance of each macro state after `gap_s` for a tool now in state k at speed node d that survives, from the
    phase posterior [N, D, J]."""
    from v21.models.phase_generator import kernel

    g = net.generator
    with torch.no_grad():
        t = g.transient(controls[..., None, :], net.grid.speeds())  # [N, D, J, J]
        k = kernel(t, torch.as_tensor(float(gap_s)))
        group = g.group  # [J, 4]
        inside = posterior[..., None] * group  # [N, D, J, 4]
        inside = inside / inside.sum(-2, keepdim=True).clamp_min(1e-300)
        out = torch.einsum("ndjk,ndji,im->ndkm", inside, k, group)
    return (out / out.sum(-1, keepdim=True).clamp_min(1e-300)).numpy()


# ---- a tool whose photos are taken only on request -------------------------------------------------------------------
def without_photos(events, granted, late=0):
    """The recording if photos had been taken after the passes in `granted` only; a tool photo and its chip photo are one
    inspection. A report cannot mention chips nobody photographed, or not yet delivered. late: photos arrive with that many
    further passes, just before their ends."""
    ends = [e for e in events if e.query]
    out = {id(e): [] for e in ends}
    first = []
    for e in events:
        if e.query or not e.key.endswith(("/image", "/chip")) or e.op not in granted:
            continue
        i = next(j for j, q in enumerate(ends) if q.op == e.op) + late
        if i < len(ends):
            if late:
                out[id(ends[i])].append(Event(e.key, ends[i].op, ends[i].time, e.raw, e.report, query=False))
            else:
                first.append(e)
    result, there = [], set()
    for e in events:
        if e.query:
            result.extend(out[id(e)])
            there.update(r.key for q in out[id(e)] for r in q.raw)
            there.update(r.key for r in e.raw)
            if e.report and not there.issuperset(e.report.parents):
                left = tuple(k for k in e.report.parents if k in there)
                e = replace(e, report=Report(e.report.key, left, {ids: v for ids, v in e.report.variants.items() if set(ids) <= set(left)}) if left else None)
            result.append(e)
        elif e in first or not e.key.endswith(("/image", "/chip")):
            there.update(r.key for r in e.raw)
            result.append(e)
    return result


def simulate(events, forecast, wants_photo, wants_replacement, late=0, limit=None):
    """One tool under one policy, replayed in time order. forecast(events) -> dict(life, op, query, time, ...) over the events of
    that replay; wants_photo(o, i) and wants_replacement(o, i) read row i only. A photo that arrives at once is seen before the
    decision of its pass; every request replays the recording, because all later inputs change. Returns the passes with photos and
    the pass and time of the replacement."""
    granted, asked, o, i = set(), set(), None, 0
    ops = [e.op for e in events if e.query]
    while i < len(ops):
        if o is None:
            o = forecast(without_photos(events, granted, late))
        rows = np.flatnonzero(o["op"] == ops[i])
        end = next(j for j in rows if o["query"][j])
        if ops[i] not in asked and (limit is None or len(granted) < limit):
            asked.add(ops[i])
            if wants_photo(o, end):
                granted.add(ops[i])
                o = None
                continue
        row = rows[-1] if not late else end  # after the photo of this pass, if one was taken
        if wants_replacement(o, row):
            return dict(photos=sorted(granted), op=int(ops[i]), time=float(o["time"][row]))
        i += 1
    return dict(photos=sorted(granted), op=None, time=None)


def scored(result, times, end, ratio, price, mean_life, unused=0.0):
    """Cost of a simulated tool. times {pass: seconds}; photos taken after the end never happened."""
    photos = sum(times[op] < end and (result["time"] is None or times[op] <= result["time"]) for op in result["photos"])
    row = policies.outcome(np.array([result["time"]] if result["time"] is not None else []), np.ones(int(result["time"] is not None), bool), end, ratio, mean_life, 0, unused)
    return dict(row, photos=int(photos), cost=row["cost"] + price * photos, low=row["low"] + price * photos, high=row["high"] + price * photos)
