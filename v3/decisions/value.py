"""P11: what is a look at the tool worth before it is taken? (V3 handbook 14, 14.1 and "Amortized expected value of inspection")

A belief is the published forecast split into five parts that add up to it: the physical law, and the neural law given each of the four wear
states. A photo can only show a wear class; its chances depend on the state. Each possible result re-weights the parts, and averaging over the
results gives back the forecast exactly, so no value can come from comparing two different distributions. The physical law says nothing about
states; a result therefore leaves it and the weights of the branches as they were.

Decisions and costs, in units of one planned replacement: replace now 1; replace at the next slot, `ratio` if the tool ends before it and 1
otherwise; go on, `ratio` if the tool ends within the horizon. unused adds the life thrown away, in mean lives of the fit tools. These are
assumptions of a simulation, not costs of a plant, and a recommendation never authorizes anybody to do anything."""
import math

import numpy as np
import torch
from torch import nn

from v3.distributions.table import NODES, grid

ACTIONS = ("none", "photo now", "photo that arrives after the next pass")
HORIZON_S, REFERENCE = 300.0, dict(ratio=10.0, price=0.05, unused=0.0)
FACTORS = (0.5, 1.0, 2.0)
GRID = grid().numpy()


# ---- beliefs ---------------------------------------------------------------------------------------------------------------------------
class Belief:
    """weight [N, 5]: the physical part, then the states. cdf [N, 5, NODES] at `GRID`, linear between nodes. moves [N, 4, 4]: chance of each
    state after the next pass, given the state now and survival. gap [N]: seconds of the next pass."""

    def __init__(self, weight, cdf, moves=None, gap=None):
        self.weight, self.cdf = np.asarray(weight, float), np.asarray(cdf, float)
        if np.abs(self.weight.sum(1) - 1).max() > 1e-6 or (np.diff(self.cdf, axis=-1) < -1e-9).any():
            raise ValueError("a belief needs weights that sum to one and cdfs that never fall")
        self.moves, self.gap = moves, gap

    def __len__(self):
        return len(self.weight)

    def __getitem__(self, index):
        take = lambda v: None if v is None else v[index]  # noqa: E731
        return Belief(self.weight[index], self.cdf[index], take(self.moves), take(self.gap))

    def at(self, t):
        """P(end by t) for every part [N, 5], t [N] or a number."""
        t = np.broadcast_to(np.asarray(t, float), (len(self),))
        k = np.clip(np.searchsorted(GRID, t, side="right") - 1, 0, NODES - 2)
        share = np.clip((t - GRID[k]) / (GRID[k + 1] - GRID[k]), 0, 1)[:, None]
        rows = np.arange(len(self))
        return self.cdf[rows, :, k] * (1 - share) + self.cdf[rows, :, k + 1] * share

    @property
    def states(self):
        """P(state) under the neural law, which is the only part that speaks about states."""
        w = self.weight[:, 1:]
        total = w.sum(1, keepdims=True)
        return np.where(total > 0, w / np.where(total > 0, total, 1), 0.25)

    def sample(self, parts, u, low=None):
        """Lives by inversion: parts [N, S] numbers of components, u [N, S] uniform; low [N]: only lives beyond `low`."""
        out = np.empty_like(u)
        first = None if low is None else self.at(low)
        for i in range(len(self)):
            for c in np.unique(parts[i]):
                on, f = parts[i] == c, self.cdf[i, c]
                v = u[i, on] * f[-1] if low is None else first[i, c] + u[i, on] * (f[-1] - first[i, c])
                k = np.clip(np.searchsorted(f, v, side="right") - 1, 0, NODES - 2)
                rise = f[k + 1] - f[k]
                out[i, on] = GRID[k] + np.where(rise > 0, (v - f[k]) / np.where(rise > 0, rise, 1), 0.0) * (GRID[k + 1] - GRID[k])
        return out


def chances(belief, answer, late):
    """P(result | part) [N, 5, Y] at the moment the photo is taken, and P(result). answer [4, Y]."""
    seen = np.einsum("nkj,jy->nky", belief.moves, answer) if late else np.broadcast_to(answer, (len(belief), *answer.shape))
    alive = belief.weight * (1 - belief.at(belief.gap)) if late else belief.weight
    mass = alive[:, 1:] / np.maximum(alive[:, 1:].sum(1, keepdims=True), 1e-300)
    mass = np.where(alive[:, 1:].sum(1, keepdims=True) > 0, mass, belief.states)
    whole = np.einsum("nk,nky->ny", mass, seen)
    return np.concatenate((whole[:, None], seen), 1), whole


def after(belief, answer, late):
    """Weights of the parts [N, Y, 5] once each result is known, given survival until then, and P(result) [N, Y]."""
    chance, whole = chances(belief, answer, late)
    alive = belief.weight * (1 - belief.at(belief.gap)) if late else belief.weight
    alive = alive / np.maximum(alive.sum(1, keepdims=True), 1e-300)
    w = alive[:, None, :] * chance.transpose(0, 2, 1) / np.maximum(whole[..., None], 1e-300)
    return np.where(whole[..., None] > 0, w, alive[:, None, :]), whole


def recovers(belief, answer, late):
    """Largest distance between the forecast and the average of the forecasts after every result, over all nodes."""
    w, p = after(belief, answer, late)
    f = belief.cdf
    if late:
        base = belief.at(belief.gap)[..., None]
        f = np.clip((f - base) / np.maximum(1 - base, 1e-300), 0, 1)
        alive = belief.weight * (1 - belief.at(belief.gap))
        plain = np.einsum("nc,ncr->nr", alive / np.maximum(alive.sum(1, keepdims=True), 1e-300), f)
    else:
        plain = np.einsum("nc,ncr->nr", belief.weight, f)
    return float(np.abs(np.einsum("ny,nyc,ncr->nr", p, w, f) - plain).max())


# ---- costs ------------------------------------------------------------------------------------------------------------------------------
def costs(t, gap, ratio, unused=0.0, life_s=1.0, horizon=HORIZON_S):
    """[3, ...]: cost of replacing now, at the next slot, and of going on, for lives t. gap: seconds to the next slot."""
    now = 1 + unused * t / life_s
    slot = np.where(t <= gap, ratio, 1 + unused * np.maximum(t - gap, 0) / life_s)
    return np.stack([now, slot, np.where(t <= horizon, ratio, 0.0)])


def later_costs(t, gap, ratio, unused=0.0, life_s=1.0, horizon=HORIZON_S):
    """[2, ...]: decisions left when the photo arrives after `gap`: replace then, or go on for `horizon` more. An end before that is charged
    once, whatever would have been decided."""
    early = t <= gap
    return np.stack([np.where(early, ratio, 1 + unused * np.maximum(t - gap, 0) / life_s), np.where(t <= gap + horizon, ratio, 0.0)])


def exact(belief, answer, action, ratio, price, horizon=HORIZON_S):
    """Value of an action by the cdf itself, for unused = 0: the check of the simulation, and the reference of the regret."""
    if action == 0:
        return np.zeros(len(belief))
    late = action == 2
    w, p = after(belief, answer, late)
    total = lambda t: (belief.weight * belief.at(t)).sum(1)  # noqa: E731
    if not late:
        slot = lambda f: f * ratio + (1 - f)  # noqa: E731
        best = lambda soon, far: np.minimum(np.minimum(1.0, slot(soon)), ratio * far)  # noqa: E731
        without = best(total(belief.gap), total(horizon))
        with_ = (p * best(np.einsum("nyc,nc->ny", w, belief.at(belief.gap)), np.einsum("nyc,nc->ny", w, belief.at(horizon)))).sum(1)
        return without - with_ - price
    early, far = total(belief.gap), total(belief.gap + horizon)
    without = np.minimum(np.minimum(1.0, early * ratio + 1 - early), ratio * far)
    base, end = belief.at(belief.gap), belief.at(belief.gap + horizon)
    risk = np.einsum("nyc,nc->ny", w, (end - base) / np.maximum(1 - base, 1e-300))
    return without - early * ratio - (1 - early) * (p * np.minimum(1.0, ratio * risk)).sum(1) - price


def simulate(belief, answer, action, ratio, price, unused=0.0, life_s=1.0, outer=128, inner=128, seed=0, horizon=HORIZON_S):
    """(value [N], its Monte Carlo error [N]): results are drawn from the observation model, a decision is chosen on `inner` lives and judged
    on `inner` others. With and without the photo are judged on the same lives."""
    n = len(belief)
    if action == 0:
        return np.zeros(n), np.zeros(n)
    late, rng = action == 2, np.random.default_rng([seed, 1101, action])
    w, p = after(belief, answer, late)
    reach = horizon + (belief.gap if late else 0)
    value, error = np.empty(n), np.empty(n)

    def draw(one, weight, size, low=None):
        parts = (rng.random((*size, 1)) > np.cumsum(weight)[:-1]).sum(-1).reshape(1, -1)
        return one.sample(parts, rng.random((1, parts.shape[1])), low).reshape(size)
    for i in range(n):
        one, gap = belief[i: i + 1], belief.gap[i]
        alive = 1.0 if not late else 1 - float((one.weight * one.at(gap)).sum())
        first = int(np.argmin(costs(draw(one, one.weight[0], (inner,)), gap, ratio, unused, life_s, reach if np.ndim(reach) == 0 else reach[i]).mean(1)))
        gain = np.zeros(outer)
        soon = rng.random(outer) >= alive                                    # the tool ends before the photo arrives
        if soon.any():
            early = one.weight[0] * one.at(gap)[0]
            f = one.at(gap)[0]
            parts = (rng.random((int(soon.sum()), inner, 1)) > np.cumsum(early / early.sum())[:-1]).sum(-1)
            t = one.sample(parts.reshape(1, -1), (rng.random(parts.size) * f[parts.ravel()] / one.cdf[0, parts.ravel(), -1]).reshape(1, -1)).reshape(parts.shape)
            t = np.minimum(t, gap)
            gain[soon] = (costs(t, gap, ratio, unused, life_s, reach[i])[first] - ratio).mean(1)
        results = (rng.random((outer, 1)) > np.cumsum(p[i])[:-1]).sum(1)
        for y in np.unique(results[~soon]):
            on = np.flatnonzero((results == y) & ~soon)
            low = belief.gap[i: i + 1] if late else None
            pick, judge = draw(one, w[i, y], (len(on), inner), low), draw(one, w[i, y], (len(on), inner), low)
            if late:
                chosen = later_costs(pick, gap, ratio, unused, life_s, horizon).mean(-1).argmin(0)
                with_ = later_costs(judge, gap, ratio, unused, life_s, horizon)[chosen, np.arange(len(on))].mean(1)
                without = costs(judge, gap, ratio, unused, life_s, reach[i])[first].mean(1)
            else:
                chosen = costs(pick, gap, ratio, unused, life_s, horizon).mean(-1).argmin(0)
                all_ = costs(judge, gap, ratio, unused, life_s, horizon).mean(-1)
                with_, without = all_[chosen, np.arange(len(on))], all_[first]
            gain[on] = without - with_
        value[i], error[i] = gain.mean() - price, gain.std(ddof=1) / math.sqrt(outer)
    return value, error


def pick(values, prices):
    """The action to take [N]: the largest positive value; ties go to the cheaper action and then to none. values [N, A], column 0 is none."""
    v = np.asarray(values, float).copy()
    v[:, 0] = 0.0
    order = sorted(range(v.shape[1]), key=lambda a: (0.0 if a == 0 else prices[a], a != 0))
    best = np.zeros(len(v), int)
    top = np.zeros(len(v))
    for a in order[1:]:
        better = v[:, a] > np.maximum(top, 0) + 1e-12
        best, top = np.where(better, a, best), np.where(better, v[:, a], top)
    return best


def regret(high, chosen):
    """What the chosen actions lose against the best ones, both by the high-budget value, in units of one planned replacement."""
    v = np.asarray(high, float).copy()
    v[:, 0] = 0.0
    return v.max(1) - v[np.arange(len(v)), chosen]


# ---- the learned value -----------------------------------------------------------------------------------------------------------------------
WIDTHS = dict(x=128, macro=4, quality=8, risk=3, middle=2, crossed=1)


class ActionValue(nn.Module):
    """[x 128, macro state 4, quality 8, three risks, median and spread, chance that the endpoint lies behind, action 8, price] -> one value."""

    def __init__(self, seed=0):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(31000 + seed)
            self.action = nn.Embedding(len(ACTIONS), 8)
            self.net = nn.Sequential(nn.Linear(sum(WIDTHS.values()) + 9, 128), nn.SiLU(), nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 1))
            for m in self.net:
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight), nn.init.zeros_(m.bias)
            nn.init.zeros_(self.net[-1].weight)                              # untrained, no photo is worth anything
        self.register_buffer("mean", torch.zeros(sum(WIDTHS.values())))
        self.register_buffer("sd", torch.ones(sum(WIDTHS.values())))
        self.register_buffer("unit", torch.ones(()))

    def fit_scale(self, x, unit):
        """x: list of one array per fit tool, every tool counting the same."""
        m = torch.stack([v.mean(0) for v in x]).mean(0)
        self.mean.copy_(m), self.sd.copy_(torch.stack([(v - m).square().mean(0) for v in x]).mean(0).sqrt().clamp_min(1e-3))
        self.unit.fill_(max(1.0, float(unit)))

    def forward(self, x, action, price):
        z = ((x - self.mean) / self.sd).clamp(-8, 8)
        return self.net(torch.cat((z, self.action(action), (price / self.unit)[:, None]), -1))[:, 0]

    @torch.no_grad()
    def values(self, x, prices):
        """[N, A] in units of one planned replacement; column 0 is exactly zero."""
        self.eval()
        out = torch.stack([self(x, torch.full((len(x),), a), torch.full((len(x),), float(prices[a]))) for a in range(len(ACTIONS))], 1) * self.unit
        out[:, 0] = 0.0
        return out.double().numpy()


def learn(rows, watch, prices, epochs=40, rate=3e-4, seed=0, batch=64):
    """P11a. rows, watch: {tool: (features [N, 146], values [N, A])}, the values from independent simulation seeds. Equal weight for every tool
    and action. Returns the network of the epoch with the smallest error on `watch`, and its record."""
    net = ActionValue(seed)
    net.fit_scale([x for x, _ in rows.values()], 1.0)                        # costs are already in units of a planned replacement
    opt, rng = torch.optim.AdamW(net.parameters(), lr=rate, weight_decay=0.01), np.random.default_rng([seed, 1102])

    def table(part):
        x, a, c, y, w = [], [], [], [], []
        for f, v in part.values():
            for k in range(1, len(ACTIONS)):
                x.append(f), a.append(torch.full((len(f),), k)), c.append(torch.full((len(f),), float(prices[k]))), y.append(torch.as_tensor(v[:, k], dtype=torch.float32))
                w.append(torch.full((len(f),), 1.0 / (len(f) * (len(ACTIONS) - 1) * len(part))))
        return tuple(map(torch.cat, (x, a, c, y, w)))
    fit, other, best, history = table(rows), table(watch), None, []

    def error(t):
        net.eval()
        with torch.no_grad():
            return float((t[4] * (net(*t[:3]) - t[3] / net.unit).square()).sum())
    for epoch in range(epochs + 1):
        if epoch:
            net.train()
            order = torch.from_numpy(rng.permutation(len(fit[0])))
            for lo in range(0, len(order), batch):
                k = order[lo: lo + batch]
                loss = (fit[4][k] * (net(*(v[k] for v in fit[:3])) - fit[3][k] / net.unit).square()).sum() * len(order) / len(k)
                opt.zero_grad(), loss.backward(), torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0), opt.step()
        history.append(dict(epoch=epoch, fit=error(fit), watched=error(other)))
        if best is None or history[-1]["watched"] < best[0]:
            best = history[-1]["watched"], epoch, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best[2])
    zero = float((other[4] * (other[3] / net.unit).square()).sum())
    return net.eval(), dict(best_epoch=best[1], error=best[0], error_of_zero=zero, history=history, rows=len(fit[0]))


# ---- the observation model ---------------------------------------------------------------------------------------------------------------
def response(rows, missing, cuts=(60.0, 90.0), prior=0.5):
    """P(result | state) [4, Y + 1] from the state just before each photo of the fit tools and the wear it showed; the last result is "no usable
    photo", whose chance does not depend on the state. missing: (photos without a result, photos asked for)."""
    from v21.evaluation.inspection import response as classes

    share = (missing[0] + prior) / (missing[1] + 2 * prior)
    return np.concatenate((classes(rows, cuts, prior) * (1 - share), np.full((4, 1), share)), 1)


def agreement(answer, rows, cuts=(60.0, 90.0)):
    """How well the observation model foresees the classes of tools it was not fitted on: log score and Brier score per tool, beside those of
    the plain class shares."""
    p = answer[:, :-1] / answer[:, :-1].sum(1, keepdims=True)
    even = p.mean(0)
    out = []
    for gamma, wear in rows:
        y, q = np.digitize(wear, cuts), gamma @ p
        hit = np.eye(p.shape[1])[y]
        out.append(dict(n=len(y), log_score=float(np.log(q[np.arange(len(y)), y]).mean()), brier=float(((q - hit) ** 2).sum(1).mean()),
                        shares_log_score=float(np.log(even[y]).mean()), shares_brier=float(((even - hit) ** 2).sum(1).mean())))
    return out
