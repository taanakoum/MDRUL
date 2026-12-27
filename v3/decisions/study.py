"""P10 and P11 on a finished network: forecasts under draws of the stochastic adapter, the learned worth of a photo, and what photo policies do
with a tool whose photos are taken only on request (V3 handbook 9, 14; experiments N11 and N13).

    python -m v3.decisions.study full --seeds 0 --folds 0 --rotations 4        (inside a cluster job)

Everything is frozen. The scenarios that train the action value are prefixes of the fit tools; the validation tool only answers. Files hold
no outcome of a validation tool: costs are computed later, from the times that the policies chose."""
import argparse
import json
import os
import time

import data.source  # noqa: F401
import numpy as np
import torch

from v3 import device
from v3.decisions import value
from v3.distributions.law import Lognormal, Mixture
from v3.distributions.table import Table, grid
from v3.evaluation import records
from v3.models.routing import BranchRouter
from v21.data import streams
from v21.data.events import NATURAL, Spec
from v21.evaluation import inspection
from v21.training.replays import Item, monitor_views
from v21.training.stages import resting

RATIOS, DRAWS, EVERY, HIGH = (2.0, 5.0, 10.0, 20.0), 16, 4, 512
PRICES = tuple(value.REFERENCE["price"] * f for f in value.FACTORS)
POLICIES = ("none", "all", "periodic", "random", "risk", "nested", "learned")


# ---- from a record to a belief ---------------------------------------------------------------------------------------------------------
def belief(r):
    """The five parts of a published forecast. Needs a record with `records.wide`."""
    n, r_grid = len(r["tau_s"]), grid()
    cdf = np.zeros((n, 5, len(r_grid)))
    states = Table(np.reshape(r["s_tail"], (4 * n, -1)), np.reshape(r["s_turn"], -1))
    cdf[:, 1:] = states.low.exp().numpy().reshape(n, 4, -1)
    weight = np.zeros((n, 5))
    share = np.exp(np.asarray(r["log_branch"], float)) if "log_branch" in r else np.tile([0.0, 1.0], (n, 1))
    weight[:, 0], weight[:, 1:] = share[:, 0], share[:, 1:2] * r["state_weight"]
    if "p_mu" in r:
        p = Mixture(torch.zeros(n, 1, dtype=torch.float64), Lognormal(torch.from_numpy(np.asarray(r["p_mu"], float))[:, None], torch.from_numpy(np.asarray(r["p_sd"], float))[:, None]))
        cdf[:, 0] = p.cdf(r_grid[None].expand(n, -1)).numpy()
    cdf[:, :, 0] = 0.0
    weight = weight / weight.sum(1, keepdims=True)
    return value.Belief(weight, np.maximum.accumulate(cdf, -1), np.asarray(r["moves"], float), np.asarray(r["next_s"], float))


def features(r):
    """[N, 146]: direct features, state, quality, risks within 100, 300 and 600 s, median and spread, chance that the endpoint lies behind."""
    law = records.law(r)
    n = len(r["tau_s"])
    risk = law.cdf(torch.tensor([100.0, 300.0, 600.0], dtype=torch.float64).expand(n, 3))
    middle = BranchRouter.describe(law, torch.ones(n, dtype=torch.bool))
    crossed = torch.from_numpy(np.exp(np.asarray(r["log_pi"], float))) if "log_pi" in r else torch.zeros(n, dtype=torch.float64)
    parts = [torch.from_numpy(np.asarray(r[k], np.float32)) for k in ("x", "gamma", "quality")]
    out = torch.cat((*parts, risk.float(), middle.float(), crossed.float()[:, None]), 1)
    if out.shape[1] != sum(value.WIDTHS.values()):
        raise ValueError(f"{out.shape[1]} features")
    return out


# ---- streams on request ----------------------------------------------------------------------------------------------------------------
def item_of(course, u, events):
    role = course.role
    s = streams.stream(events, NATURAL, role.assets, role.source.texts)
    n = len(s["time"])
    return course.dress(Item(u, Spec(), s, role.anchors.trace(u, s), damage=np.full((n, 3), np.nan), twin=np.full(n, -1)))


def told(course, u, events, seed=None):
    """(record with `wide`, stream) at every event, not at pass ends alone: a photo of this pass may change what is decided at its end. seed: the
    adapter gives draws in place of its means."""
    item, net = item_of(course, u, events), course.net
    with resting(net), torch.no_grad():
        x = course.batch([item], chosen=True)
        on = x["b"]["valid"]
        if seed is not None:
            net.noise(on.shape, seed)
        try:
            o = net(x["b"], keep_tasks=True)
        finally:
            net.noise(None, None)
            if hasattr(net.ref.factors, "seen"):
                net.ref.factors.seen = []
        laws = course.laws(o, x, on)
        every = dict(x["items"][0].stream, query=np.ones(int(on.sum()), bool))
        x["items"][0].stream, kept = every, x["items"][0].stream
        r = records.of_pass(course, o, x, laws, on)[0]
        r.update(records.wide(course, o, x, laws, on))
    return r, kept


class Requests:
    """A tool whose photos exist only after chosen passes. Replays are kept, because policies ask alike."""

    def __init__(self, course, u, answer, nets, seed=0):
        self.course, self.u, self.answer, self.nets, self.seed = course, u, answer, nets, seed
        self.events, self.memo = course.role.source.events(u, Spec()), {}

    def __call__(self, events, late=0):
        key = tuple(e.op for e in events if e.key.endswith("/image")), late
        if key not in self.memo:
            r, s = told(self.course, self.u, events)
            law = records.law(r)
            self.memo[key] = dict(op=np.asarray(s["operation"]), query=np.asarray(s["query"]), time=np.asarray(s["time"], float), belief=belief(r), x=features(r), values={},
                                  risk=law.cdf(torch.full((len(r["tau_s"]), 1), value.HORIZON_S, dtype=torch.float64))[:, 0].numpy())
        return self.memo[key]

    def worth(self, o, i, how, action, ratio, price):
        """Value of the photo at row i, by nested simulation or by the learned network."""
        key = (how, action, ratio, price, i)
        if key not in o["values"]:
            if how == "nested":
                o["values"][key] = float(value.simulate(o["belief"][i: i + 1], self.answer, action, ratio, price, seed=self.seed + 17)[0][0])
            else:
                o["values"][key] = float(self.nets[ratio, price].values(o["x"][i: i + 1], (0.0, price, price))[0, action])
        return o["values"][key]

    def simulate(self, policy, ratio, price, late=0, limit=None):
        """What the policy does with the tool: passes with photos, and the pass and time of the replacement."""
        chance = np.random.default_rng([self.seed, 1103]).random(1 + max(e.op for e in self.events))
        ask = dict(none=lambda o, i: False, all=lambda o, i: True, periodic=lambda o, i: o["op"][i] % EVERY == 1, random=lambda o, i: chance[o["op"][i]] < 1 / EVERY,
                   risk=lambda o, i: 0.5 / ratio <= o["risk"][i] < 1 / ratio, nested=lambda o, i: self.worth(o, i, "nested", 1 + late, ratio, price) > 0,
                   learned=lambda o, i: self.worth(o, i, "learned", 1 + late, ratio, price) > 0)[policy]
        got = inspection.simulate(self.events, lambda ev: self(ev, late), ask, lambda o, i: o["risk"][i] >= 1 / ratio, late, limit)
        return dict(policy=policy, ratio=ratio, price=price, late=late, limit=limit, photos=got["photos"], op=got["op"], time=got["time"])


# ---- the study ----------------------------------------------------------------------------------------------------------------------------
def observation_model(course):
    """What a photo shows given the state just before it, from the fit tools: (P(result | state), its agreement with each tool when that tool is
    left out)."""
    rows, asked, empty = [], 0, 0
    wear = {str(k).split("/")[0]: v for k, v in course.role.labels.wear.items()}
    for u in course.role.fit:
        i = course.item(u)
        _, o = course.frozen([i])
        q = np.asarray(i.stream["query"])
        named = [str(e).split("/")[0] for e in np.asarray(i.stream["events"])[q]]
        on = np.array([n in wear for n in named])
        rows.append((o["gamma"][0][torch.from_numpy(q)].double().numpy()[on], np.array([wear[n] for n, x in zip(named, on) if x])))
        photos = {str(e).split("/")[0] for e, f in zip(i.stream["events"], i.stream["fresh"][:, 1]) if f}
        asked, empty = asked + len(named), empty + sum(n not in photos for n in named)
    left_out = [value.agreement(value.response([r for k, r in enumerate(rows) if k != j], (empty, asked)), [rows[j]])[0] for j in range(len(rows))]
    return value.response(rows, (empty, asked)), dict(zip(course.role.fit, left_out)), dict(asked=asked, empty=empty)


def noisier(answer, factor):
    """The same photo with sharper (0.5) or duller (2) classes; the chance of no usable photo stays."""
    p = answer[:, :-1] ** (1 / factor)
    return np.concatenate((p / p.sum(1, keepdims=True) * (1 - answer[:, -1:]), answer[:, -1:]), 1)


def table(b, answer, ratio, price, seed, budget=128):
    """[N, A] values of all actions by nested simulation, and their Monte Carlo errors."""
    got = [value.simulate(b, answer, a, ratio, price, seed=seed, outer=budget, inner=budget) for a in range(len(value.ACTIONS))]
    return np.stack([v for v, _ in got], 1), np.stack([e for _, e in got], 1)


def study(course, tools, high=HIGH, draws=DRAWS, ratios=RATIOS, prices=PRICES, epochs=40, log=print):
    """{"draws": records, "numbers": everything else} for the validation tools of a finished course."""
    if course.choosing or course.net.sampling:
        raise ValueError("photo policies need a network without refusals and with fixed speeds")
    if course.settings.decoder in ("mdn", "single"):
        raise ValueError("a photo can only inform a forecast that has wear states")
    begun, role = time.monotonic(), course.role
    answer, agree, count = observation_model(course)
    from v3.training.excluded import views as altered

    def rows(u, specs):
        got = records.forecasts(course, [u], specs, check=False, more=tuple(specs))
        return [(features(r), belief(r)) for r in got.values()]
    fit = {u: rows(u, {f"view{k}": s for k, s in enumerate(altered(role, u)[:3])}) for u in role.fit}
    watch = {u: rows(u, {f"view{k}": s for k, s in enumerate(monitor_views()[:3])}) for u in course.monitor} or {role.fit[0]: fit[role.fit[0]]}
    log(f"scenarios of {len(fit)} fit tools after {time.monotonic() - begun:.0f} s")
    nets, learned = {}, []
    for ratio in ratios:
        for price in prices:
            tables = [{u: (torch.cat([x for x, _ in v]), np.concatenate([table(b, answer, ratio, price, seed)[0] for _, b in v])) for u, v in part.items()} for part, seed in ((fit, 11), (watch, 12))]
            nets[ratio, price], report = value.learn(*tables, (0.0, price, price), epochs=epochs, seed=course.seed)
            learned.append(dict(ratio=ratio, price=price, **report))
    log(f"{len(nets)} action values learned after {time.monotonic() - begun:.0f} s")
    out = dict(answer=answer.tolist(), agreement=agree, photos=count, learned=learned, tools={})
    sampled = {}
    for u in tools:
        if u in role.fit or role.labels is not None and u in role.labels.tails:
            raise AssertionError(f"the role holds outcomes of {u}")
        r = records.forecasts(course, [u], {"natural": Spec()})[u, "natural"]
        b, x, one = belief(r), features(r), {}
        one["recovers"] = [value.recovers(b, answer, late) for late in (False, True)]
        one["judged"] = judged(b, x, answer, nets, high, ratios, prices)
        ask = Requests(course, u, answer, nets, course.seed)
        plays = [ask.simulate(p, ratio, value.REFERENCE["price"], late) for late in (0, 1) for ratio in ratios for p in POLICIES]
        plays += [ask.simulate(p, value.REFERENCE["ratio"], price, 0) for price in prices if price != value.REFERENCE["price"] for p in ("nested", "learned")]
        s = ask(ask.events)
        one.update(simulated=plays, times={int(o): float(t) for o, t, q in zip(s["op"], s["time"], s["query"]) if q})
        out["tools"][u] = one
        for d in range(draws if course.settings.adapter in ("private", "stochastic") else 0):
            got, stream = told(course, u, ask.events, seed=5000 + d)
            q = np.asarray(stream["query"])
            keep = ("n_tail", "n_turn", "p_mu", "p_sd", "log_branch", "log_pi", "log_not", "alpha", "beta", "mean_s", "quantiles_s", "tau_s", "parts_mean", "parts_var", "parts_weight")
            sampled[u, f"draw{d}"] = dict({k: got[k][q] for k in keep if k in got}, events=np.array([str(e) for e in np.asarray(stream["events"])[q]]))
        log(f"{u}: policies and {draws} draws after {time.monotonic() - begun:.0f} s")
    return dict(draws=sampled, numbers=out)


def judged(b, x, answer, nets, high, ratios, prices):
    """How good the choices of the learned value and of the small simulation are, by a simulation with a large budget and seeds of its own."""
    rows = []
    for ratio in ratios:
        for price in prices:
            cost = (0.0, price, price)
            big, error = table(b, answer, ratio, price, 97, high)
            again, _ = table(b, answer, ratio, price, 98, high)
            small, _ = table(b, answer, ratio, price, 21)
            fast = nets[ratio, price].values(x, cost)
            choice = {k: value.pick(v, cost) for k, v in dict(large=big, small=small, learned=fast, none=np.zeros_like(big)).items()}
            rows.append(dict(ratio=ratio, price=price, error=error.mean(0).tolist(), reversals=float((value.pick(again, cost) != choice["large"]).mean()),
                             regret={k: value.regret(again, c).tolist() for k, c in choice.items()}, chosen={k: c.tolist() for k, c in choice.items()},
                             difference=float(np.abs(fast[:, 1:] - big[:, 1:]).mean()),
                             noise={str(f): float((value.pick(table(b, noisier(answer, f), ratio, price, 97)[0], cost) != choice["small"]).mean()) for f in (0.5, 2.0)}))
    return rows


def run(one, root=None, log=print):
    """The study of one finished run, written beside its forecasts."""
    from v21.evaluation import records as files
    from v3.training import arms, keys, tasks
    from v3.training.course import Course

    root = tasks.home() if root is None else root
    out = tasks.folder(one, root)
    if (out / "study.json").exists():
        return out
    if not (out / "done.json").exists():
        raise FileNotFoundError(f"{out} is not finished")
    settings, how, options = arms.configure(one["arm"])
    role, monitor, tools = tasks.material(one["fold"], one["role"], one["rotations"], one["seed"], json.dumps(options, sort_keys=True))
    epochs = tasks.medians(one, root) if one["role"] == "refit" else None
    done = json.loads((out / "done.json").read_text(encoding="utf8"))
    # the stages keep the names of the devices that computed them; a missing one raises here, it is never trained again on another device
    course = Course(role, monitor, settings, how, one["seed"], epochs, lambda *_: None, keys.Disk(root / "stages"), places=done["places"])
    if course.keys != done["keys"]:
        raise ValueError(f"{out}: the finished run has other stages than this code would give it")
    gone = [k for k, name in course.keys.items() if not course.disk.has(name)]
    if gone:
        raise FileNotFoundError(f"{out}: the networks of {gone} are not in this folder")
    course.run()
    got = study(course, tools, log=log)
    if not (out / "draws.npz").exists():
        files.write(out / "draws.npz", dict(one, code=keys.code(), what="forecasts under draws of the adapter"), got["draws"])
    side = out / "study.tmp"
    side.write_text(json.dumps(dict(one, code=keys.code(), device=device.name(), **got["numbers"]), default=float), encoding="utf8")
    os.replace(side, out / "study.json")
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("arms", nargs="+")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--folds", type=int, nargs="+", default=list(range(10)))
    p.add_argument("--rotations", type=int, default=4, choices=(4, 9))
    p.add_argument("--only", type=int, nargs="+")
    p.add_argument("--element", action="store_true", help="the fold is the number of this array element")
    p.add_argument("--part", type=int, nargs=2, default=(0, 1), help="every n-th run, for many processes")
    a = p.parse_args()
    if a.element:
        a.folds = [int(os.environ["SLURM_ARRAY_TASK_ID"])]
    from v3.training import tasks

    device.use()
    every = [tasks.run_of(arm, s, f, f"inner{k}", a.rotations) for arm in a.arms for s in a.seeds for f in a.folds for k in a.only or range(a.rotations)]
    for one in every[a.part[0]::a.part[1]]:
        print(run(one), flush=True)


if __name__ == "__main__":
    main()
