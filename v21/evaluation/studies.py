"""Experiments on finished networks: V21-N1 (gate), N2 (repeated sources), N3 (what identifies the speed), Q2 (photos on request).

  python -m v21.evaluation.studies full --seeds 0 --folds 0 1 --rotations 4

`run` replays the validation tools of finished roles under interventions and stores forecasts; it reads no outcome. The
functions below it join outcomes to those files and return numbers per tool."""
import argparse
import itertools
import json
import os

import data.source  # noqa: F401
import numpy as np
import torch
from scipy.stats import spearmanr

from v21.data.events import NATURAL, where
from v21.data import streams
from v21.evaluation import inspection, policies, progression, records
from v21.evaluation import interventions as iv
from v21.evaluation.factorial import contrast
from v21.training import runs, store
from v21.training.replays import Item
from v21.training.crossfit import without_force
from v21.training.usefulness import SUBSETS, shapley

DRAWS, PASSES = 20, (8, 16, 24)
PRICES, REFERENCE, FEW = (0.02, 0.05, 0.1), dict(ratio=10, price=0.05), 5


def place(arm, seed, fold, k, rotations, code, root=None):
    return runs.place(arm, seed, fold, f"inner{k}", rotations, code, root) / "studies"


def subsets(course, item):
    """Forecasts of one replay with every combination of the fresh direct sources present."""
    x, o = iv.run(course, item)
    b, net, value = x["b"], course.net, x.get("value")
    out = {SUBSETS[0]: o["life"]}
    with iv.stages.resting(net):
        bank = net.without(b, o["encoded"])
        for keep in SUBSETS[1:]:
            out[keep] = net.branch(b, o, keep, x["base"] if keep[0] else without_force(x["base"]), value, bank=bank)["life"]
    return {"".join(str(int(v)) for v in k): records.record(item.stream, v) for k, v in out.items()}


def study(course, validation, draws=DRAWS, passes=PASSES):
    """(records {(tool, name): record}, numbers without outcomes) for the validation tools of one role."""
    rows, more = {}, {}
    for u in validation:
        item = course.role.item(u, whole=True)
        if item.target is not None:
            raise AssertionError(f"the role holds outcomes of {u}")
        for name, each in iv.usefulness(course, item, draws).items():
            rows.update({(u, f"{name}#{i}"): r for i, r in enumerate(each)})
        lost, new = iv.paths(course, item)
        rows.update({(u, f"path {k}"): dict(r, new_force=new) for k, r in lost.items()})
        rows.update({(u, f"subset {k}"): r for k, r in subsets(course, item).items()})
        s, more[u] = item.stream, dict(deliveries={}, speeds=None)
        there = [int(op) for op, q, f, m in zip(s["operation"], s["query"], s["fresh"][:, 0], s["slot_mask"][:, 1]) if q and f and m]
        for want in passes:
            op = next((v for v in there if v >= want), None)
            if op is not None and op < int(s["operation"].max()):
                more[u]["deliveries"][op] = iv.movement(iv.deliveries(course, u, op), op)
        if len(course.role.fit) and course.role.labels is not None:
            more[u]["photos"] = photos(course, u)
        if course.net.design.nodes > 1 and not course.net.expects:
            more[u]["speeds"] = {k: np.asarray(v).tolist() for k, v in iv.speeds(course, u).items()}
    return rows, more


class Requests:
    """The network on a tool whose photos exist only after chosen passes. Replays are kept, because policies ask alike."""

    def __init__(self, course, u):
        self.course, self.u, self.events, self.memo = course, u, course.role.source.events(u, iv.Spec()), {}
        rows, widths, gaps = [], [], []
        for v in course.role.fit:  # the state just before each photo, and what the photo's measurement then said
            i = course.role.item(v)
            o, q = course.predictions([i])[1], i.stream["query"]
            wear = {k.split("/")[0]: x for k, x in course.role.labels.wear.items()}
            named = [str(e).split("/")[0] for e in np.array(i.stream["events"])[q]]
            on = np.array([n in wear for n in named])
            rows.append((o["state"]["gamma"][0][torch.from_numpy(q)].numpy()[on], np.array([wear[n] for n, x in zip(named, on) if x])))
            lo, hi = o["life"][0].quantile([0.05, 0.95])[torch.from_numpy(q)].numpy().T
            widths.append(np.median(np.log(hi / lo)))
            gaps.append(np.median(np.diff(i.stream["time"][q])))
        self.answer, self.width, self.gap = inspection.response(rows), float(np.mean(widths)), float(np.mean(gaps))

    def __call__(self, events, late=0):
        key = tuple(e.op for e in events if e.key.endswith("/image")), late
        if key not in self.memo:
            role, net = self.course.role, self.course.net
            s = streams.stream(events, NATURAL, role.assets, role.source.texts)
            n = len(s["time"])
            x, o = iv.run(self.course, Item(self.u, iv.Spec(), s, role.anchors.trace(self.u, s), damage=np.full((n, 3), np.nan), twin=np.full(n, -1)))
            life, post = o["life"][0], o["state"]["filtered"].posterior[0]
            looks = {0: inspection.lookahead(life, self.answer)}
            if late:
                looks[1] = inspection.lookahead(life, self.answer, delay=self.gap, moves=inspection.state_moves(net, post, net.controls(x["b"])[0], self.gap))
            lo, hi = life.quantile([0.05, 0.95]).numpy().T
            self.memo[key] = dict(op=s["operation"], query=s["query"], time=s["time"], width=np.log(hi / lo), risk=1 - life.sf(torch.tensor([300.0], dtype=torch.float64))[:, 0].numpy(), looks=looks)
        return self.memo[key]

    def simulate(self, name, ratio, price, late, limit):
        ask = {"none": lambda o, i: False, "all": lambda o, i: True, "every fourth": lambda o, i: o["op"][i] % 4 == 1, "width": lambda o, i: o["width"][i] > self.width,
               "risk": lambda o, i: 0.5 / ratio <= o["risk"][i] < 1 / ratio,
               "expected value": lambda o, i: inspection.value({k: v[i: i + 1] for k, v in o["looks"][late].items()}, ratio, price)[0] > 0}[name]
        got = inspection.simulate(self.events, lambda ev: self(ev, late), ask, lambda o, i: o["risk"][i] >= 1 / ratio, late, limit)
        return dict(policy=name, ratio=ratio, price=price, late=late, limit=limit, photos=got["photos"], op=got["op"], time=got["time"])


def photos(course, u, ratios=policies.RATIOS, prices=PRICES):
    """What every photo policy does with tool u, and what each photo was expected to show and to change. No outcome is read."""
    r, out = Requests(course, u), []
    for late, ratio in itertools.product((0, 1), ratios):
        for name in ("none", "all", "every fourth", "width", "risk"):
            out.append(r.simulate(name, ratio, None, late, None))
        out += [r.simulate("expected value", ratio, p, late, None) for p in prices]
    for name in ("every fourth", "width", "risk", "expected value"):
        out.append(r.simulate(name, REFERENCE["ratio"], REFERENCE["price"], 0, FEW))
    o = r(r.events)
    ends = np.flatnonzero(o["query"])
    after = [np.flatnonzero(o["op"] == o["op"][i])[-1] for i in ends]
    look = o["looks"][0]
    return dict(simulated=out, response=r.answer.tolist(), width=r.width, gap_s=r.gap, times={int(o["op"][i]): float(o["time"][i]) for i in ends},
                before=dict(op=o["op"][ends].tolist(), chance=look["p"][ends].tolist(), risk_if=look["risk"][ends].tolist(), risk=o["risk"][ends].tolist(), risk_after=o["risk"][after].tolist()))


def run(arm, seed, fold, k, rotations=4, root=None, code=None):
    code = store.code() if code is None else code
    out = place(arm, seed, fold, k, rotations, code, root)
    if (out / "numbers.json").exists():
        return out
    course, validation = iv.trained(arm, seed, fold, k, rotations, root)
    rows, more = study(course, validation)
    if not (out / "forecasts.npz").exists():
        records.write(out / "forecasts.npz", dict(arm=arm, seed=seed, fold=fold, role=f"inner{k}", rotations=rotations, code=code, commit=runs.commit(), draws=DRAWS), rows)
    side = out / "numbers.tmp"
    side.write_text(json.dumps(more), encoding="utf8")
    os.replace(side, out / "numbers.json")
    return out


# ---- with outcomes ---------------------------------------------------------------------------------------------------
def on(r, y):
    """(positions of scored events, their remaining seconds)"""
    keep = np.flatnonzero([y.get(e) is not None and y[e] > 0 for e in r["events"]])
    return keep, np.array([y[e] for e in r["events"][keep]], float)


def losses(r, y):
    """Log score and absolute error of the mean at the scored events."""
    keep, t = on(r, y)
    life = records.lifetime(r)[torch.from_numpy(keep)]
    return -life.log_pdf(torch.from_numpy(t)).numpy(), abs(life.mean().numpy() - t)


def gate_effect(rows, u, y):
    """One tool: change of log score and error under every intervention, movement of the forecast, sign of the usefulness."""
    mine = {n: r for (v, n), r in rows.items() if v == u}
    own = mine["own#0"]
    keep, _ = on(own, y)
    base, mean = losses(own, y), records.lifetime(own).mean().numpy()[keep]
    out, names = {}, sorted({n.split("#")[0] for n in mine if "#" in n} - {"own"})
    for name in names:
        each = [r for n, r in mine.items() if n.startswith(name + "#")]
        nll, mae = np.mean([[v.mean() for v in losses(r, y)] for r in each], 0)
        moved = np.mean([abs(records.lifetime(r).mean().numpy()[keep] - mean).mean() for r in each])
        out[name] = dict(nll=float(nll - base[0].mean()), mae_s=float(mae - base[1].mean()), moved_s=float(moved))
    best = iv.bound({k: [mine[f"{k}#0"]] for k in ("trust force", "trust photo", "trust report")}, y)
    out["best single source, known afterwards"] = dict(nll=float(best - base[0].mean()))
    full = {k: torch.from_numpy(losses(mine["subset " + "".join(str(int(v)) for v in k)], y)[0]) for k in SUBSETS}
    gain = shapley(full).numpy()
    if "value" in own:
        value, new = own["value"][keep], own["new"][keep] & (own["value"][keep] != 0)
        for m, name in enumerate(("force", "photo", "report")):
            if new[:, m].any():
                g, v = gain[new[:, m], m], value[new[:, m], m]
                out[f"usefulness of {name}"] = dict(n=int(new[:, m].sum()), measured=float(g.mean()), predicted=float(v.mean()), same_sign=float((np.sign(g) == np.sign(v)).mean()),
                                                    always_positive=float((g > 0).mean()), rank=float(spearmanr(g, v).statistic) if len(g) > 2 and np.ptp(v) > 0 and np.ptp(g) > 0 else None)
    lost = {k: losses(mine[f"path {k}"], y)[0] for k in ("own", "both", "neural", "physical")}
    there = mine["path own"]["new_force"][keep]
    if there.any():
        d = {k: float((v - lost["own"])[there].mean()) for k, v in lost.items() if k != "own"}
        out["force recording lost"] = dict(d, interaction=d["both"] - d["neural"] - d["physical"], n=int(there.sum()))
    return out


def over_tools(per_role):
    """[{tool: {intervention: {number}}}] -> contrasts over tools; a tool judged by several roles counts once."""
    pool = {}
    for r in per_role:
        for u, table in r.items():
            for name, row in table.items():
                for k, v in row.items():
                    if v is not None:
                        pool.setdefault((name, k), {}).setdefault(u, []).append(v)
    out = {}
    for (name, k), d in sorted(pool.items()):
        tools = sorted(d)
        out.setdefault(name, {})[k] = contrast([float(np.mean(d[u])) for u in tools], tools)
    return out


def photo_table(numbers, ends, lives, known=None):
    """{(policy, ratio, price paid, late, limit): costs}. numbers {tool: result of `photos`}; ends {tool: seconds}; lives {tool: lives of
    its fit tools}. Policies without a price are charged each of the prices. The bound replaces at the last pass before the end."""
    rows = {}
    for u, p in numbers.items():
        times, mean = {int(k): v for k, v in p["times"].items()}, float(np.mean(lives[u]))
        for s in p["simulated"]:
            for price in (s["price"],) if s["price"] is not None else PRICES:
                for unused in (0.0, 1.0):
                    rows.setdefault((s["policy"], s["ratio"], price, s["late"], s["limit"], unused), {})[u] = inspection.scored(s, times, ends[u], s["ratio"], price, mean, unused)
        last = max([t for t in times.values() if t < ends[u]], default=None)
        for unused in (0.0, 1.0):
            rows.setdefault(("bound", None, None, 0, None, unused), {})[u] = inspection.scored(dict(photos=[], time=last), times, ends[u], 1, 0.0, mean, unused)
    return {k: dict(policies.table(v), photos=float(np.mean([r["photos"] for r in v.values()]))) for k, v in rows.items()}


def photo_check(p, wear, cuts=inspection.CUTS_UM):
    """Was the expected photo the real one? Log score of the wear class against the classes' overall chances, and expected against
    real change of the 300 s risk. wear {pass number: um} of the tool."""
    b = p["before"]
    on = [i for i, op in enumerate(b["op"]) if op in wear]
    y = np.digitize([wear[b["op"][i]] for i in on], cuts)
    chance, after = np.array(b["chance"])[on], np.array(b["risk_if"])[on]
    plain = np.mean(p["response"], 0)
    picked = after[np.arange(len(on)), y]
    before, real = np.array(b["risk"])[on], np.array(b["risk_after"])[on]
    return dict(n=len(on), log_score=float(-np.log(chance[np.arange(len(on)), y]).mean()), log_score_flat=float(-np.log(plain[y]).mean()),
                expected_change=float(abs(picked - before).mean()), real_change=float(abs(real - before).mean()),
                agreement=float(np.corrcoef(picked - before, real - before)[0, 1]) if np.ptp(picked - before) > 0 and np.ptp(real - before) > 0 else None)


def repeated(numbers, relative=1e-6):
    """Largest movement per kind of delivery over tools and passes; and whether a repeat left everything as it was, relative to
    a remaining life of 1000 s."""
    out = {}
    for tool in numbers.values():
        for kinds in tool["deliveries"].values():
            for kind, moments in kinds.items():
                for when, row in moments.items():
                    d = out.setdefault(kind, {}).setdefault(when, dict(mean_s=[], risk300=[], state=[]))
                    d["mean_s"].append(abs(row[0])), d["risk300"].append(abs(row[1])), d["state"].append(max(map(abs, row[2:])))
    result = {k: {w: {n: dict(mean=float(np.mean(v)), max=float(np.max(v))) for n, v in d.items()} for w, d in m.items()} for k, m in out.items()}
    for k in ("report repeated", "recording repeated"):
        if k in result:
            result[k]["unchanged"] = bool(all(d["mean_s"]["max"] <= 1000 * relative and d["risk300"]["max"] <= relative and d["state"]["max"] <= relative for d in result[k].values()))
    return result


def later_rate(t, b, w, start):
    """um per 100 s after the reading number `start`, from pairs at the same position; None with fewer than two positions."""
    rates = []
    for x in range(1, 5):
        at = np.flatnonzero((b == x) & (np.arange(len(t)) >= start))
        if len(at) > 1:
            rates.append((w[at[-1]] - w[at[0]]) / (t[at[-1]] - t[at[0]]) * 100)
    return float(np.mean(rates)) if len(rates) > 1 else None


def speed_ranks(per_role, readings, shares=(0.25, 0.5, 0.75)):
    """Does the speed inferred up to a share of the passes rank tools by the wear they gain afterwards? per_role: numbers of
    `study`; readings {tool: (t, b, w)}. One value per tool, the mean over its roles; exact or sampled permutation test."""
    out = {}
    for share in shares:
        gain = {u: later_rate(*r, round(share * len(r[0]))) for u, r in readings.items()}
        for info in iv.INFORMATION:
            x = {}
            for numbers in per_role:
                for u, n in numbers.items():
                    if n["speeds"] and gain.get(u) is not None:
                        s = n["speeds"][info]
                        x.setdefault(u, []).append(s[max(0, round(share * len(s)) - 1)][0])
            tools = sorted(x)
            if len(tools) < 4:
                continue
            a, g = np.array([np.mean(x[u]) for u in tools]), np.array([gain[u] for u in tools])
            rho = float(spearmanr(a, g).statistic)
            rng = np.random.default_rng(0)
            order = itertools.permutations(range(len(tools))) if len(tools) <= 7 else (rng.permutation(len(tools)) for _ in range(5000))
            null = [spearmanr(a[list(p)], g).statistic for p in order]
            out[f"{info} at {share:.0%}"] = dict(rank_correlation=rho, p_one_sided=float(np.mean(np.array(null) >= rho - 1e-12)), tools=len(tools),
                                                 speed=dict(zip(tools, a.tolist())), later_um_per_100s=dict(zip(tools, g.tolist())))
    return out


def network_wear(r, tool, shares=(0.25, 0.5, 0.75)):
    """Rows like progression.compare for the network, which saw no reading: its wear at the newest pass of the position plus its
    rate at the end of the prefix. tool: (t, b, w) of the readings that judge it."""
    t, b, w = tool
    at = {round(float(v), 3): i for i, v in enumerate(r["tau_s"])}
    place = [at.get(round(float(v), 3)) for v in t]
    if any(p is None for p in place):
        raise ValueError("a reading belongs to no pass of this forecast")
    out = []
    for share in shares:
        n = max(1, round(share * len(t)))
        rate = r["mean_rate"][place[n - 1]]
        for j in range(n, len(t)):
            same = [i for i in range(n) if b[i] == b[j]]
            if same:
                i = same[-1]
                out.append(dict(model="network without readings", share=share, ahead=j - n + 1, error=float(r["wear"][place[i]] + rate * (t[j] - t[i]) / 100 - w[j]), sd=float("nan"), position_hidden=False))
    return out


def wear_table(rows_by_tool, bands=((1, 4), (5, 8), (9, 99))):
    """{tool: [rows]} -> {(model, hidden, share, band): contrast of the per-tool mean absolute error}"""
    out = {}
    for u, rows in rows_by_tool.items():
        for r in rows:
            band = next(f"{a}-{b}" for a, b in bands if a <= r["ahead"] <= b)
            out.setdefault((r["model"], r["position_hidden"], r["share"], band), {}).setdefault(u, []).append(abs(r["error"]))
    return {k: contrast([float(np.mean(d[u])) for u in sorted(d)], sorted(d)) for k, d in sorted(out.items())}


def readings(tools):
    """{tool: (time, position, um)} of the measured wear."""
    from data.features import series
    from v21.data.events import released
    from v21.training import roles
    y = roles.outcomes(tools)
    return progression.rows(y.wear, {u: series(u, released()[u]) for u in tools}, where)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("arms", nargs="+")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--folds", type=int, nargs="+", default=list(range(10)))
    p.add_argument("--rotations", type=int, default=4)
    a = p.parse_args()
    torch.set_num_threads(1)
    runs.lowest_priority()
    for arm, seed, fold, k in itertools.product(a.arms, a.seeds, a.folds, range(a.rotations)):
        try:
            print(run(arm, seed, fold, k, a.rotations), flush=True)
        except FileNotFoundError as e:
            print("not finished:", e, flush=True)


if __name__ == "__main__":
    main()
