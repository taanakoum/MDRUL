"""One tool followed through the whole model, packet by packet (V3 handbook 17, "Final acceptance and handover").

For every packet: which roots came for the first time, which were repeats and which were refused; the memory before and after; the
probability of every speed and phase; the four states; the life under each of the four experts at each of nine speeds; which branches may
answer and with what weight; the probability that the endpoint lies behind; the forecast before and after the registered correction; the gain;
simulated wear; and what each action would cost. The same tool is then followed again with a repeated, a missing, a delayed, a mislabelled and
a damaged delivery and with a second question at the same moment. Everything is computed by the online session of `deployment`, and
compared with the ordinary pass of the same packets.

    python -m v3.evaluation.trace full --fold 0 --role inner0          writes trace.npz and trace.md beside the run

The trace holds no outcome: it belongs to a tool that the run never learned from."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import data.source  # noqa: F401
import numpy as np
import torch

from v3 import device
from v3.decisions import study, value
from v3.evaluation import deployment, records
from v3.models import selection
from v3.uncertainty.calibrate import Calibrated
from v21.data.events import NATURAL, Spec
from v21.training.stages import resting

TIMES = (100.0, 300.0, 600.0, 1200.0, 2400.0, 4800.0)
BRANCHES = ("physical", "neural", "crossing of the wear paths")
CHANGES = ("as it came", "repeated", "missing", "delayed", "mislabelled", "damaged", "told again", "asked twice")
EXTRA = ("repeated", "told again", "asked twice")   # one more packet at the same moment: the same content, only its report, nothing


def changed(course, u, kind, at, length=2):
    """(item, events that made it) of tool u with one change to its deliveries from pass `at` on."""
    from wp05.replay import Event, View

    events = course.role.source.events(u, Spec())
    if kind in EXTRA:
        k = next(i for i, e in enumerate(events) if e.op == at and e.query)
        e = events[k]
        extra = Event(f"{e.key}/again", e.op, e.time, e.raw if kind == "repeated" else (), e.report if kind != "asked twice" else None, query=False)
        events = [*events[: k + 1], extra, *events[k + 1:]]
        return study.item_of(course, u, events), events, NATURAL
    spec = {"as it came": Spec(), "missing": Spec(View("physical", "fixed_block", onset=at, length=length, hidden="F"), "source_outage", at, length), "delayed": Spec(View("physical", delay=1), "delayed"),
            "mislabelled": Spec(NATURAL, "contradiction", at, length, contradict=True), "damaged": Spec(NATURAL, "degraded", at, length, force="force-hbgap-severe")}[kind]
    return course.item(u, spec), course.role.source.events(u, spec), spec.view


def paths(course, st, who, seed=0, many=256):
    """Quantiles of simulated wear in micrometres after 100, 200, 400 and 800 s, by the learned process from the present state."""
    if course.wear is None:
        return None
    scale = course.facts["wear_sd"]
    w = dict(times=torch.tensor([[1.0, 2.0, 4.0, 8.0]], dtype=torch.float64), h=st["slow"][0], context=st["context"][0], common=st["common"][0] / scale, log_w=st["log_w"][0],
             speed=who["speed"][0], shift=who["shift"][0], controls=st["told"][0, :, :3])
    o = course.simulate(w, many, 9000 + seed)
    return np.quantile(o["mean"][0].double().numpy() * scale, (0.05, 0.5, 0.95), axis=0).T


def look(course, session, r, before, answer, correction, ratio, price, seed):
    """Everything about the newest packet, as arrays."""
    o, laws, st, net = r["o"], r["laws"], session.state, course.net
    q = lambda v: v.detach().double().reshape(-1).numpy()  # noqa: E731
    at = torch.tensor([TIMES], dtype=torch.float64)
    out = {f"{k}_after": q(st[k]) for k in ("fast", "slow")} | {f"{k}_before": q(before[k]) if before is not None else np.zeros_like(q(st[k])) for k in ("fast", "slow")}
    out.update(time_s=q(st["time"]), mass=st["log_w"].exp().reshape(-1, 8).double().numpy(), states=q(o["gamma"]), states_before=q(o["prior_gamma"]), integrity=q(o["trust"]), gain=q(o["gain"]),
               wear_um=q(st["common"]), new_roots=q(r["x"]["b"]["unconsumed"] * r["x"]["b"]["fresh"]), surprise=q(o["surprise"]), cdf=q(laws["mix"].cdf(at)), mean_s=q(laws["mix"].mean()))
    if "value" in o:
        out["useful"] = q(net.utility.location(o["value"]))
    if "crossed" in o:
        out["absorbed"] = q(o["crossed"])
    if laws["log_omega"] is not None:
        d = laws["log_omega"].shape[1]
        first, second = laws["N"].part.moments()
        out.update(experts_mean_s=first.detach().reshape(d, 4).double().numpy(), experts_sd_s=(second - first**2).clamp_min(0).sqrt().detach().reshape(d, 4).double().numpy(),
                   expert_weight=laws["log_omega"].exp().detach().reshape(d, 4).double().numpy())
    use = np.array([laws["P"] is not None and "P" in course.settings.branches, "N" in course.settings.branches or laws["P"] is None, False])
    share = np.zeros(3)
    share[: 2] = q(laws["branch"].exp())[:2] if laws["branch"] is not None else (0.0, 1.0)
    out.update(may_answer=use, branch_weight=share, behind=q(laws["part"]["log_pi"].exp()) if laws["part"] is not None else np.array([math.nan]))
    out["cdf_corrected"] = q(Calibrated(laws["mix"], correction).cdf(at)) if correction is not None else np.full(len(TIMES), math.nan)
    got = paths(course, st, o["who"], seed)
    if got is not None:
        out["wear_paths_um"] = got
    if laws["log_omega"] is not None and answer is not None and "moves" not in out:
        one = r["x"]["items"][0]
        whole = one.stream
        one.stream = dict({k: v[-1:] for k, v in whole.items()}, query=np.ones(1, bool))
        try:
            rec = records.of_pass(course, o, r["x"], laws, r["x"]["b"]["valid"])[0]
            rec.update(records.wide(course, o, r["x"], laws, r["x"]["b"]["valid"]))
        finally:
            one.stream = whole
        b = study.belief(rec)
        v, e = study.table(b, answer, ratio, price, seed)
        life = torch.tensor([[float(b.gap[0]), value.HORIZON_S]], dtype=torch.float64)
        risk = q(laws["mix"].cdf(life))
        out.update(photo_value=v[0], photo_value_error=e[0], action_cost=np.array([1.0, ratio * risk[0] + 1 - risk[0], ratio * risk[1]]))
    return out


def story(course, u, kind, at, answer=None, correction=None, packets=None, ratio=10.0, price=value.REFERENCE["price"], seed=0):
    """{names, arrays [packets, ...], roots, difference from the ordinary pass} of one way in which the evidence of tool u can come."""
    item, events, view = changed(course, u, kind, at)
    n = min(packets or 10**6, len(item.stream["time"]))
    item = deployment.first(course, item, n)
    from_event = selection.roots(events, view)
    sent = {e.key: {r.key for r in e.raw} for e in events}                       # what a delivery contains, also what the replay drops as already known
    plain = {e for v in selection.roots(course.role.source.events(u, Spec()), NATURAL).values() for m in v[0].values() for e in m}
    session, rows, seen, ledger, steps = deployment.Online(course, item), [], set(), [], []
    with torch.no_grad(), resting(course.net):
        for i in range(n):
            before = None if session.state is None else {k: v.clone() for k, v in session.state.items()}
            r = session.tell()
            steps.append((deployment.numbers(r["laws"]), session.state))
            rows.append(look(course, session, r, before, answer, correction, ratio, price, seed + i))
            name = str(item.stream["events"][i])
            brought = {k for m in from_event[name][0].values() for k in m}
            used = r["x"]["items"][0]
            kept = getattr(used, "kept", None)
            offered = getattr(used, "offered", None)
            refused = {k for m, v in from_event[name][0].items() if kept is not None and offered[-1][m] and not kept[-1][m] for k in v}
            again = sent.get(name.removesuffix("/delayed"), set()) & seen
            ledger.append(dict(packet=name, accepted=sorted(brought - seen - refused), refused=sorted(refused), repeated=sorted(again)))
            seen |= brought
    whole = deployment.replayed(course, item, steps)
    keys = set.intersection(*(set(r) for r in rows))
    return dict(kind=kind, tool=u, roots=ledger, never_came=sorted(plain - seen) if n == len(item.stream["time"]) and packets is None else None, difference=whole,
                arrays={k: np.stack([r[k] for r in rows]) for k in sorted(keys)})


def follow(course, u, at=None, packets=None, correction=None, kinds=CHANGES, photos=True, log=print):
    """The stories of all kinds. at: the pass at which the change begins, by default a third into the tool's recording. photos: also what a photo
    and every action are worth."""
    ops = np.asarray(course.item(u).stream["operation"])
    at = int(ops[len(ops) // 3]) if at is None else at
    answer = study.observation_model(course)[0] if photos else None
    out = {}
    for kind in kinds:
        out[kind] = story(course, u, kind, at, answer, correction, packets)
        log(f"{u}, {kind}: {len(out[kind]['roots'])} packets, largest difference from the ordinary pass {max(out[kind]['difference'].values()):.1e}")
    return out, at


def page(stories, at, header):
    """The trace for a reader: one table per story, numbers from the arrays."""
    lines = [f"# One tool through the whole model: {header['tool']}", "",
             f"Run `{header['arm']}`, seed {header['seed']}, fold {header['fold']}, {header['role']}; code `{header['code'][:12]}`. The network never learned from this tool, and the page holds no outcome.",
             f"The change of each story begins at pass {at}. Times in seconds, wear in micrometres. Full arrays are in `trace.npz`.", ""]
    for kind, s in stories.items():
        a = s["arrays"]
        lines += [f"## {kind[0].upper() + kind[1:]}", "", f"Largest relative difference between this packet-by-packet run and the ordinary pass: {max(s['difference'].values()):.1e}."]
        extra = [i for i, r in enumerate(s["roots"]) if r["packet"].endswith("/again")]
        if extra:                                                                # the reading sees the memory that its own packet has just changed
            i = extra[0]
            lines.append(f"The extra packet moved the mean life by {100 * abs(a['mean_s'][i][0] / a['mean_s'][i - 1][0] - 1):.2g}% and the chance of an end within 300 s by {abs(a['cdf'][i][1] - a['cdf'][i - 1][1]):.1e}; memory and state stayed.")
        if s["never_came"]:
            lines.append(f"Recorded but never delivered: {len(s['never_came'])} roots.")
        lines += ["", "| Packet | Time | New roots | Repeated | Refused | Most likely state | Wear now | Mean life | Behind | Within 300 s | Physical / neural weight | Median gain |", "|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---|---:|"]
        for i, r in enumerate(s["roots"]):
            k = int(a["states"][i].argmax())
            lines.append(f"| {r['packet']} | {a['time_s'][i][0]:.0f} | {len(r['accepted'])} | {len(r['repeated'])} | {len(r['refused'])} | {('normal', 'transition', 'worn', 'critical')[k]} {a['states'][i][k]:.2f} | "
                         f"{a['wear_um'][i][0]:.1f} | {a['mean_s'][i][0]:.0f} | {a['behind'][i][0]:.3f} | {a['cdf'][i][1]:.3f} | {a['branch_weight'][i][0]:.2f} / {a['branch_weight'][i][1]:.2f} | {np.median(a['gain'][i]):.3f} |")
        lines.append("")
    return "\n".join(lines)


def write(folder, stories, at, header):
    folder = Path(folder)
    flat = {f"{kind.replace(' ', '_')}/{k}": v for kind, s in stories.items() for k, v in s["arrays"].items()}
    np.savez_compressed(folder / "trace.npz", **flat, header=json.dumps(dict(header, at=at, times=TIMES, branches=BRANCHES, stories={k: {n: v for n, v in s.items() if n != "arrays"} for k, s in stories.items()})))
    (folder / "trace.md").write_text(page(stories, at, header), encoding="utf8", newline="\n")
    return hashlib.sha256((folder / "trace.npz").read_bytes()).hexdigest()


def main():
    from v3.training import keys, tasks

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("arm")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--role", default="inner0")
    p.add_argument("--rotations", type=int, default=4, choices=(4, 9))
    p.add_argument("--tool")
    a = p.parse_args()
    device.use("cpu")
    course, tools, out = deployment.finished(tasks.run_of(a.arm, a.seed, a.fold, a.role, a.rotations))
    course.paths()
    u = a.tool or tools[0]
    if u not in tools:
        raise SystemExit(f"{u} is not a tool that this run never saw: {tools}")
    fixed = tasks.home() / "locked" / keys.code()[:12] / f"{a.arm}-uncertainty.json"
    correction = None
    if fixed.exists():
        rows = json.loads(fixed.read_text(encoding="utf8"))["frozen"]
        correction = (rows.get(f"{a.fold}/all") or rows[f"{a.fold}/{a.seed}"])["map"]
    stories, at = follow(course, u, correction=correction)
    print(write(out, stories, at, dict(tool=u, arm=a.arm, seed=a.seed, fold=a.fold, role=a.role, code=keys.code(), corrected=correction is not None)))


if __name__ == "__main__":
    main()
