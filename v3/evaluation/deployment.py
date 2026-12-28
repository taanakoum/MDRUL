"""The model as it would run beside a machine: one tool, one packet at a time (V3 handbook 11, 12 "Scaling", 17).

`Online` keeps the state of the tool and the encoded captures between two packets and never looks at a later one. `replayed` runs a whole tool
that way and compares every forecast with the one of the ordinary pass, which reads the tool as a batch. `latency` times single packets after a
warm-up; `panel` counts weights and the memory between packets. Times mean something only on a computer that does nothing else.

    python -m v3.evaluation.deployment full --fold 0 --role inner0          (inside a cluster job; writes deployment.json beside the run)"""
import argparse
import json
import os
import time

import data.source  # noqa: F401
import numpy as np
import torch

from v3 import device
from v3.models import selection
from v3.models.mdrul import STATE
from v21.data import streams
from v21.models.network import cosine, pick
from v21.training.replays import Item
from v21.training.stages import resting

QUANTILES = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)
WARM, ASKED = 100, 1000


def first(course, item, n):
    """The item as it was after its first n packets. The physical forecast is made again from those packets alone."""
    n = min(n, len(item.stream["time"]))
    s, role = streams.cut(item.stream, n), course.role
    base = role.anchors.trace(item.tool, s) if role.inputs == "all" else {k: v[:n] for k, v in item.base.items()}
    out = Item(item.tool, item.spec, s, base, damage=np.full((n, 3), np.nan), twin=np.full(n, -1))
    out.inside, out.record = n, None
    return course.dress(out)


def last(x, n):
    """The entries of the newest packet from tensors [1, L, ...]."""
    return {k: v[:, n - 1: n] if torch.is_tensor(v) and v.ndim > 1 and v.shape[1] == n else v for k, v in x.items()}


class Online:
    """One tool while it runs. An arm that samples the tool's speed, or that refuses evidence, reads its packets again at every step: its draws
    or choices are renewed as the past grows. Every other arm needs the state and the encoded captures only."""

    def __init__(self, course, item):
        self.course, self.net, self.item, self.n = course, course.net, item, 0
        self.streaming = not course.net.sampling and not course.choosing
        self.state, self.encoded, self.trust, self.seconds = None, None, None, {}

    def tell(self, items=None):
        """The next packet arrives. Returns the forecast after it: law, parts and the numbers behind them."""
        n = self.n = self.n + 1
        with torch.no_grad(), resting(self.net):
            begun = time.perf_counter()
            item = first(self.course, self.item, n) if items is None else items[n - 1]
            if self.course.choosing:                                             # from what has been delivered by now, and rebuilt from no more than that
                item = selection.select(self.net, self.course.role, item, lambda i: first(self.course, i, n), lambda i: self.course.batch([i], chosen=True)["b"])
            x = self.course.batch([item], chosen=True)
            sync()
            read = time.perf_counter()
            o, one = self.whole(x) if not self.streaming else self.step(x, n)
            laws = self.course.laws(o, one, one["b"]["valid"])
            sync()
            self.seconds = dict(read=read - begun, think=time.perf_counter() - read)
        return dict(laws=laws, o=o, x=one)

    def whole(self, x):
        n = self.n
        o = self.net(x["b"], keep_tasks=True)
        one = last_of(x, n)
        cut = {k: v[:, n - 1: n] for k, v in o.items() if torch.is_tensor(v) and v.ndim > 1 and v.shape[1] == n}
        who = {k: v[:, n - 1: n] if v.shape[1] == n else v for k, v in o["who"].items()}
        cut.update(who=who, state=last(o["state"], n), read=last(o["read"], n))
        self.state = cut["state"]
        return cut, one

    def step(self, x, n):
        net, b = self.net, x["b"]
        one = last_of(x, n)
        new = net.encode(dict(one["b"], memory=torch.full_like(one["b"]["memory"], -1)))   # the new packet alone
        if n == 1:
            self.who = net.people(1)
            self.state, self.encoded, self.trust = net.initial(b, self.who, 1), new, torch.zeros(1, 0, 3)
        else:
            self.encoded = {k: v if new[k] is None else torch.cat((v, new[k]), 1) if torch.is_tensor(v) else v for k, v in self.encoded.items()}
            before = b["memory"][:, n - 1: n, :, 0]                              # the one number of a capture that looks back: how it differs from the last one
            known = one["b"]["fresh"] & one["b"]["valid"][..., None] & (before >= 0)
            novelty = torch.where(known, 1 - cosine(new["s"], pick(self.encoded["s"], before)), 0.0)
            self.encoded.update(novelty=torch.cat((self.encoded["novelty"][:, :-1], novelty), 1), novelty_known=torch.cat((self.encoded["novelty_known"][:, :-1], known.float()), 1))
        now, idx = net.ref.direct(one["b"]), last(net.ref.index(b), n)
        root = one["b"]["unconsumed"] * (one["b"]["fresh"] & one["b"]["valid"][..., None])
        trust = torch.cat((self.trust, torch.zeros(1, 1, 3)), 1)
        st, info, task, _ = net.step(b, self.encoded, self.state, self.who, torch.full((1, 1), n - 1), idx, now, root, trust)
        self.state, self.trust = st, torch.cat((self.trust, task["r"].detach()), 1)
        task = {k: v for k, v in task.items() if torch.is_tensor(v)}
        return dict(info, state=st, who=self.who, read=task, trust=task["r"], now=now, encoded=self.encoded, direct=net.assemble(info, st)), one

    def carried_bytes(self):
        """What has to be kept until the next packet: the state, and the encoded captures."""
        size = lambda d: sum(v.numel() * v.element_size() for v in d.values() if torch.is_tensor(v))  # noqa: E731
        return dict(state=size({k: self.state[k] for k in STATE}), captures=size(self.encoded) if self.encoded is not None else 0)


def record(course, r, wide=False):
    """The stored form of the newest forecast of a session (`records.of_pass`), one row. It is written for every packet, also one between two passes."""
    from v3.evaluation import records

    item, on = r["x"]["items"][0], r["x"]["b"]["valid"]
    whole = item.stream
    item.stream = dict({k: v[-1:] for k, v in whole.items()}, query=np.ones(1, bool))
    offered = {k: getattr(item, k) for k in ("offered", "kept") if getattr(item, k, None) is not None}
    for k, v in offered.items():
        setattr(item, k, v[-1:])
    try:
        out = records.of_pass(course, r["o"], r["x"], r["laws"], on)[0]
        if wide:
            out.update(records.wide(course, r["o"], r["x"], r["laws"], on))
    finally:
        item.stream = whole
        for k, v in offered.items():
            setattr(item, k, v)
    return out


def last_of(x, n):
    """The batch reduced to its newest packet."""
    return dict(x, b=last(x["b"], n), base=last(x["base"], n))


def sync():
    if device.kind() == "cuda":
        torch.cuda.synchronize()


def numbers(laws):
    q = torch.tensor(QUANTILES, dtype=torch.float64)
    out = dict(mean_s=laws["mix"].mean(), quantiles_s=laws["mix"].quantile(q), neural_mean_s=laws["N"].mean())
    if laws["part"] is not None:
        out["crossed"] = laws["part"]["log_pi"].exp()
    if laws["branch"] is not None:
        out["branches"] = laws["branch"].exp()
    return {k: v.detach().double() for k, v in out.items()}


def replayed(course, item, steps=None):
    """Largest difference between the online session and the ordinary pass of the same tool, for every number of `numbers` and for the state:
    {name: relative difference}. Both come from the same network; what differs is what each of them could see. steps: [(numbers, state)] of a
    session that has already been through this item."""
    with torch.no_grad(), resting(course.net):
        x = course.batch([item])
        o = course.net(x["b"], keep_tasks=True)
        on = x["b"]["valid"]
        whole = numbers(course.laws(o, x, on))
    course.forget("choice")
    if steps is None:
        session, steps = Online(course, item), []
        for _ in range(int(on.sum())):
            r = session.tell()
            steps.append((numbers(r["laws"]), session.state))
    got, states = zip(*steps)
    out = {}
    for k, v in whole.items():
        mine = torch.cat([g[k] for g in got])
        out[k] = float(((mine - v).abs() / v.abs().clamp_min(1.0 if k.endswith("_s") else 1e-3)).max())
    for k in ("fast", "slow", "level", "gamma"):
        mine, theirs = torch.cat([s[k] for s in states], 1).double(), o["state"][k].double()
        out["state_" + k] = float((mine - theirs).abs().max() / theirs.abs().max().clamp_min(1e-6))
    return out


def latency(course, items, warm=WARM, asked=ASKED):
    """Seconds of one packet with its forecast, batch size one: median and 95th percentile after the warm-up. `read` prepares the packet and, for
    adaptive encoders, runs their trained blocks; `think` is the model. Adaptive encoders keep captures they have seen, as a session does."""
    rows, left, course_memo = [], warm + asked, {}
    while left > 0:
        for k, item in enumerate(items):
            if k not in course_memo:
                course_memo[k] = [first(course, item, n + 1) for n in range(len(item.stream["time"]))]
            session = Online(course, item)
            for _ in range(min(left, len(item.stream["time"]))):
                session.tell(course_memo[k])
                rows.append(session.seconds)
                left -= 1
            if left <= 0:
                break
    rows = rows[warm:]
    out = {k: {q: float(np.quantile([r[k] for r in rows], p)) for q, p in (("p50_s", 0.5), ("p95_s", 0.95))} for k in ("read", "think")}
    return dict(out, packets=len(rows), warm=warm, device=device.name(), threads=torch.get_num_threads(), carried=session.carried_bytes())


def encoder_seconds(course, repeat=30):
    """Seconds of the frozen blocks for one recording, one photo and one sentence, from raw data. Only where raw data and weights are."""
    from v3.encoders.releases import ids

    store, out = course.prefix, {}
    if store is None:
        from v3.encoders.releases import Store
        store = Store()
    for kind, name in (("force", "force-clean"), ("image", "image-clean"), ("text", "text")):
        times = []
        for i in ids(kind)[: repeat + 5]:
            begun = time.perf_counter()
            list(getattr(store, f"compute_{kind}")(name, [i]))
            sync()
            times.append(time.perf_counter() - begun)
        out[kind] = dict(p50_s=float(np.quantile(times[5:], 0.5)), p95_s=float(np.quantile(times[5:], 0.95)))
    return out


def panel(course):
    """Weights that are trained, by part, active low-rank updates included and frozen backbones apart."""
    net, trained, frozen = course.net, {}, 0
    loose = {n for n, _ in net.named_parameters() if ".tails." in n and not (".a." in n or ".b." in n) and course.how.encoder != "E2"}
    for n, p in net.named_parameters():
        if n in loose or course.fixed(n):
            frozen += p.numel()
        else:
            part = n.split(".")[0]
            trained[part] = trained.get(part, 0) + p.numel()
    minutes = {k: round(r["seconds"] / 60, 2) for k, r in course.report.items() if isinstance(r, dict) and "seconds" in r}
    updates = {k: r["updates"] for k, r in course.report.items() if isinstance(r, dict) and "updates" in r}
    return dict(trained=trained, total=sum(trained.values()), frozen=frozen, minutes=minutes, updates=updates)


def finished(one, root=None):
    """(course, tools it is judged on) of a finished run; its networks have to be in the results folder."""
    from v3.training import arms, keys, tasks
    from v3.training.course import Course

    root = tasks.home() if root is None else root
    out = tasks.folder(one, root)
    done = json.loads((out / "done.json").read_text(encoding="utf8"))
    settings, how, options = arms.configure(one["arm"])
    role, monitor, tools = tasks.material(one["fold"], one["role"], one["rotations"], one["seed"], json.dumps(options, sort_keys=True))
    epochs = tasks.medians(one, root) if one["role"] == "refit" else None
    course = Course(role, monitor, settings, how, one["seed"], epochs, lambda *_: None, keys.Disk(root / "stages"), places=done["places"])
    if course.keys != done["keys"]:
        raise ValueError(f"{out}: the finished run has other stages than this code would give it")
    gone = [k for k, name in course.keys.items() if not course.disk.has(name)]
    if gone:
        raise FileNotFoundError(f"{out}: the networks of {gone} are not in this folder")
    return course.run(), tools, out


def main():
    from v3.training import keys, tasks

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("arms", nargs="+")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--role", default="inner0")
    p.add_argument("--rotations", type=int, default=4, choices=(4, 9))
    p.add_argument("--device", choices=("cpu", "cuda"))
    a = p.parse_args()
    device.use(a.device)
    for arm in a.arms:
        course, tools, out = finished(tasks.run_of(arm, a.seed, a.fold, a.role, a.rotations))
        items = [course.item(u) for u in tools]
        got = dict(code=keys.code(), device=device.name(), panel=panel(course), differences={u: replayed(course, i) for u, i in zip(tools, items)})
        if device.kind() == "cuda":
            torch.cuda.reset_peak_memory_stats()
        got["latency"] = latency(course, items)
        got["peak_mb"] = torch.cuda.max_memory_allocated() / 2**20 if device.kind() == "cuda" else None
        got["encoders"] = encoder_seconds(course) if device.kind() == "cpu" else None
        side = out / f"deployment-{device.tag().replace('/', '-')}.tmp"
        side.write_text(json.dumps(got, indent=1, default=float), encoding="utf8")
        os.replace(side, side.with_suffix(".json"))
        print(arm, json.dumps(dict(latency=got["latency"], worst=max(max(d.values()) for d in got["differences"].values())), default=float))


if __name__ == "__main__":
    main()
