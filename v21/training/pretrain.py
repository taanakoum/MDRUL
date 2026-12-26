"""Stages P1 to P3 on the undamaged recordings of the fit tools (handbook 5, 10.3).

An epoch visits every pass once as an anchor: a tool with P passes gives up to eight widely spaced anchors in each of
ceil(P/8) updates and an empty row in the others. The report's projection stays frozen: its only independent partner here
would be the network's own inputs, and agreement between two wordings alone can be had by saying nothing (V21-D11)."""
import copy
import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from objectives.temporal import Teacher
from training import probes
from v21.models.factors import FORCE_SLOT
from v21.objectives import pretrain as loss
from v21.objectives.supervised import factors
from v21.training import loop

CEILING = dict(P1=50, P2=40, P3=30)
ANCHORS = 8
TEXT = ("adapters.proj.text", "adapters.refine.text", "adapters.slot")


@dataclass(frozen=True)
class Plan:
    """stages: which run. positives: "gaps" (three median gaps, label-free), "life" (0.05 of the median life), "same" or
    "wear". labelled: measured wear may shape P2 (cross-tool pairs, wear changes, wear-aware classifier)."""
    stages: tuple = ("P1", "P2", "P3")
    positives: str = "gaps"
    labelled: bool = True
    contrast: bool = True     # False: no contrastive term at all (R2)
    cross: bool = True        # pairs between tools of similar measured wear
    intervals: bool = True    # wear changes at one location (R7 puts same-pass positives in their place)
    adversary: float = 0.05
    covariance: bool = True   # separation penalties, also in P4 (R6)
    adjusted: bool = True     # P3 predicts what the clock does not explain (R8)


class Passes:
    """One row per pass of each tool, padded over tools: the force recording, both photos' features, the report, measured wear."""

    def __init__(self, role, tools):
        self.tools, rows = tuple(tools), []
        for u in self.tools:
            i = role.item(u, whole=True)
            s, b = i.stream, {}
            ends = np.flatnonzero(s["query"])
            photo_at = {int(s["operation"][j]): j for j in np.flatnonzero(s["fresh"][:, 1])}
            f_on, t_on = s["fresh"][ends, 0], s["fresh"][ends, 2]
            photo = np.array([photo_at.get(int(s["operation"][j]), -1) for j in ends])
            mild, words = role.source.mild(u), role.source.other_words(u)
            take = lambda key, shape, where, on: torch.from_numpy(np.stack([s[key][j] if o else np.zeros(shape, np.float32) for j, o in zip(where, on)])).float()  # noqa: E731,B023
            b["force_x"], b["force_mask"], b["axes"] = take("force_x", (3, 4, 256), ends, f_on), torch.from_numpy(s["force_mask"][ends]), torch.from_numpy(s["axes"][ends])
            b["physical"], b["reference"] = torch.from_numpy(s["physical"][ends]), torch.from_numpy(s["reference"][ends])
            b["image_x"], b["image_mask"] = take("image_x", (9, 384), photo, photo >= 0), torch.from_numpy(np.where(photo[:, None] >= 0, s["image_mask"][photo], False))
            name = [s["events"][j].removesuffix("/delayed") if j >= 0 else None for j in photo]
            b["mild"] = torch.from_numpy(np.stack([np.stack(mild[n]) if n in mild else np.zeros((4, 9, 384), np.float32) for n in name])).float()
            b["mild_on"] = torch.tensor([n in mild for n in name])
            b["slots"], b["slot_mask"] = take("slots", (4, 1024), ends, t_on), torch.from_numpy(s["slot_mask"][ends])
            other = [words.get(s["events"][j].removesuffix("/delayed")) for j in ends]
            b["words"] = torch.from_numpy(np.stack([o[0] if o else np.zeros((4, 1024), np.float32) for o in other])).float()
            b["words_mask"] = torch.from_numpy(np.stack([o[1] if o else np.zeros(4, bool) for o in other])) & b["slot_mask"]
            b["fresh"] = torch.from_numpy(np.stack((f_on, photo >= 0, t_on), 1))
            b["time"] = torch.from_numpy(s["time"][ends])
            b["gap"] = torch.from_numpy(np.diff(s["time"][ends], prepend=0.0))
            b["block"] = torch.from_numpy(s["block"][ends])
            b["regime"] = torch.from_numpy(s["regime"][ends])
            # wear readings of every pass that has one, also after the endpoint; NaN for tools whose labels the role may not see
            seen = role.wear(u) if role.labels is not None and u in role.labels.tails else {}
            b["wear"] = torch.tensor([seen.get(s["events"][j].split("/")[0], math.nan) for j in ends], dtype=torch.float64)
            rows.append(b)
        n = self.n = max(len(b["time"]) for b in rows)
        self.data = {}
        for k in rows[0]:
            fill = math.nan if k in ("wear", "physical", "regime") else 0
            out = torch.full((len(rows), n, *rows[0][k].shape[1:]), fill, dtype=rows[0][k].dtype)
            for u, b in enumerate(rows):
                out[u, : len(b[k])] = b[k]
            self.data[k] = out
        self.data["valid"] = torch.arange(n)[None] < torch.tensor([len(b["time"]) for b in rows])[:, None]
        self.count = [len(b["time"]) for b in rows]
        # the previous pass on the same block, and the change of measured wear since then
        block, self.previous = self.data["block"], torch.full((len(rows), n), -1)
        for u, c in enumerate(self.count):
            last = {}
            for j in range(c):
                k = int(block[u, j])
                self.previous[u, j] = last.get(k, -1) if k else -1
                last[k] = j

    def at(self, index):
        """Rows index [U, n] (-1: empty) as a padded batch."""
        u = torch.arange(len(index))[:, None]
        out = {k: v[u, index.clamp_min(0)] for k, v in self.data.items()}
        out["valid"] = out["valid"] & (index >= 0)
        out["fresh"] = out["fresh"] & out["valid"][..., None]
        out["mild_on"] = out["mild_on"] & out["valid"]
        return out

    def everything(self):
        return torch.arange(self.n)[None].expand(len(self.tools), -1).where(self.data["valid"], -1)


def spaced(count, rng):
    """One tool's epoch: [updates, 8] pass positions, -1 for none. Each update holds one pass from every run of
    `updates` neighbours, so its anchors lie far apart; together the updates visit each pass once."""
    k = math.ceil(count / ANCHORS)
    out = np.full((k, ANCHORS), -1)
    for j in range(ANCHORS):
        run = np.arange(j * k, min((j + 1) * k, count))
        out[rng.permutation(k)[: len(run)], j] = run
    return out


def epoch_plan(counts, seed, epoch):
    """[updates, U, 8]; tools with fewer updates sit out some, at random places."""
    rng = np.random.default_rng([seed, 31, epoch])
    each = [spaced(c, rng) for c in counts]
    k = max(len(e) for e in each)
    out = np.full((k, len(counts), ANCHORS), -1)
    for u, e in enumerate(each):
        out[np.sort(rng.permutation(k)[: len(e)]), u] = e
    return torch.from_numpy(out)


def encode(net, x, families=(0, 1, 2)):
    """Shared, private and context parts and pooled vectors [U, n, 3, d] of passes x. The report's 64-wide input is constant here."""
    shape = (*x["valid"].shape, 3)
    z = torch.zeros((*shape, 64))
    for m in families:
        on = x["fresh"][..., m]
        if not on.any():
            continue
        if m == 0:
            v = loss.force(net, {k: x[k][on] for k in ("force_x", "force_mask", "physical", "reference", "axes")})[2]
        elif m == 1:
            v = loss.photo(net, x["image_x"][on], x["image_mask"][on])
        else:
            v = net.words(x["slots"][on], x["slot_mask"][on])[2].detach()
        z = z.index_put((*on.nonzero(as_tuple=True), torch.tensor(m)), v)
    s, v, c = (torch.stack(p, 2) for p in zip(*(net.factors(m, z[:, :, m]) for m in range(3))))
    return dict(s=s, v=v, c=c, pooled=z)


def summary(e, x):
    """[U, n, 32] mean of the shared parts of force and photo that exist. The report is left out: it repeats measured sources."""
    on = x["fresh"][..., :2]
    return (e["s"][:, :, :2] * on[..., None]).sum(2) / on.sum(-1, keepdim=True).clamp_min(1), on.any(-1)


class Pretraining:
    def __init__(self, net, role, monitor, plan=Plan(), seed=0, epochs=None):
        """monitor: tools that choose the epoch (their wear labels never do). epochs: {stage: count} for a refit."""
        self.net, self.role, self.plan, self.seed, self.epochs = net, role, plan, seed, epochs
        self.fit, self.watch = Passes(role, role.fit), Passes(role, monitor) if monitor else None
        d = self.fit.data
        gaps = [float(g[v & (g > 0)].median()) for g, v in zip(d["gap"], d["valid"])]
        spans = [float(t[v].max()) for t, v in zip(d["time"], d["valid"])]
        self.width = dict(gaps=3 * float(np.median(gaps)), life=0.05 * float(np.median(role.lives)), same=1e-6, wear=10.0)[plan.positives]
        self.span, self.facts = float(np.median(spans)), {}
        self.wear_facts()
        self.reference = None     # what the adapters said after P1, for every pass of the fit tools
        self.after_first = None   # the adapters themselves at that moment

    def wear_facts(self):
        w = self.fit.data["wear"]
        known = w[w.isfinite()]
        d = (known[:, None] - known[None]).abs()
        self.wear_scale = float(d[d > 0].median())
        self.cuts = torch.quantile(known, torch.tensor([1 / 3, 2 / 3], dtype=torch.float64))
        self.hoods = torch.quantile(known, torch.linspace(0, 1, 9, dtype=torch.float64)[1:-1])
        rate = self.intervals(self.fit)[3]
        self.rate_scale = max(1e-3, 1.4826 * float((rate - rate.median()).abs().median())) if len(rate) else 1.0
        self.facts.update(wear_scale=self.wear_scale, rate_scale=self.rate_scale, width_s=self.width, span_s=self.span, intervals=len(rate))

    def intervals(self, table, keep=None):
        """(tool, first, last, rate) of same-block intervals with force, photo and wear at both ends; keep [U, P]: allowed ends."""
        d, p = table.data, table.previous
        u = torch.arange(len(p))[:, None]
        full = d["fresh"][..., 0] & d["fresh"][..., 1] & d["wear"].isfinite() & d["valid"]
        span = d["time"] - d["time"][u, p.clamp_min(0)]
        on = (p >= 0) & full & full[u, p.clamp_min(0)] & (span > 0)
        if keep is not None:
            on &= keep
        a, t = on.nonzero(as_tuple=True)
        j = p[a, t]
        return a, j, t, (d["wear"][a, t] - d["wear"][a, j]) / (span[a, t] / 100)

    # ---- losses ---------------------------------------------------------------------------------------------------
    def first(self, table, index, generator, words=False):
        """L_1 on anchors index [U, 8] with its parts. words: compare the two wordings after the shared map."""
        x, heads, net = table.at(index), self.decoders, self.net
        f = x["fresh"][..., 0]
        row = {k: x[k][f] for k in ("force_x", "force_mask", "physical", "reference", "axes")}
        back = lambda v: torch.zeros(f.shape, dtype=v.dtype).index_put(f.nonzero(as_tuple=True), v)  # noqa: E731
        out = dict.fromkeys(("token", "descriptor", "photo", "kind", "words", "token_blind", "descriptor_blind", "kind_blind"))
        if f.any():
            a, a_on, p, p_on, blind = loss.masked(net, heads, row, generator)
            k, k_on, k_blind = loss.kinds(net, heads, row, generator)
            for name, v, on in (("token", a, a_on), ("descriptor", p, p_on), ("kind", k, k_on), ("token_blind", blind[0], a_on),
                                ("descriptor_blind", blind[1], p_on), ("kind_blind", k_blind, k_on)):
                out[name] = loss.mean(back(v), back(on))
        m = x["mild_on"]
        out["photo"] = loss.relit(net, heads, x["mild"][m], x["image_mask"][m], generator)
        t = x["words_mask"][..., torch.arange(4) != FORCE_SLOT].any(-1) & x["fresh"][..., 2]
        if t.any():
            a, b = (net.words(x[k][t], x["words_mask"][t])[2].detach() for k in ("slots", "words"))
            if words:
                a, b = (net.factors.norm[2](net.factors.shared[2](z)) for z in (a, b))
            out["words"] = loss.mean(back_to(t, 1 - loss_cosine(a, b)), t)
        terms = [(out["token"], 1.0), (out["descriptor"], 0.5), (out["photo"], 1.0), (out["kind"], 0.25), (out["words"], 0.1)]
        used = [v * w for v, w in terms if v is not None]
        return (sum(used) if used else None), {k: None if v is None else float(v) for k, v in out.items()}

    def second(self, index, generator, share):
        """L_2; share: progress through the stage, for the ramp of the reversed gradient."""
        d, plan = self.fit.data, self.plan
        rows, extra = [index], {}
        if plan.labelled and plan.contrast:
            keep = torch.zeros(d["valid"].shape, dtype=torch.bool).scatter_reduce(1, index.clamp_min(0), index >= 0, "amax")
            extra["inc"] = self.intervals(self.fit, keep)
            extra["cross"] = self.neighbourhoods(generator)
            need = [(int(a), int(j)) for a, j in zip(extra["inc"][0], extra["inc"][1])] + list(zip(*(v.tolist() for v in extra["cross"])))
            more = [sorted({j for a, j in need if a == u} - set(index[u].tolist())) for u in range(len(index))]
            width = max(map(len, more))
            rows.append(torch.tensor([m + [-1] * (width - len(m)) for m in more], dtype=torch.long).reshape(len(index), width))
        rows = torch.cat(rows, 1)
        x = self.fit.at(rows)
        e = encode(self.net, x)
        place = torch.full(d["valid"].shape, -1)  # pass -> its column in this update
        a, c = (rows >= 0).nonzero(as_tuple=True)
        place[a, rows[a, c]] = c
        n, both = index.shape[1], x["fresh"][..., 0] & x["fresh"][..., 1]
        sf, si = e["s"][:, :, 0], e["s"][:, :, 1]
        position = x["wear"] if plan.positives == "wear" else x["time"]
        fine = both[:, :n] & position[:, :n].isfinite()
        out = dict(align=loss.aligned(sf[:, :n], si[:, :n], fine, position[:, :n], self.width) if plan.contrast else None, cross=None, change=None, who=None)
        if plan.contrast and not plan.intervals:
            out["change"] = loss.aligned(sf[:, :n], si[:, :n], fine, position[:, :n], 1e-6)
        if plan.labelled:
            u, p = extra.get("cross", ((), ()))
            if len(u) and plan.cross:
                at = place[u, p]
                out["cross"] = loss.crossed(sf[u, at], si[u, at], d["wear"][u, p], u, self.wear_scale)
            u, j, t, rate = extra.get("inc", ((), (), (), ()))
            if len(u) and plan.intervals:
                a, b = place[u, j], place[u, t]
                ends = torch.stack((u * self.fit.n + j, u * self.fit.n + t), 1)
                out["change"] = loss.increments(self.heads, (sf[u, a], si[u, a]), (sf[u, b], si[u, b]), (d["time"][u, t] - d["time"][u, j]) / 100, rate, ends, self.rate_scale)
            if plan.adversary > 0:
                on = x["fresh"][:, :n, :2] & x["wear"][:, :n, None].isfinite()
                unit = torch.arange(len(index))[:, None, None].expand(on.shape)[on]
                level = torch.bucketize(x["wear"][:, :n], self.cuts)[..., None].expand(on.shape)[on]
                known = torch.zeros((*on.shape[:2], 3), dtype=torch.bool)  # the release records no settings
                c = self.net.operating.measured(torch.zeros(known.shape), known)[:, :, None].expand(*on.shape, 16)[on]
                strength = plan.adversary * min(1.0, 2 * share)
                out["who"], used, right = loss.identity(self.heads, e["s"][:, :n, :2][on], c, level, unit, strength)
        with torch.no_grad():
            frozen = torch.stack([self.reference[u, rows[u].clamp_min(0)] for u in range(len(rows))])
        kept, parts = factors(e, x, self.net, frozen, torch.ones(len(rows)), torch.arange(len(rows)), plan.covariance)
        first, record = self.first(self.fit, index, generator, words=True)
        terms = [(out["align"], 1.0), (out["cross"], 0.25), (out["change"], 0.25), (first, 0.2), (kept, 0.2), (out["who"], 1.0)]
        used = [v * w for v, w in terms if v is not None]
        record.update({k: None if v is None else float(v) for k, v in {**out, **{f"fact_{k}": v for k, v in parts.items()}}.items()})
        record["intervals"] = len(extra["inc"][0]) if "inc" in extra else 0
        return (sum(used) if used else None), record

    def neighbourhoods(self, generator):
        """(tool, pass): one pass per eighth of the fit wear readings and tool, among those with force, photo and wear."""
        d = self.fit.data
        on = d["fresh"][..., 0] & d["fresh"][..., 1] & d["wear"].isfinite() & d["valid"]
        u, p = on.nonzero(as_tuple=True)
        order = torch.randperm(len(u), generator=generator)
        u, p = u[order], p[order]
        key = u * 8 + torch.bucketize(d["wear"][u, p], self.hoods)
        first = [int((key == k).nonzero()[0, 0]) for k in key.unique()]
        return u[first], p[first]

    def third(self, table, clock, index, record=True):
        """L_3 with the predictor reading each tool's whole earlier history; index [U, 8] anchors, or None for all."""
        x = table.at(table.everything())
        e = encode(self.net, x, (0, 1))
        s, on = summary(e, x)
        with torch.no_grad():
            t = summary(encode(self.teacher.module, x, (0, 1)), x)[0]
        keep = on if index is None else torch.zeros_like(on).scatter_reduce(1, index.clamp_min(0), index >= 0, "amax") & on
        got = loss.future(self.predictor(s), t, clock(x["time"], x["gap"]), on, keep)
        order = loss.ordered(self.predictor.order(s)[..., 0], x["time"], keep, 0.1 * self.span)
        align = None if not self.plan.contrast else loss.aligned(e["s"][:, :, 0], e["s"][:, :, 1], keep & x["fresh"][..., 0] & x["fresh"][..., 1], x["time"], self.width if self.plan.positives != "wear" else 3 * self.span / table.n)
        floor = loss.spread_floor(s, keep)
        terms = [(None if got is None else got[0], 1.0), (order, 0.1), (align, 0.2), (floor, 0.1)]
        used = [v * w for v, w in terms if v is not None]
        rows = dict(future=got[0], still=got[1], clock=got[2], order=order, align=align, floor=floor) if got is not None else {}
        return (sum(used) if used else None), {k: None if v is None else float(v) for k, v in rows.items()}

    # ---- stages ---------------------------------------------------------------------------------------------------
    def names(self, *starts):
        return [n for n, _ in self.net.named_parameters() if n.startswith(starts) and not n.startswith(TEXT)]

    def run(self, log=print):
        report = {"facts": self.facts, "before": self.probe()}
        with torch.random.fork_rng(devices=[]):
            for stage in ("P1", "P2", "P3"):
                if stage == "P2":  # after P1, whether or not P1 and P2 run
                    self.after_first = copy.deepcopy(self.net.adapters.state_dict())
                if stage not in self.plan.stages:
                    continue
                torch.manual_seed(1000 + 10 * self.seed + int(stage[1]))
                report[stage] = getattr(self, stage)(log)
                report[stage]["probe"] = self.probe()
        return report

    def stage(self, name, allowed, extra, step, monitor, log, after=None):
        plans = {}

        def go(update, planned):
            k = max(math.ceil(c / ANCHORS) for c in self.fit.count)
            epoch, i = divmod(update, k)
            if epoch not in plans:
                plans.clear()
                plans[epoch] = epoch_plan(self.fit.count, self.seed, epoch)
            rng = torch.Generator().manual_seed(int(np.random.default_rng([self.seed, 32, int(name[1]), update]).integers(2**31)))
            return step(plans[epoch][i], rng, update / max(1, planned))
        per = max(math.ceil(c / ANCHORS) for c in self.fit.count)
        return loop.run(name, self.net, allowed, go, per, CEILING[name], monitor if self.watch and self.epochs is None else None,
                        epochs=None if self.epochs is None else self.epochs[name], extra=extra, after=after, log=log)

    def P1(self, log):
        self.decoders = loss.Decoders()
        allowed = dict.fromkeys(self.names("adapters.", "factors.shared.0", "factors.norm.0"), 3e-4)

        def monitor():
            total, record = zip(*(self.first(self.watch, self.watch.everything(), torch.Generator().manual_seed(k)) for k in range(4)))
            return float(sum(total) / 4), loop.average(record)
        out = self.stage("P1", allowed, [("decoders", self.decoders)], lambda i, g, _: self.first(self.fit, i, g), monitor, log)
        return out

    def snapshot(self):
        """What the adapters say after P1, for every pass of the fit tools: the fixed target of L_recon."""
        with torch.no_grad():
            self.reference = encode(self.net, self.fit.at(self.fit.everything()))["pooled"]

    def P2(self, log):
        if not hasattr(self, "decoders"):  # an arm without P1 still needs its heads
            self.decoders = loss.Decoders()
        self.snapshot()
        self.heads = loss.Heads(len(self.role.fit))
        self.decoders.rate = 3e-4
        allowed = {**dict.fromkeys(self.names("adapters."), 1e-4), **dict.fromkeys(self.names("factors."), 3e-4)}

        def monitor():
            x = self.watch.at(self.watch.everything())
            e = encode(self.net, x, (0, 1))
            both = x["fresh"][..., 0] & x["fresh"][..., 1]
            position = x["time"]  # the monitor tool's wear never chooses
            width = self.width if self.plan.positives in ("gaps", "life", "same") else 3 * self.span / self.watch.n
            return float(loss.aligned(e["s"][:, :, 0], e["s"][:, :, 1], both, position, width))
        return self.stage("P2", allowed, [("heads", self.heads), ("decoders", self.decoders)], self.second, monitor, log)

    def P3(self, log):
        self.predictor = loss.Future()
        self.teacher = Teacher(Student(self.net))
        x = self.fit.at(self.fit.everything())
        with torch.no_grad():
            s, on = summary(encode(self.net, x, (0, 1)), x)
        clock = loss.Clock(s, x["time"], x["gap"], on, self.plan.adjusted)
        allowed = dict.fromkeys(self.names("adapters.", "factors.shared.0", "factors.shared.1", "factors.norm.0", "factors.norm.1"), 1e-4)

        def monitor():
            row = self.third(self.watch, clock, None)[1]
            return (row["future"] + 1e-6) / (row["still"] + 1e-6), row
        return self.stage("P3", allowed, [("future", self.predictor)], lambda i, g, _: self.third(self.fit, clock, i), monitor, log,
                          after=lambda: self.teacher.update(Student(self.net)))

    # ---- what the features hold -------------------------------------------------------------------------------------
    def probe(self):
        """Small frozen-feature checks after each stage. They are recorded, never used to choose anything."""
        with torch.no_grad():
            out, held = {}, []
            for table in (self.fit, self.watch) if self.watch else (self.fit,):
                x = table.at(table.everything())
                e = encode(self.net, x)
                both = x["fresh"][..., 0] & x["fresh"][..., 1]
                for i, u in enumerate(table.tools):
                    keep = x["valid"][i]
                    out[u] = dict(s=torch.cat((e["s"][i, keep, 0], e["s"][i, keep, 1]), -1).numpy(), all=e["pooled"][i, keep, :2].flatten(1).numpy(),
                                  wear=x["wear"][i, keep].numpy(), force=x["fresh"][i, keep, 0].numpy(), photo=e["s"][i, keep & x["fresh"][i, :, 1], 1],
                                  pair=(e["s"][i, both[i], 0], e["s"][i, both[i], 1]))
                if table is self.watch:
                    held = list(table.tools)
        fit, row = list(self.fit.tools), {}
        for name in ("s", "all"):
            rows = {u: np.where(v["force"], v["wear"], np.nan) for u, v in out.items()}
            row[f"wear_{name}"] = probes.wear({u: v[name] for u, v in out.items()}, rows, fit, held) if held else None
        row["rank_photo"] = loss.effective_rank(torch.cat([out[u]["photo"] for u in fit]))
        row["rank_force"] = loss.effective_rank(torch.cat([out[u]["pair"][0] for u in fit]))
        row["tool"] = probes.identity({u: out[u]["s"][out[u]["force"]] for u in fit}) if hasattr(probes, "identity") else None
        for u in held:
            a, b = out[u]["pair"]
            row.setdefault("retrieval", {})[u] = (float((loss.similarity(a, b).argmax(-1) == torch.arange(len(a))).float().mean()), 1 / max(1, len(a)))
        return row


class Student(nn.Module):
    """The parts P3's slowly moving teacher copies."""

    def __init__(self, net):
        super().__init__()
        self.adapters, self.factors = net.adapters, net.factors


def back_to(on, value):
    return torch.zeros(on.shape, dtype=value.dtype).index_put(on.nonzero(as_tuple=True), value)


def loss_cosine(a, b):
    return nn.functional.cosine_similarity(a, b, dim=-1, eps=1e-6)
