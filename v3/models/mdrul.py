"""MDRUL V3: one streaming step around the audited V2.1 parts (V3 handbook, "Single streaming step").

`ref` is the V2.1 network: adapters, gates, four role queries, 83 -> 16 bottleneck, base rates, Gaussian emission, wear memory and
readouts keep their audited code. New parts come before, between and after them. Order inside `step`:

  1 clock      from the last news on, phases move with rates that read the memory left by it; memories fade; expected wear advances
  2 value      usefulness of every source from the state before the packet is used
  3 read       integrity, freshness, value -> attention over delivered captures, plus the task pass of the graph -> r, c
  4 observe    new force and photos only, plus the fresh pass of the graph -> 83 -> 16 numbers z
  5 state      one likelihood of z, one posterior over (speed, phase)
  6 surprise   z against what the slow memory expected -> fast memory -> learned gain -> slow memory
  7 wear       level, rate and memory of every speed

`forward` runs it over a whole stream, `branch` replays the events since the previous forecast with sources withheld, from the
stored state. Laws are made from the collected rows by `neural`, `physical`, `combine`. No label enters anywhere.

A state keeps two sets of numbers: how things stand at the event, and how they stood at the last event that brought news (`a_...`).
Every event starts from the second set, so a request for a forecast, or a hundred of them, changes no later digit. Arms that refuse
evidence do so in `v3.models.selection`, before this file sees the stream: what was refused is not in it."""
import math
import zlib
from dataclasses import asdict, dataclass, fields

import numpy as np
import torch
from torch import nn

from v21.data.streams import VERSIONS, take
from v21.models.factors import FORCE_SLOT
from v21.models.network import ALL, CUT, Design, pick, put
from v3.adapters.stochastic import StochasticFactors
from v3.distributions.law import Lognormal, Mixture
from v3.dynamics import filtering
from v3.dynamics.emissions import Emission
from v3.dynamics.neural_generator import RateAdjustment, build, kernel, mlp, rates
from v3.dynamics.susceptibility import Susceptibility
from v3.fusion.graph import ConceptGraph
from v3.fusion.utility import Usefulness
from v3.models import linear, routing
from v3.models.experts import BLOCKS, STATELESS, DirectExperts, FreeMixture, HazardExpert, LognormalExperts, Trunk, plain_trunk
from v3.models.innovation import Innovation, quality_channels
from v3.models.reference import Reference


@dataclass(frozen=True)
class Settings:
    """Every switch of the integrated model; the defaults are `v3.full`. Encoder and training choices live beside it."""
    adapter: str = "stochastic"        # linear (V2.1), deterministic, private, stochastic
    dropped: str = ""                  # one of the four attention queries that never answers (names in root_attention.ROLES)
    graph: str = "dynamic"             # none, static, dynamic, full, random
    graph_layers: int = 2
    graph_fresh: bool = True           # the graph also reaches the observation that updates the state
    utility: str = "student"           # none, point, student, sign, quantile
    interactions: bool = True
    opportunities: int = 3             # 1 or 3 scheduled forecasts judge a source
    judged_by: str = "next"            # which judgement enters the gates: that of the next forecast, or "three" (needs opportunities=3)
    rejection: str = "soft"            # soft gates, hard selection, blind selection that never sees the candidate
    gain: str = "vector"               # unit, scalar, vector, linear
    generator: str = "state"           # fixed, tied, state, skip, linear
    emission: str = "coupled"          # gaussian, full, coupled, linear
    susceptibility: str = "nodes"      # fixed, nodes, gaussian, flow
    latent: int = 1                    # width of a sampled susceptibility: 1, 2, 4, 8
    proposal: str = "learned"          # learned, prior
    draws: int = 32                    # draws of a sampled susceptibility while learning
    shown: int = 256                   # and while forecasting
    decoder: str = "spline"            # spline, lognormal, mdn, single, hazard
    bins: int = 16
    layers: int = 2
    base: str = "normal"               # normal, t5
    sharing: str = "four"              # four, shared_state, shared, features
    state_routing: str = "corrected"   # posterior, corrected, free, direct, linear
    branch_routing: str = "gate"       # gate, constant, equal, latent
    branches: str = "PNS"
    trunk: str = "residual"            # residual; linear and mlp with as many weights
    trunk_width: int = 128
    trunk_depth: int = 2
    endpoint: str = "prospective"      # prospective: the endpoint may lie behind; verified: known survival up to now
    anchored: bool = True              # False: strict neural only, no physical forecast anywhere
    memory: str = "own"                # own; shuffled: the memories of other forecasts, a control for what memory adds
    without: str = ""                  # blocks of the direct input held at zero, joined by "+" (names in experts.BLOCKS)
    reference: tuple = ()              # further switches of the V2.1 design, as (name, value) pairs

    def design(self):
        more = dict(self.reference)
        more.setdefault("anchor", "ridge" if self.anchored else "none")
        return Design(nodes=1 if self.susceptibility == "fixed" else 9, **more)


def settings(**given):
    unknown = set(given) - {f.name for f in fields(Settings)}
    if unknown:
        raise ValueError(f"unknown settings {sorted(unknown)}")
    s = Settings(**given)
    if s.judged_by not in ("next", "three") or s.judged_by == "three" and (s.opportunities < 2 or s.utility == "none"):
        raise ValueError("only a usefulness network trained on three forecasts can judge by them")
    if s.rejection != "soft" and (s.utility == "none" or s.susceptibility in ("gaussian", "flow")):
        raise ValueError("refusing evidence needs a usefulness network and fixed speeds")
    return s


ANCHOR = ("fast", "slow", "log_w", "level", "common", "gamma")   # what time changes between two pieces of news
STATE = (*ANCHOR, "hidden", "rate", "context", "time", "hours", "told", *("a_" + k for k in ANCHOR), "a_time")
STRETCH = 2                                                      # a sampled susceptibility is guessed anew when the prefix has doubled


class MDRUL(nn.Module):
    def __init__(self, s, facts):
        """facts: numbers fitted on the fit tools, as for the V2.1 network. Each part draws its start from the seed and its name,
        so two arms start alike in all parts they share."""
        super().__init__()
        self.settings, self.facts, base = s, dict(facts), int(torch.randint(2**31, (1,)))
        sampled = s.susceptibility in ("gaussian", "flow")

        def made(given, full, make):
            """A part whose setting may be "linear": the full part with nothing inside that bends."""
            kind, finish = linear.kind(given, full)
            return lambda: finish(make(kind))
        parts = dict(
            ref=lambda: Reference(s.design(), facts, s.dropped),
            factors=None if s.adapter == "linear" else lambda: StochasticFactors(s.adapter),
            graph=None if s.graph == "none" else made(s.graph, "dynamic", lambda k: ConceptGraph(k, s.graph_layers)),
            utility=None if s.utility == "none" else made(s.utility, "student", lambda k: Usefulness(k, opportunities=s.opportunities)),
            memory=made(s.gain, "vector", Innovation), adjust=made(s.generator, "state", RateAdjustment),
            emission=made(s.emission, "coupled", lambda k: Emission(coupled=k == "coupled", full=k == "full")),
            latent=(lambda: Susceptibility(s.latent, s.susceptibility, s.proposal)) if sampled else None,
            trunk=lambda: Trunk(s.trunk_width, s.trunk_depth) if s.trunk == "residual" else plain_trunk(s.trunk),
            experts={"spline": lambda: DirectExperts(s.sharing, s.bins, s.layers, s.base), "lognormal": LognormalExperts, "mdn": FreeMixture,
                     "single": lambda: FreeMixture(1), "hazard": HazardExpert}[s.decoder],
            routing=made(s.state_routing, "corrected", routing.StateRouting), router=lambda: routing.BranchRouter(s.branch_routing),
            endpoint=(lambda: routing.Endpoint()) if s.endpoint == "prospective" else None,
            early=lambda: mlp(160, 64, 2, zero=True))   # one provisional law without any physical forecast, for P4 to P6
        for name, make in parts.items():
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(base + zlib.crc32(name.encode()))
                setattr(self, name, None if make is None else make())
        if self.factors is not None:
            self.ref.factors = self.factors  # the V2.1 code reads the parts through the same interface
            self.factors = None
        self.encoders = None  # an AdaptiveEncoders, set by the course where the arm trains encoders
        self.register_buffer("filtering", torch.tensor(False))   # after P5a: the state model answers
        self.register_buffer("personal", torch.tensor(False))    # after P5b.0: learned generator and emission are in use
        self.register_buffer("valuing", torch.tensor(False))     # after P8a: predicted usefulness enters the gates
        self.register_buffer("early_scale", torch.tensor([math.log(facts["life_s"] / 200), 1.0], dtype=torch.float64))  # centre and spread of log(life / 100 s)
        self.register_buffer("particles", torch.tensor(s.shown))  # draws while forecasting; 512 where P5c finds too few effective ones
        self.off = [BLOCKS[k] for k in s.without.split("+") if k]

    # ---- before the loop ---------------------------------------------------------------------------------------------
    def noise(self, shape, seed):
        """Numbers of the stochastic adapter for a batch [B, L], fixed per release; None goes back to the means."""
        if isinstance(self.ref.factors, StochasticFactors):
            self.ref.factors.still() if seed is None else self.ref.factors.draw(shape, seed)

    def encode(self, b, hide=None):
        e = self.ref.encode(b, hide)
        return dict(e, family=self.family(e))

    def family(self, e):
        """Masked mean of every family's 64-wide tokens [B, L, 3, 64]: shared, private, and the context part of its summary."""
        if self.graph is None and self.utility is None:
            return None
        rows = []
        for m in range(3):
            on = e["token_mask"][:, :, CUT[m]: CUT[m + 1], None].float()
            mean = lambda x: (x[:, :, CUT[m]: CUT[m + 1]] * on).sum(2) / on.sum(2).clamp_min(1)  # noqa: B023,E731
            rows.append(torch.cat((mean(e["shared_tokens"]), mean(e["private_tokens"]), e["c"][:, :, m]), -1))
        x = torch.stack(rows, 2)
        return x if self.graph is None else self.graph.summaries(x, torch.stack([e["token_mask"][:, :, CUT[m]: CUT[m + 1]].any(-1) for m in range(3)], -1))

    def alternatives(self, b, e):
        """`Network.without` with summaries: the captures, then every version in which a report could have been written."""
        bank = self.ref.without(b, {k: v for k, v in e.items() if k != "family"})
        return dict(bank, family=self.family(bank))

    # ---- speeds ------------------------------------------------------------------------------------------------------
    @property
    def sampling(self):
        """Does a sampled susceptibility answer? Before P5b.1 has trained it the fixed nodes do."""
        return self.latent is not None and bool(self.personal) and bool(self.filtering)

    def people(self, n_batch, draws=None):
        """Speed of every node [B, 1, D], its starting log weight, and the shift of the four rates it causes [B, 1, D, 4]; the second axis
        is one per row where rows differ. `draws`: (values [B, N, p], log prior minus log proposal [B, N]) of a sampled susceptibility."""
        if draws is None and self.sampling:
            raise ValueError("a sampled susceptibility has no fixed nodes")
        if not bool(self.filtering):  # one node without a speed, as in V2.1 before P5
            zero = torch.zeros(n_batch, 1, 1, dtype=torch.float64)
            return dict(speed=zero, log_weight=zero, shift=torch.zeros(n_batch, 1, 1, 4, dtype=torch.float64))
        if draws is None:
            g = self.ref.grid
            return dict(speed=g.speeds().expand(n_batch, 1, -1), log_weight=g.log_weight.expand(n_batch, 1, -1),
                        shift=torch.zeros(n_batch, 1, len(g), 4, dtype=torch.float64))
        u, ratio = draws
        speed, shift = self.latent.effect(u)
        return dict(speed=speed[:, None], log_weight=(ratio - math.log(u.shape[-2]))[:, None], shift=shift[:, None])

    def beginning(self, b):
        """[B, 16] context of a tool from the settings recorded at its start alone."""
        told, known = self.ref.governed(b["regime"][:, 0])
        return self.ref.operating(self.ref.operating.measured(told.float(), known), torch.zeros(len(told), 16))

    def prefixes(self, b, z, on):
        """[B, L, 96] code of what had been observed after every event. It reads the observations and the recorded settings only, never
        anything that a draw has shaped."""
        told, known = self.ref.governed(b["regime"])
        context = self.ref.operating(self.ref.operating.measured(told.float(), known), torch.zeros(*told.shape[:2], 16))
        return self.latent.encode(z, context, on)

    def stretches(self, b, z, on):
        """Yields (first event, end, draws): the events whose forecasts use this set of draws. Each set comes from a guess that has read the
        events before its stretch and is weighted by everything since the tool's first event, so all of them are exact importance samples;
        a new guess when the prefix has doubled keeps enough effective draws. A prior needs no second set."""
        n, length = b["valid"].shape
        count, c0 = self.settings.draws if self.training else int(self.particles), self.beginning(b)
        code = self.prefixes(b, z, on) if self.latent.learned else None
        seed = int(torch.randint(2**31, (1,))) if self.training else 0
        lo, k = 0, 0
        while lo < length:
            hi = length if code is None else min(length, max(1, STRETCH * lo))
            noise = torch.randn(1, count, self.latent.width, dtype=torch.float64, generator=torch.Generator().manual_seed(seed + k)).expand(n, -1, -1)
            yield lo, hi, self.latent.draw(noise, z.new_zeros(n, 96) if lo == 0 or code is None else code[:, lo - 1], c0)
            lo, k = hi, k + 1

    def initial(self, b, who, rows):
        """State of a new tool, repeated for `rows` rows."""
        n, own, d = who["speed"].shape
        wide = lambda x: x[:, None].expand(n, rows, *x.shape[1:])  # noqa: E731
        p, (told, known) = self.ref.progression, self.ref.governed(b["regime"][:, 0])
        hidden, level = p.initial(n, d)
        measured, hidden, level = wide(self.ref.operating.measured(told.float(), known)), wide(hidden), wide(level)
        gamma = torch.zeros(n, rows, 4, dtype=torch.float64)
        if bool(self.filtering):
            gamma[..., 0] = 1.0
        nothing = torch.zeros(n, rows, dtype=torch.float64)
        first = dict(fast=hidden.new_zeros(n, rows, 32), slow=hidden.new_zeros(n, rows, 96), log_w=filtering.start(who["log_weight"]).expand(n, rows, d, 8),
                     level=level, common=(who["log_weight"].softmax(-1).to(level.dtype) * level).sum(-1), gamma=gamma)
        return dict(first, **{"a_" + k: v for k, v in first.items()}, hidden=hidden, rate=self.wear_rate(hidden, measured, who["speed"]), time=nothing, a_time=nothing,
                    hours=nothing, context=self.ref.operating(measured, torch.zeros(n, rows, 16)), told=wide(torch.cat((told, known.double()), -1)))

    # The wear memory of V2.1 with speeds that may differ from tool to tool.
    def wear_rate(self, hidden, context, speed):
        lead = hidden.shape[:-1]
        x = torch.cat((hidden, context[..., None, :].expand(*lead, 16), speed.to(hidden.dtype).expand(lead)[..., None]), -1)
        return nn.functional.softplus(self.ref.progression.rate_net(x))[..., 0]

    def wear_update(self, hidden, level, h_read, v, context, speed, gap_s, on):
        p, lead = self.ref.progression, hidden.shape[:-1]
        x = torch.cat((h_read, v, context), -1)[..., None, :].expand(*lead, 64)
        one = torch.ones((*lead, 1), dtype=hidden.dtype)
        x = torch.cat((x, (level / p.scale)[..., None], speed.to(hidden.dtype).expand(lead)[..., None], one,
                       torch.log1p(gap_s / 100).to(hidden.dtype)[..., None, None].expand(*lead, 1)), -1)
        new = p.cell(x.reshape(-1, 68), hidden.reshape(-1, 16)).view_as(hidden)
        moved = (level + p.step * torch.tanh(p.change(new))[..., 0]).clamp_min(0)
        return torch.where(on[..., None, None], new, hidden), torch.where(on[..., None], moved, level)

    # ---- one packet --------------------------------------------------------------------------------------------------
    def kernels(self, st, who, controls, gap, on, detach=False):
        """Transition of every speed over the time since the last news, from the values at its left end and the settings that governed it.
        detach: what the encoders shaped (memory, context, wear) enters as a number, for a likelihood that must not train them."""
        r, s, n = self.ref, self.settings, st["slow"].shape[1]
        speed, shift = who["speed"].expand(-1, n, -1), who["shift"]
        if bool(self.personal) and s.generator != "fixed":
            own = (lambda x: x.detach()) if detach else (lambda x: x)
            g = self.adjust(own(st["slow"]), own(st["context"]), own(st["common"]) / self.facts["wear_sd"], speed, st["gamma"])
        else:
            g = torch.zeros((*speed.shape, 4), dtype=torch.float64)
        lam = rates(r.generator.alpha, r.generator.beta, controls, speed, g + shift)
        q = build(lam, tuple(r.design.phases), self.adjust.skip if s.generator == "skip" and bool(self.personal) else None)
        out = torch.eye(q.shape[-1], dtype=torch.float64).expand(q.shape)
        if on.any():
            out = out.clone().index_put((on,), kernel(q[on], gap[on][:, None].expand(-1, q.shape[-3])))
        return out, g, q

    def value(self, e, time, st, slow, idx, new):
        """Raw output of the usefulness network for the latest capture of every source, from the state before it is used."""
        latest = idx["latest"]
        on = latest >= 0
        v = pick(e["family"], latest)
        q = pick(e["quality"].nan_to_num(nan=-1e9), latest)
        q, known = self.ref.gates.quality(q.masked_fill(~on[..., None] | (q < -1e8), torch.nan))
        age = torch.log1p(torch.where(on, time[..., None] - pick(e["capture"], latest), 0.0).clamp_min(0) / 100).float()
        quality = torch.cat((q, known.mean(-1, keepdim=True), new.float()[..., None], age[..., None]), -1)
        if self.settings.rejection == "blind":  # nothing of a candidate may be seen before it is refused
            v, quality = v * ~new[..., None], torch.cat((quality[..., :6] * ~new[..., None], quality[..., 6:]), -1)
        return self.utility(self.utility.inputs(st["context"], slow, v, on, quality), later=self.settings.judged_by == "three"), v, on, quality

    def observation(self, e, i, now, told=None):
        """[..., 16] from new force recordings and photos alone; the fresh pass of the graph adds to the first 32 of the 83. told: recorded
        settings of these events and which are known."""
        on = now["any"]
        here = dict(s=take(e["s"], i), v=take(e["v"], i))
        x = self.ref.measurement(here, now)[on]
        if self.graph is not None and self.settings.graph_fresh and len(x):
            add = self.graph(take(e["family"], i)[on][:, :2], now["on"][on], *self.conditions(told, on))["add"]
            x = torch.cat((x[:, :32] + add, x[:, 32:]), -1)
        return put((self.ref.design.observation,), on, self.ref.bottleneck(x))

    def conditions(self, told, on):
        """Node 1 of the graph for the chosen rows: recorded settings, and whether there are any."""
        if told is None:
            return None, None
        values, known = (x[on] for x in told)
        return self.ref.operating.measured(values.float(), known), known.any(-1)

    def read(self, e, time, idx, prior, value, trust, on, told):
        """The audited reader, plus the task pass of the graph over latest and earlier captures."""
        with self.ref.told(told[0].float(), told[1]):
            r = self.ref.read(e, time, idx, prior, value, trust_all=trust, on=on)
        if self.graph is None:
            return r, None
        many = torch.cat((idx["latest"][..., None], idx["memory"]), -1)  # [B, N, 3, 1 + K]
        v = pick(e["family"], many)[on].flatten(1, 2)
        g = self.graph(v, (many >= 0)[on].flatten(1, 2), *self.conditions(told, on))
        return dict(r, h=r["h"] + put((32,), on, g["add"]), concepts=put((8,), on, g["valid"])), g

    def clock(self, b, st, who, i, detach=False):
        """Part 1 of `step`: everything as time alone leaves it at event i, counted from the last news. Where the recorded settings changed
        since then, the time before the change stays as it was lived and counting starts at the event before."""
        there = (i >= 0) & take(b["valid"], i)
        controls, known = self.ref.governed(take(b["regime"], i))
        told = torch.where(there[..., None], torch.cat((controls, known.double()), -1), st["told"])
        changed = (told != st["told"]).any(-1)
        wide = lambda x: changed.view(*changed.shape, *[1] * (x.ndim - 2))  # noqa: E731
        left = {k: torch.where(wide(st[k]), st[k], st["a_" + k]) for k in ANCHOR}
        since = torch.where(changed, st["time"], st["a_time"])
        rate = st["rate"]
        if changed.any():
            rate = torch.where(changed[..., None], self.wear_rate(st["hidden"], self.ref.operating.measured(told[..., :3].float(), told[..., 3:] > 0), who["speed"]), rate)
        time = torch.where(there, take(b["time"], i), st["time"])
        gap = time - since
        hours = None
        if "wall_gap_h" in b:
            hours = torch.where(changed, 0.0, st["hours"]) + torch.where(there, take(b["wall_gap_h"], i), 0.0).nan_to_num(0.0)
        fast, slow = self.memory.decay(left["fast"].flatten(0, 1), left["slow"].flatten(0, 1), gap.flatten(), None if hours is None else hours.flatten())
        level = left["level"] + rate * (gap / 100).to(left["level"].dtype)[..., None]
        out = dict(there=there, left=left, since=since, time=time, gap=gap, hours=st["hours"] if hours is None else hours, told=told, controls=(told[..., :3], told[..., 3:] > 0),
                   rate=rate, fast=fast.view_as(st["fast"]), slow=slow.view_as(st["slow"]), level=level)
        if not bool(self.filtering):
            return dict(out, log_w=st["log_w"], adjust=None, generator=None, before=self.ref.blind(i.shape))
        k, g, q = self.kernels(dict(left, context=st["context"]), who, told[..., :3], gap, there & (gap > 0), detach)
        log_w, _ = filtering.predict(left["log_w"], k, survived=self.settings.endpoint == "verified")
        return dict(out, log_w=log_w, adjust=g, generator=q, before=filtering.read(log_w, self.ref.generator.group, who["speed"]))

    def step(self, b, e, st, who, i, idx, now, new_root, trust, detach=False):
        """One event for rows [B, N]; i [B, N] is its place in the stream, -1 leaves a row as it is.

        idx: captures it may read (as `Network.index`); now: direct measurements that count; new_root [B, N, 3]: share of roots
        that this delivery brings for the first time, zero for what is withheld; trust [B, L', 3]: integrity given so far."""
        r, blind = self.ref, not bool(self.filtering)
        # 1 clock
        c = self.clock(b, st, who, i, detach)
        there, time, before, fast, slow, prior_level, log_prior = (c[k] for k in ("there", "time", "before", "fast", "slow", "level", "log_w"))
        # 2 value
        fresh_family, raw, value = new_root > 0, None, None
        if self.utility is not None:
            raw, v, on, local = self.value(e, time, st, slow, idx, fresh_family)
            if bool(self.valuing):
                value = self.utility.location(raw).float() * r.gates.value_scale
        # 3 read
        task, graph = self.read(e, time, idx, before["gamma"], value, trust, there, c["controls"])
        # 4 observe
        now = {k_: x & there if x.dtype == torch.bool and x.ndim == 2 else x for k_, x in now.items()}
        z = self.observation(e, i, now, c["controls"])
        # 5 state
        log_like = evidence = None
        if blind:
            log_w, after = log_prior, before
        else:
            zz = z.detach() if detach else z
            if bool(self.personal):
                log_like = self.emission(r.emission, zz, now["pattern"], now["quality"], slow.detach() if detach else slow, st["context"].detach() if detach else st["context"])
            else:
                log_like = r.emission(zz, now["pattern"], now["quality"])
            log_like = torch.where(now["any"][..., None], log_like, 0.0)
            log_w, evidence = filtering.assimilate(log_prior, filtering.phases_of(log_like, r.generator.state))
            log_w = torch.where(now["any"][..., None, None], log_w, log_prior)  # no news keeps every digit
            evidence = torch.where(now["any"], evidence, 0.0)
            after = filtering.read(log_w, r.generator.group, who["speed"])
        # 6 surprise
        seen = now["any"].flatten()
        flat = lambda x: x.flatten(0, 1)  # noqa: E731
        err, score = self.memory.surprise(flat(z), flat(slow), flat(st["context"]), seen)
        any_new = fresh_family.any(-1) & there
        quality = quality_channels(flat(task["r"]), flat(new_root), err, flat(any_new))
        fast2, slow2, gain = self.memory.update(flat(fast), flat(slow), err, quality, flat(task["h"]), flat(task["context"]),
                                                flat(after["gamma"].float()), flat(any_new))
        # 7 wear
        node = after["node"]
        bridge = r.bridge(z)
        hidden, level = self.wear_update(st["hidden"], prior_level, task["h"], bridge, task["measured"], who["speed"], c["gap"], now["any"])
        rate = torch.where(now["any"][..., None], self.wear_rate(hidden, task["measured"], who["speed"]), c["rate"])
        w = node.to(level.dtype)
        news = any_new | now["any"]                                                # a repeated or empty packet leaves no trace
        new = dict(fast=fast2.view_as(fast), slow=slow2.view_as(slow), log_w=log_w, hidden=hidden, level=level, rate=rate,
                   context=torch.where(any_new[..., None], task["context"], st["context"]), gamma=after["gamma"], common=(w * level).sum(-1), time=time, told=c["told"],
                   hours=torch.where(news, 0.0, c["hours"]), a_time=torch.where(news, time, c["since"]))
        wide = lambda on_, y: on_.view(*on_.shape, *[1] * (y.ndim - 2))  # noqa: E731
        new.update({"a_" + k_: torch.where(wide(news, new[k_]), new[k_], c["left"][k_]) for k_ in ANCHOR})
        state = {k_: torch.where(wide(there, new[k_]), new[k_], st[k_]) for k_ in STATE}
        left = c["left"]
        info = dict(z=z, moved=prior_level - st["level"], b_slow=left["slow"], b_faded=slow, b_context=st["context"], b_common=left["common"], b_gamma=left["gamma"], quiet=c["gap"],
                    any=now["any"], pattern=now["pattern"], quality=quality.view(*i.shape, 8), readout=task["h"], context=task["context"], trust=task["r"], prior_gamma=before["gamma"],
                    macro=after["macro"], gamma=after["gamma"], node=node, speed_mean=after["speed_mean"], speed_var=after["speed_var"],
                    entropy=after["entropy"], surprise=score.view(i.shape), gain=gain.view(*i.shape, 96), prior_level=prior_level, new=any_new,
                    any_family=fresh_family, sources=task["available"])
        if not blind:
            info.update(log_like=log_like, evidence=evidence, crossed=after["crossed"], prior_crossed=before["crossed"], fallback=after["fallback"], adjust=c["adjust"],
                        generator=c["generator"])
        if raw is not None:
            info.update(value=raw, source_v=v, source_on=on, source_quality=local)
        if "concepts" in task:
            info["concepts"] = task["concepts"]
        return state, info, task, graph

    # ---- a whole stream ----------------------------------------------------------------------------------------------
    def forward(self, b, encoded=None, draws=None, detach=False, keep_tasks=False):
        """b from streams.collate. Every output at event i depends on events up to i only. detach: the posterior reads the observation
        without sending gradients back into it. The task passes of training never ask for that: their likelihood term has a pass of its
        own on detached numbers (`forecast.filtered`), and the forecast is meant to shape the observation through the posterior."""
        e = self.encode(b) if encoded is None else encoded
        n, length = b["valid"].shape
        now, idx = self.ref.direct(b), self.ref.index(b)
        new_root = b["unconsumed"] * (b["fresh"] & b["valid"][..., None])
        if draws is None and self.sampling:
            z = self.observation(e, torch.arange(length).expand(n, -1), now, self.ref.governed(b["regime"]))
            sets = [(lo, hi, self.people(n, u)) for lo, hi, u in self.stretches(b, z, now["any"])]
        else:
            sets = [(0, length, self.people(n, draws))]
        states, rows, tasks, people, origins, trust = [], [], [], [], [], torch.zeros(n, length, 3)
        for lo, hi, who in sets:                                                   # every set of draws replays the tool from its first event
            first = st = self.initial(b, who, 1)
            seen = []
            for i in range(hi):
                at = torch.full((n, 1), i)
                part = {k: x[:, i: i + 1] for k, x in idx.items()}
                st, info, task, _ = self.step(b, e, st, who, at, part, {k: x[:, i: i + 1] for k, x in now.items()}, new_root[:, i: i + 1], trust, detach)
                seen.append(st)
                if i >= lo:                                                        # a capture is judged once, when it arrives
                    trust = torch.cat((trust[:, :i], task["r"].detach(), trust[:, i + 1:]), 1)
                    rows.append(info), tasks.append(task if keep_tasks else None)
            states += seen[lo:]
            if len(sets) > 1:                                                      # where the replays of these forecasts begin, under their own draws
                at, whole = b["last_query"][:, lo:hi], {k: torch.cat([s[k] for s in seen], 1) for k in STATE}
                origins.append({k: torch.where((at >= 0).view(*at.shape, *[1] * (x.ndim - 2)), take(x, at), first[k]) for k, x in whole.items()})
                people.append({k: x.expand(n, hi - lo, *x.shape[2:]) for k, x in who.items()})
        join = lambda xs: {k: torch.cat([x[k] for x in xs], 1) for k in xs[0] if torch.is_tensor(xs[0][k])}  # noqa: E731
        out = dict(join(rows), state=join(states), encoded=e, who=join(people) if people else sets[0][2], trust_table=trust, now=now)
        if origins:
            out["origin"] = join(origins)
        if keep_tasks:
            out["read"] = join(tasks)
            out["read"]["value"] = None
        return dict(out, direct=self.assemble(out, out["state"]))

    def assemble(self, info, st):
        """The 160 numbers of the direct branch. No physical forecast, no residual scale, nothing fitted on targets."""
        wear, rate = st["common"] / self.facts["wear_sd"], (info["node"].to(st["rate"].dtype) * st["rate"]).sum(-1) / self.facts["rate"]
        x = torch.cat((st["slow"], info["readout"], info["context"], info["quality"], info["gamma"].float(),
                       torch.stack((info["speed_mean"], info["speed_var"].clamp_min(1e-12).sqrt()), -1).float(), torch.stack((wear, rate), -1)), -1)
        for lo, hi in self.off:
            x = torch.cat((x[..., :lo], torch.zeros_like(x[..., lo:hi]), x[..., hi:]), -1)
        return x

    # ---- what a forecast would have been without some sources ---------------------------------------------------------
    def branch(self, b, o, keep, bank=None, feed=False, detach=False):
        """The rows of `forward` at every pass end if some of what came since the previous forecast had not. The clock runs on, the
        state starts from the one stored at that forecast, and everything between is computed again. keep: force, photo, chip photo;
        semantics of withheld reports as in V2.1 (`Network.branch`). A replay is never stored."""
        keep, e, length = tuple(map(bool, keep)), o["encoded"], b["valid"].shape[1]
        if feed and keep != (False, True, True):
            raise ValueError("a lost delivery is defined for the force recording alone")
        at, seg = b["last_query"], b["segment"]
        st = o.get("origin")
        if st is None:
            start = self.initial(b, o["who"], length)
            st = {k: torch.where((at >= 0).view(*at.shape, *[1] * (start[k].ndim - 2)), take(o["state"][k], at), start[k]) for k in STATE}
        force, retold = keep[0] or feed, False
        if keep != ALL and (force or keep[2]):
            bank, retold = self.alternatives(b, e) if bank is None else bank, True
        source = bank if retold else e
        trust = o["trust_table"]
        if retold:
            trust = trust.repeat(1, 1 + len(VERSIONS), 1)
            version = length * (1 + VERSIONS.index("feed" if feed else keep))
        direct = self.ref.direct(b, keep)
        root = b["unconsumed"] * (b["fresh"] & b["valid"][..., None]) * torch.tensor([keep[0], keep[1], force or keep[2]])
        if retold:
            root = torch.cat((root[..., :2], (b["alt_unconsumed"][..., version // length - 1] * b["fresh"][..., 2] * b["valid"])[..., None]), -1)
        info = None
        for j in range(seg.shape[-1]):
            i = torch.where(b["query"] & b["valid"], seg[..., j], -1)
            latest = take(b["latest"], i)
            report, new = latest[..., 2], latest[..., 2] > at
            old = b["before"][..., 2]
            if not (force or keep[2]):
                report = torch.where(new, old, report)
            elif retold:
                told = take(source["token_mask"][:, version: version + length, 25:].any(-1), report)
                report = torch.where(new, torch.where(told, report + version, old), report)
            now_latest = torch.stack((*(latest[..., m] if keep[m] else b["before"][..., m] for m in range(2)), report), -1)
            now_latest = torch.where((i >= 0)[..., None], now_latest, -1)
            gone = torch.stack([(now_latest[..., m] % length != latest[..., m]) | (now_latest[..., m] < 0) for m in range(3)], -1)
            memory = torch.where(gone[..., None], b["memory_before"], take(b["memory"], i).masked_fill((i < 0)[..., None, None], -1))
            clause = take(b["clause_latest"], i) if force else take(b["clause_latest"], at).masked_fill(at < 0, -1)
            idx = dict(latest=now_latest, memory=memory, new=torch.where(now_latest >= 0, now_latest % length, -1) > at[..., None],
                       clause=clause.masked_fill(i < 0, -1), gap=take(b["gap"], i))
            now = {k: take(x, i) for k, x in direct.items()}
            st, row, _, _ = self.step(b, source, st, o["who"], i, idx, now, take(root, i), trust, detach)
            last = i == torch.arange(length).expand_as(i)
            info = row if info is None else {k: torch.where(last.view(*last.shape, *[1] * (row[k].ndim - 2)), row[k], info[k]) for k in row if torch.is_tensor(row[k])}
        return dict(info, state=st, bank=bank, direct=self.assemble(info, st))

    def captures(self, b, i, at, keep, version=None, told=None):
        """What a reader finds at events i [B, L] if the sources withheld between `at` and each row's own forecast never came: the
        newest capture of every family, the two before it, the newest earlier one of the block, and the newest force clause."""
        length = b["valid"].shape[1]
        t, row = torch.arange(length), torch.arange(length)[:, None]
        came = (t <= i[..., None]) & (i >= 0)[..., None]
        zone = (t > at[..., None]) & (t <= row)                       # delivered since the previous forecast of the row
        latest, memory = [], []
        for m in range(3):
            stays = keep[m] if m < 2 else version is not None or keep == ALL
            on = (b["fresh"][..., m] & b["valid"])[:, None] & came & (~zone | stays)
            if m == 2 and version is not None:                       # a report that could not have been written stays away too
                on = on & (~zone | told[:, None])
            place = torch.where(on, t, -1)
            top = place.topk(min(3, length), -1).values
            top = torch.cat((top, top.new_full((*top.shape[:-1], 3 - top.shape[-1]), -1)), -1)
            block = take(b["block"], i)
            same = torch.where(on & (b["block_of"][..., m][:, None] == block[..., None]) & (t != top[..., :1]), t, -1).amax(-1)
            same = torch.where((block > 0) & (same != top[..., 1]) & (same != top[..., 2]), same, -1)
            got = torch.cat((top, same[..., None]), -1)
            if m == 2 and version is not None:
                got = torch.where((got > at[..., None]) & (got <= row) & (got >= 0), got + version, got)
            latest.append(got[..., 0]), memory.append(got[..., 1:])
        clause = (b["slot_mask"][..., FORCE_SLOT] & b["valid"])[:, None] & came & (~zone | keep[0])
        return dict(latest=torch.stack(latest, -1), memory=torch.stack(memory, -2), clause=torch.where(clause, t, -1).amax(-1))

    def follow(self, b, o, r, keep, hops=2):
        """Carries the replays r of `branch` on through the next scheduled forecasts, with everything that is delivered later as it was;
        what was withheld stays withheld. Yields the position of that forecast for every row [B, L] (-1: none) and the rows there.
        A later report keeps the share of new roots that it had in the true delivery."""
        keep, e, length = tuple(map(bool, keep)), o["encoded"], b["valid"].shape[1]
        retold = keep != ALL and (keep[0] or keep[2])
        source, trust, version, told = (r["bank"] if retold else e), o["trust_table"], None, None
        if retold:
            trust = trust.repeat(1, 1 + len(VERSIONS), 1)
            version = length * (1 + VERSIONS.index(keep))
            told = source["token_mask"][:, version: version + length, 25:].any(-1)
        q, t = b["query"] & b["valid"], torch.arange(length)
        later = torch.where(q, t, length).flip(1).cummin(1).values.flip(1)              # the forecast at or after every event
        later = torch.cat((later[:, 1:], torch.full((len(q), 1), length)), 1)
        later = torch.where(later < length, later, -1)
        direct, root = self.ref.direct(b), b["unconsumed"] * (b["fresh"] & b["valid"][..., None])
        st, at, here = r["state"], b["last_query"], torch.where(q, t, -1)
        for _ in range(hops):
            here = torch.where(here >= 0, take(later, here), -1)
            seg, info = take(b["segment"], here).masked_fill((here < 0)[..., None], -1), None
            for j in range(seg.shape[-1]):
                i = seg[..., j]
                idx = self.captures(b, i, at, keep, version, told)
                idx.update(new=torch.where(idx["latest"] >= 0, idx["latest"] % length, -1) > take(b["last_query"], i)[..., None], gap=take(b["gap"], i))
                now = {k: take(x, i) for k, x in direct.items()}
                st, row, _, _ = self.step(b, source, st, o["who"], i, idx, now, take(root, i), trust)
                last = (i == here) & (i >= 0)
                info = row if info is None else {k: torch.where(last.view(*last.shape, *[1] * (row[k].ndim - 2)), row[k], info[k]) for k in row if torch.is_tensor(row[k])}
            yield here, dict(info, state=st, direct=self.assemble(info, st))

    # ---- laws --------------------------------------------------------------------------------------------------------
    def neural(self, direct, macro, who_speed, log_prior):
        """Law of the remaining life from the direct branch alone. direct [Q, 160], macro [Q, D, 4], who_speed and log_prior [Q, D]."""
        if self.settings.memory == "shuffled":
            lo, hi = BLOCKS["memory"]
            order = np.random.default_rng(len(direct)).permutation(len(direct))  # a fixed shift would hand every forecast a later memory
            direct = torch.cat((direct[:, :lo], direct[torch.from_numpy(order), lo:hi], direct[:, hi:]), -1)
        x = self.trunk(direct)
        part = self.endpoint
        if self.settings.decoder in STATELESS:
            return dict(law=self.experts(x), x=x, log_omega=None)
        log_omega = self.routing(x, macro, who_speed, log_prior)
        return dict(law=Mixture(log_omega.flatten(1), self.experts(x, who_speed)), x=x, log_omega=log_omega, has_endpoint=part is not None)

    def rows(self, o, on):
        """Arguments of `neural` for the chosen events. on [B, L]."""
        macro, own = o["macro"][on], {k: o["who"][k].expand(*on.shape, -1)[on] for k in ("speed", "log_weight")}
        return dict(direct=o["direct"][on], macro=macro / macro.sum((-1, -2), keepdim=True).clamp_min(1e-300) if bool(self.filtering) else macro,
                    who_speed=own["speed"], log_prior=torch.log_softmax(own["log_weight"], -1))

    def provisional(self, direct):
        """One lognormal that reads the direct numbers, before the experts exist."""
        out = self.early(direct).double()
        m0, s0 = self.early_scale
        spread = 0.05 + 1.95 * torch.sigmoid(out[..., 1] + math.log(0.95 / 1.0))
        return Mixture(torch.zeros((*out.shape[:-1], 1), dtype=torch.float64), Lognormal((m0 + s0 * out[..., 0])[..., None], (s0 * spread)[..., None]))

    @staticmethod
    def physical(base):
        """The cross-fitted physical forecast as a law (handbook 8.6): log_a, m, s of the chosen rows."""
        mu = base["log_a"] - math.log(100.0) + base["m"]
        return Mixture(torch.zeros((*mu.shape, 1), dtype=torch.float64), Lognormal(mu[..., None], base["s"][..., None]))

    def invariant(self, o, b, on):
        """The 15 numbers whose meaning does not depend on the coordinates of one training run: they feed the branch router. The gap counts
        from the last news, so asking for forecasts more often does not change any weight."""
        return torch.cat((o["quality"][on], o["prior_gamma"][on].float(),
                          torch.stack((torch.log1p(o["quiet"][on] / 100), torch.log1p(b["time"][on] / 100), o["speed_mean"][on]), -1).float()), -1)

    def describe(self):
        count = lambda m: 0 if m is None else sum(p.numel() for p in m.parameters())  # noqa: E731
        return dict(settings=asdict(self.settings), parameters={k: count(m) for k, m in self.named_children()}, total=count(self))
