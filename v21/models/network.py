"""The MDRUL V2.1 network (handbook 4 to 8, 11.5).

Order inside one pass over a batch of tools [B, L events]:
  encode    frozen features -> tokens -> shared / private / context parts of every capture
  observe   fresh force and photos only -> 16 numbers
  state     joint filter over nine speeds and seven phases
  read      three scores per source, budgeted attention over captures delivered so far -> 32 numbers
  progress  wear level and rate per speed
  pack, predict   120 numbers -> four experts around the physical forecast -> time bands
`branch` repeats the last three from the previous forecast onwards with chosen sources withheld. No label enters anywhere.
"""
import zlib
from dataclasses import asdict, dataclass, replace

import torch
from torch import nn

from models.physical import PhysicalBypass
from v21.data.streams import VERSIONS, take
from v21.models import joint_filter
from v21.models.emission import Bottleneck, Emission
from v21.models.factors import CHIP_SLOT, FORCE_SLOT, TOKENS, Adapters, ChipNumbers, Factors, OperatingContext, cosine
from v21.models.phase_generator import PhaseGenerator, kernel
from v21.models.prognosis import SCALED, Experts, Prospective, Tilt, forecast
from v21.models.progression import ClassMap, Progression, StateWear
from v21.models.root_attention import EPS, Gates, RootAttention, family_nets, masked_softmax
from v21.models.speed_grid import SpeedGrid

CUT = (0, 16, 25, 29)  # rows of force, photo and report tokens
ALL = (True, True, True)


@dataclass(frozen=True)
class Design:
    """Every switch of the network. The defaults are the full model of handbook 11.4."""
    factors: str = "split"          # split, no_private, no_context, single (R4, R5)
    attention: str = "roles"        # roles, free, latest, uniform, zero, same_block
    queries: int = 4
    time_code: str = "log"          # log, time2vec
    mixer_start: float = 0.0
    gate: str = "full"              # full, quality, utility, constant, no_decay
    value: bool = True              # factor C: predicted usefulness enters the gate
    phases: tuple = (2, 2, 2, 1)
    nodes: int = 9
    proportional: bool = False
    controls: str = "none"          # none, regime (V21-D3)
    observation: int = 16
    compress: str = "learned"       # learned, pca (6.3)
    inflate: bool = True
    shift: bool = True
    progression: bool = True        # factor B, with nodes
    offsets: bool = True
    ordered_classes: bool = False
    anchor: str = "ridge"           # ridge (factor A on), age (off), none (direct control)
    correction_gate: bool = True
    experts: str = "state"          # state, single, free
    speeds: str = "nodes"           # nodes: a forecast per speed node, then their mixture; moments: one forecast from its mean and spread
    tilt: str = "bands"             # bands (factor D on), none (off), single, global
    tilt_bound: float = 2.0
    edges: tuple = (100.0, 300.0, 600.0)
    prospective: bool = False       # auxiliary absolute endpoint of handbook 9.7
    bypass: bool = True
    chips: str = "clause"           # clause; numbers: the chip photo's statistics in place of the sentence about them (4.4)
    decoder: str = "states"         # what an observation is judged against: "states"; "wear": also the wear expected by then;
    #                                 "factored": that wear for the one direction of the observation that follows it (7.9)

    def off(self, **k):
        return replace(self, **k)


def pick(x, index):
    """x [B, L, 3, ...] at index [B, N, 3, ...K] for the family of the third axis; zero where the index is -1."""
    b = torch.arange(len(x)).view(-1, 1, 1, *[1] * (index.ndim - 3))
    m = torch.arange(3).view(1, 1, 3, *[1] * (index.ndim - 3))
    v = x[b, index.clamp_min(0), m]
    return v.masked_fill((index < 0).view(*index.shape, *[1] * (v.ndim - index.ndim)), 0)


def put(shape, where, value):
    """Zeros of [*where.shape, *shape] with `value` at the True positions."""
    return value.new_zeros((*where.shape, *shape)).index_put((where,), value) if where.any() else torch.zeros((*where.shape, *shape), dtype=value.dtype)


class Network(nn.Module):
    def __init__(self, design, facts):
        """facts: numbers fitted on the fit tools (typical gap, life, wear scales); no tool is named in the network.
        Every part draws its start from the seed and its own name, so arms start alike in all parts they share."""
        super().__init__()
        d = self.design = design
        self.facts, anchored, base = dict(facts), d.anchor != "none", int(torch.randint(2**31, (1,)))
        for name, make in dict(
                adapters=Adapters, factors=lambda: Factors(d.factors), operating=OperatingContext, bypass=lambda: PhysicalBypass("relative"),
                chip_numbers=ChipNumbers if d.chips == "numbers" else None,
                bottleneck=lambda: Bottleneck(d.observation, d.compress == "pca"),
                emission=lambda: Emission(d.observation, inflate=d.inflate, shift=d.shift, decoder=d.decoder),
                bridge=lambda: nn.Linear(d.observation, 16) if d.observation != 16 else nn.Identity(),
                generator=lambda: PhaseGenerator(facts["life_s"], d.phases, proportional=d.proportional), grid=lambda: SpeedGrid(d.nodes),
                gates=lambda: Gates(facts["gap_s"]), unimodal=lambda: family_nets(32, 16, 2),
                attention=lambda: RootAttention(d.attention, d.queries, d.time_code, mixer_start=d.mixer_start),
                progression=lambda: Progression(facts["first_wear"], facts["rate"], facts["step"], facts["wear_sd"], d.offsets),
                state_wear=lambda: StateWear(facts["wear_mean"], facts["wear_sd"]), classes=lambda: ClassMap(d.ordered_classes),
                provisional=lambda: Experts(1, d.correction_gate, anchored),
                experts=lambda: Experts(1 if d.experts == "single" else 4, d.correction_gate, anchored),
                free_gate=(lambda: nn.Linear(64, 4)) if d.experts == "free" else None,
                tilt=None if d.tilt == "none" else lambda: Tilt(d.tilt, d.tilt_bound, d.edges)).items():
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(base + zlib.crc32(name.encode()))
                setattr(self, name, None if make is None else make())
        self.prospective = Prospective(self.experts, self.tilt, self.free_gate, d.observation) if d.prospective else None
        self.register_buffer("aux_mean", torch.zeros(120))
        self.register_buffer("aux_sd", torch.ones(120))
        self.register_buffer("regime_mean", torch.zeros(3, dtype=torch.float64))
        self.register_buffer("regime_sd", torch.ones(3, dtype=torch.float64))
        self.register_buffer("filtering", torch.tensor(False))   # False until P5 has fitted the state model
        self.register_buffer("experts_on", torch.tensor(False))  # False until P7: the provisional single head answers
        if d.decoder != "states":
            if not d.progression or d.prospective:
                raise ValueError("this decoder needs the wear memory, and is not combined with the prospective arm")
            self.register_buffer("expecting", torch.tensor(False))  # False until P6w: measurements are judged by state alone

    @torch.no_grad()
    def fit_inputs(self, by_tool):
        """P0: every input scale from the undamaged streams of the fit tools, each tool with equal weight. by_tool: {tool: batch of one}."""
        units, on = sorted(by_tool), {u: b["valid"] for u, b in by_tool.items()}
        a = self.adapters.scales
        a["force"].fit({u: (b["force_x"][on[u]], (b["force_mask"] & b["axes"][..., None])[on[u]][..., None]) for u, b in by_tool.items()}, units)
        a["image"].fit({u: (b["image_x"][on[u]], b["image_mask"][on[u]][..., None]) for u, b in by_tool.items()}, units)
        a["text"].fit({u: (b["slots"][on[u]], b["slot_mask"][on[u]][..., None]) for u, b in by_tool.items()}, units)
        a["physical"].fit({u: (b["physical"][on[u]], b["physical"][on[u]].isfinite()) for u, b in by_tool.items()}, units)
        self.bypass.fit(by_tool, units)
        if self.chip_numbers is not None:
            self.chip_numbers.scale.fit({u: (b["chips"][on[u]], b["chips"][on[u]].isfinite()) for u, b in by_tool.items()}, units)
        self.gates.fit_quality([b["quality"][on[u]] for u, b in by_tool.items()])
        r = torch.stack([torch.stack([torch.nanmean(b["regime"][on[u]], 0), torch.nanmean(b["regime"][on[u]].square(), 0)]) for u, b in by_tool.items()])
        mean = torch.nanmean(r[:, 0], 0)
        sd = (torch.nanmean(r[:, 1], 0) - mean.square()).clamp_min(1e-4).sqrt()
        self.regime_mean.copy_(mean.nan_to_num(0.0)), self.regime_sd.copy_(sd.nan_to_num(1.0))

    # ---- representation ------------------------------------------------------------------------------------------
    def tokens(self, b, hide=None):
        """64-wide tokens [B, L, 29, 64], their mask, and one pooled vector per family [B, L, 3, 64]."""
        on = b["fresh"] & b["valid"][..., None]
        z, mask, pooled = [], [], []
        for m in range(3):
            f, a = on[..., m], self.adapters
            if m == 0:
                known = b["physical"][f].isfinite()
                t, k = a.force(b["force_x"][f], b["force_mask"][f], b["physical"][f].nan_to_num(0.0), known, b["reference"][f], b["axes"][f],
                               None if hide is None else hide[f]) if f.any() else (torch.zeros(0, 16, 64), torch.zeros(0, 16, dtype=torch.bool))
                p = a.pooled(m, t, k)
            elif m == 1:
                t, k = a.image(b["image_x"][f], b["image_mask"][f])
                p = a.pooled(m, t, k)
            else:
                t, k, p = self.words(b["slots"][f], b["slot_mask"][f])
            z.append(put((TOKENS[m], 64), f, t)), mask.append(put((TOKENS[m],), f, k)), pooled.append(put((64,), f, p))
        return torch.cat(z, -2), torch.cat(mask, -1), torch.stack(pooled, -2)

    def words(self, x, mask):
        """Report clauses [N, 4, 1024]. The force clause belongs to the force recording, so the report's summary leaves it out."""
        t, k = self.adapters.text(x, mask)
        elsewhere = [FORCE_SLOT] if self.chip_numbers is None else [FORCE_SLOT, CHIP_SLOT]
        return t, k, self.adapters.pooled(2, t, k & ~torch.isin(torch.arange(4), torch.tensor(elsewhere)))

    def split(self, m, z, pooled, on):
        """Shared, private and context parts of one family: of its summary [..., 64] and of its tokens [..., T, 64]."""
        s, v, c = (x * on[..., None] for x in self.factors(m, pooled))
        return (s, v, c, *self.factors.tokens(m, z))

    def report(self, b, part, mask):
        """The arm that reads the chip photo as numbers: they take the place of its clause, with the same source and mask."""
        if self.chip_numbers is None:
            return part
        s, v, c, shared, private = part
        x, chip = self.chip_numbers(b["chips"], b["chip_age"], mask[..., CHIP_SLOT]), (torch.arange(4) == CHIP_SLOT)[:, None]
        return s + x, v, c, torch.where(chip, x[..., None, :], shared), private * ~chip

    def encode(self, b, hide=None):
        z, mask, pooled = self.tokens(b, hide)
        fresh = b["fresh"] & b["valid"][..., None]
        parts = [self.split(m, z[..., CUT[m]: CUT[m + 1], :], pooled[..., m, :], fresh[..., m]) for m in range(3)]
        parts[2] = self.report(b, parts[2], mask[..., 25:])
        s, v, c = (torch.stack([p[i] for p in parts], 2) for i in range(3))
        previous = b["memory"][..., 0]
        known = fresh & (previous >= 0)
        return dict(shared_tokens=torch.cat([p[3] for p in parts], 2), private_tokens=torch.cat([p[4] for p in parts], 2), token_mask=mask,
                    s=s, v=v, c=c, pooled=pooled, clause=self.clause(parts[2][3], mask[..., 25:]),
                    novelty=torch.where(known, 1 - cosine(s, pick(s, previous)), 0.0), novelty_known=known.float(),
                    capture=b["capture"], time=b["time"], quality=b["quality"], unconsumed=b["unconsumed"], chip=mask[..., 25 + CHIP_SLOT])

    def clause(self, tokens, mask):
        """The force clause as a 32-wide summary, in case its recording was lost on the way."""
        return self.factors.norm[2](tokens[..., FORCE_SLOT, :]) * mask[..., FORCE_SLOT, None]

    def without(self, b, e):
        """The captures of `encode` (L rows), followed by L rows for each of the VERSIONS in which a report could have read."""
        out = {k: [v] for k, v in e.items()}
        previous = b["memory"][..., 2, 0]
        for a in range(len(VERSIONS)):
            on = b["alt_mask"][..., a, :].any(-1) & b["valid"]
            t, k, p = self.words(torch.cat((b["slots"][on][:, :3], b["alt_status"][on][:, [a]]), 1), b["alt_mask"][on][:, a])
            t, k, p = put((4, 64), on, t), put((4,), on, k), put((64,), on, p)
            s, v, c, st, vt = self.report(b, self.split(2, t, p, on), k)
            known = on & (previous >= 0)
            row = dict(shared_tokens=st, private_tokens=vt, token_mask=k, s=s, v=v, c=c, pooled=p, quality=b["alt_quality"][..., a, :],
                       unconsumed=b["alt_unconsumed"][..., a], novelty=torch.where(known, 1 - cosine(s, take(e["s"][:, :, 2], previous)), 0.0),
                       novelty_known=known.float())
            for name, x in e.items():
                if name in ("shared_tokens", "private_tokens", "token_mask"):
                    x = torch.cat((torch.zeros_like(x[:, :, :25]), row[name]), 2)
                elif name in row:
                    x = torch.cat((torch.zeros_like(x[:, :, :2]), row[name][:, :, None]), 2)
                elif name == "clause":
                    x = self.clause(st, k)
                elif name == "chip":
                    x = k[..., CHIP_SLOT]
                out[name].append(x)
        return {k: torch.cat(v, 1) for k, v in out.items()}

    # ---- state ---------------------------------------------------------------------------------------------------
    def direct(self, b, keep=ALL):
        """Fresh direct measurements that count: flags, pattern code and acquisition quality."""
        j = b["fresh"][..., :2] & b["valid"][..., None] & torch.tensor(keep[:2])
        q = torch.stack((b["axes"].double().mean(-1), torch.ones_like(b["time"])), -1) * j
        return dict(on=j, any=j.any(-1), pattern=j[..., 0] * 1 + j[..., 1] * 2, weight=q, quality=q.sum(-1) / j.sum(-1).clamp_min(1))

    def observe(self, e, now):
        """83 numbers from direct measurements only -> 16. A report never reaches the likelihood (handbook 6.5)."""
        return put((self.design.observation,), now["any"], self.bottleneck(self.measurement(e, now)[now["any"]]))

    def measurement(self, e, now):
        """[..., 83] what an update of the state may read."""
        j = now["on"].float()
        w = (now["weight"] / now["weight"].sum(-1, keepdim=True).clamp_min(EPS)).float()
        h = (w[..., None] * e["s"][..., :2, :]).sum(-2)
        return torch.cat((h, (e["v"][..., :2, :] * j[..., None]).flatten(-2), torch.zeros_like(h[..., :16]), j, torch.zeros_like(j[..., :1])), -1)

    def controls(self, b):
        """Settings that governed each interval. "none": the release records none, so their effect is held at zero."""
        if self.design.controls == "regime":
            return ((b["regime"] - self.regime_mean) / self.regime_sd).nan_to_num(0.0)
        return torch.zeros((*b["valid"].shape, 3), dtype=torch.float64)

    def moves(self, b):
        """Rates and transition kernels of every event: they depend on time and speed, not on what was measured."""
        speeds, d = self.grid.speeds(), len(self.grid)
        c = self.controls(b)
        t = self.generator.transient(c[:, :, None], speeds) if self.design.controls == "regime" else \
            self.generator.transient(c[0, 0], speeds).expand(*b["valid"].shape, -1, -1, -1)
        j = t.shape[-1]
        moving = b["valid"] & (b["gap"] > 0)
        k = torch.eye(j, dtype=torch.float64).expand(*b["valid"].shape, d, j, j)
        if moving.any():
            k = k.clone().index_put((moving,), kernel(t[moving], b["gap"][moving][:, None].expand(-1, d)))
        return t, k

    def state(self, v, now, b, level=None, moves=None):
        """The filter. v is what `observe` returned, detached by the caller where the likelihood may not shape it. level
        [B, L, D]: wear expected before each measurement, for the decoders that use it."""
        t, k = self.moves(b) if moves is None else moves
        log_b = self.emission(v, now["pattern"], now["quality"], level=level)
        start = joint_filter.initial(self.grid.log_weight, t.shape[-1], len(v))
        f = joint_filter.run(start, k, log_b, self.generator.state, now["any"], b["valid"])
        return dict(filtered=f, kernels=k, transient=t, log_emission=log_b, start=start, **self.summary(f.posterior))

    @property
    def expects(self):
        return self.design.decoder != "states" and bool(self.expecting)

    def standard(self, level):
        """Expected wear in SDs of measured wear, without gradients: the likelihood may not shape the wear memory."""
        return ((level.detach() - self.facts["wear_mean"]) / self.facts["wear_sd"]).double()

    @torch.no_grad()
    def expected(self, e, v, now, b, value=None, tolerance=1e-4):
        """[B, L, D] wear that the memory of each speed expects before the measurements of every event.

        The state at an event needs the expected wear, which needs the reading at earlier events, which needs the state
        before them. Everything looks backwards, so repeating the pass settles event by event; the values are those of a
        strict event-by-event computation in evaluation mode, to `tolerance` micrometres."""
        was = {m: m.training for m in self.modules()}
        self.eval()
        try:
            moves, idx = self.moves(b), self.index(b)
            level = torch.full((*b["valid"].shape, len(self.grid)), float(self.facts["wear_mean"]))
            for _ in range(b["valid"].shape[1] + 1):
                s = self.state(v, now, b, self.standard(level), moves)
                r = self.read(e, b["time"], idx, self.summary(s["filtered"].prior)["gamma"], value, on=b["valid"])
                new = self.progress(v, r, s["node"], now["any"], b)["prior_level"]
                moved, level = float((new - level).abs()[b["valid"]].max()), new
                if moved <= tolerance:
                    return level
            raise ArithmeticError("the expected wear did not settle")
        finally:
            for m, on in was.items():
                m.training = on

    def summary(self, joint):
        """What the readouts see of a joint mass [..., D, J]."""
        macro = joint @ self.generator.group.to(joint.dtype)
        gamma = macro.sum(-2)
        p, mean, var = joint_filter.speed_moments(joint, self.grid.speeds())
        entropy = -(gamma * gamma.clamp_min(1e-300).log()).sum(-1) / torch.log(torch.tensor(float(gamma.shape[-1])))
        return dict(macro=macro, gamma=gamma, node=p, speed_mean=mean, speed_var=var, entropy=entropy)

    def blind(self, shape):
        """Placeholder before P5: one node without speed; the four state entries are zero (handbook 7.4)."""
        zero = torch.zeros(shape, dtype=torch.float64)
        return dict(macro=zero[..., None, None].expand(*shape, 1, 4), gamma=zero[..., None].expand(*shape, 4), node=zero[..., None] + 1,
                    speed_mean=zero, speed_var=zero, entropy=zero)

    # ---- reading the sources --------------------------------------------------------------------------------------
    def index(self, b):
        """Which captures a normal forecast at every event may use."""
        return dict(latest=b["latest"], memory=b["memory"], new=b["latest"] > b["last_query"][..., None], clause=b["clause_latest"], gap=b["gap"])

    def score(self, e, time, idx, prior, value=None):
        """Integrity, freshness and usefulness of the latest capture of each source, and its share of the budget (handbook 6.10)."""
        latest = idx["latest"]
        available = latest >= 0
        s = pick(e["s"], latest)
        age = torch.where(available, time[..., None] - pick(e["capture"], latest), 0.0)
        others = available[..., None, :] & ~torch.eye(3, dtype=torch.bool)
        both = available & others.any(-1)
        mean = (others[..., None] * s[..., None, :, :]).sum(-2) / others.sum(-1).clamp_min(1)[..., None]
        agree = torch.where(both, cosine(s, mean.detach()), 0.0)
        q = pick(e["quality"].nan_to_num(nan=-1e9), latest)
        q, known = self.gates.quality(q.masked_fill(~available[..., None] | (q < -1e8), torch.nan))
        uni = torch.stack([net(s[..., m, :]) for m, net in enumerate(self.unimodal)], -2)
        log_sd = torch.log(0.05 + 1.95 * torch.sigmoid(uni[..., 1])).detach() * available
        zero = torch.zeros_like(agree)
        g = prior.detach().float()[..., None, :].expand(*s.shape[:-1], 4)
        old = lambda t: torch.log1p(t.clamp_min(0) / 100).float()  # noqa: E731
        # quality 5, known 5, agreement, age, wall age, two flags, prior state 4, log spread, novelty, two flags, unused share
        x = torch.cat((q, known, torch.stack((agree, old(age), zero, both.float(), zero), -1), g,
                       torch.stack((log_sd, pick(e["novelty"], latest), available.float(), pick(e["novelty_known"], latest),
                                    pick(e["unconsumed"], latest)), -1)), -1)
        r = torch.sigmoid(torch.stack([net(x[..., m, :]) for m, net in enumerate(self.gates.integrity)], -2))[..., 0]
        unknown = torch.zeros((*time.shape, 3))  # no setting is recorded in this release
        measured = self.operating.measured(unknown, unknown.bool())
        fast = torch.stack([net(torch.cat((s[..., m, :], g[..., m, :], measured), -1)) for m, net in enumerate(self.gates.fast)], -2)[..., 0]
        # the force clause stands in for a recording that its own feed lost; it is judged as what it is, a report
        stand_in = (idx["clause"] >= 0) & (idx["clause"] > latest[..., 0])
        if stand_in.any():
            cs, c_age = take(e["clause"], idx["clause"]), time - take(e["time"], idx["clause"])
            xc = torch.cat((x[..., 2, :11], old(c_age)[..., None], x[..., 2, 12:]), -1)
            first = lambda full, new: torch.cat((torch.where(stand_in.view(*stand_in.shape, *[1] * (new.ndim - 2)), new, full[:, :, 0])[:, :, None],  # noqa: E731
                                                 full[:, :, 1:]), 2)
            r = first(r, torch.sigmoid(self.gates.integrity[2](xc))[..., 0])
            fast = first(fast, self.gates.fast[2](torch.cat((cs, g[..., 2, :], measured), -1))[..., 0])
            age, s, available = first(age, c_age), first(s, cs), first(available, torch.ones_like(stand_in))
        kind, use = self.design.gate, zero
        if kind in ("full", "quality", "no_decay"):
            use = use + torch.log(r + EPS)
        if kind not in ("constant", "no_decay"):
            use = use + torch.log(self.gates.freshness(age).exp() + EPS)
        if kind in ("full", "utility", "no_decay"):
            use = use + fast.clamp(-3, 3)
            if value is not None:
                use = use + (value / self.gates.value_scale).clamp(-3, 3)
        w = masked_softmax(use, available)
        sources = available[..., :2].sum(-1) + (available[..., 2] & take(e["chip"], latest[..., 2]))
        return dict(w=w, r=r * available, available=available, s=s, age=age, evidence=x, sources=sources, uni=uni, measured=measured,
                    gate=(w[..., None] * s).sum(-2), stand_in=stand_in)

    def read(self, e, time, idx, prior, value=None, trust_all=None, keep_weights=False, on=None):
        """h_read and fused context. trust_all: integrity of every capture when it was the latest one."""
        g = self.score(e, time, idx, prior, value)
        latest, memory = idx["latest"], idx["memory"]
        gather = lambda x: torch.cat([take(x[:, :, CUT[m]: CUT[m + 1]], latest[..., m]) for m in range(3)], 2)  # noqa: E731
        trust_all = g["r"] if trust_all is None else trust_all
        rows = dict(shared_tokens=gather(e["shared_tokens"]), private_tokens=gather(e["private_tokens"]), token_mask=gather(e["token_mask"]),
                    shared=g["s"], available=g["available"], age=g["age"], is_new=idx["new"],
                    old_shared=pick(e["s"], memory), old_private=pick(e["v"], memory), old_mask=memory >= 0,
                    old_age=torch.where(memory >= 0, time[..., None, None] - pick(e["capture"], memory), 0.0),
                    old_trust=pick(trust_all.detach(), memory))
        out = self.attention(g["gate"][on], {k: x[on] for k, x in rows.items()}, g["w"][on], g["r"][on], g["sources"][on], keep_weights)
        full = {k: put(tuple(x.shape[1:]), on, x) for k, x in out.items() if torch.is_tensor(x)}
        learned = (g["w"][..., None] * pick(e["c"], latest)).sum(-2)
        return dict(g, **full, context=self.operating(g["measured"], learned), attention=out["attention"], on=on, value=value)

    # ---- wear ----------------------------------------------------------------------------------------------------
    def speeds(self, d):
        return self.grid.speeds() if d == len(self.grid) and d > 1 else torch.zeros(d, dtype=torch.float64)

    def progress(self, v, r, node, evidence, b):
        """Runs the wear memory through all events. node [B, L, D]: weight of each speed after the event."""
        n, d = b["valid"].shape[1], node.shape[-1]
        speeds, p = self.speeds(d), self.progression
        hidden, level = p.initial(len(v), d)
        rate = p.rate(hidden, r["measured"][:, 0], speeds)
        obs, drift, gap = self.bridge(v), torch.zeros_like(level), (b["gap"] / 100).float()
        some = evidence.any(0).tolist()
        out = {k: [] for k in ("hidden", "level", "prior_level", "rate", "drift")}
        for i in range(n):
            step = rate * gap[:, i, None]
            prior, drift = level + step, drift + step
            level = prior
            if some[i]:
                hidden, level = p.update(hidden, prior, r["h"][:, i], obs[:, i], r["measured"][:, i], speeds, b["gap"][:, i], evidence[:, i])
                rate = p.rate(hidden, r["measured"][:, i], speeds)
            for k, x in zip(out, (hidden, level, prior, rate, drift)):
                out[k].append(x)
        out = {k: torch.stack(x, 1) for k, x in out.items()}
        return dict(out, **self.wear_summary(out["level"], out["prior_level"], out["rate"], node, b["block"]))

    def wear_summary(self, level, prior, rate, node, block):
        w = node.to(level.dtype)
        mean_rate, common, at = (w * rate).sum(-1), (w * level).sum(-1), self.progression.at_block
        return dict(common=common, wear=at(common, block), prior_wear=at((w * prior).sum(-1), block), mean_rate=mean_rate,
                    rate_sd=(w * (rate - mean_rate[..., None]).square()).sum(-1).clamp_min(1e-12).sqrt())

    # ---- forecast ------------------------------------------------------------------------------------------------
    def pack(self, time, gap, v, now, change, r, s, p, bypass, base, pair_seen):
        """The 120 numbers of handbook 8.8 per speed node, before scaling, and the 8 that steer the size of the correction."""
        d, observed = s["node"].shape[-1], now["any"]
        phys, usage = base["log_a"].float().clamp_min(0), base["log_usage"].float().clamp_min(0)
        flag = observed.float()
        shared = torch.cat((self.bridge(v) * flag[..., None], r["h"], bypass, r["context"], s["gamma"].float(),
                            torch.stack((s["entropy"], torch.log1p(time / 100), torch.log1p(gap / 100), s["speed_mean"],
                                         s["speed_var"].clamp_min(1e-12).sqrt()), -1).float()), -1)
        wear = torch.zeros((*time.shape, 4)) if p is None else torch.stack((p["common"], p["mean_rate"], p["rate_sd"], pair_seen.float()), -1)
        tail = torch.cat((change["value"], change["known"].float()[..., None], r["r"], flag[..., None],
                          torch.stack((phys, usage, phys - usage, base["s"].float(), base["force"].float()), -1), wear), -1)
        wide = lambda x: x[..., None, :].expand(*time.shape, d, -1)  # noqa: E731
        x = torch.cat((wide(shared), self.speeds(d).float().expand(*time.shape, d)[..., None], wide(tail)), -1)
        some, count = r["available"], r["available"].sum(-1).clamp_min(1)
        useful = torch.zeros_like(flag) if r["value"] is None else torch.where(
            some.any(-1), (r["value"] / self.gates.value_scale).masked_fill(~some, -10.0).amax(-1).clamp(-10, 10), 0.0)
        evidence = torch.stack((r["r"].amax(-1), r["r"].sum(-1) / count, useful, s["entropy"].float(), s["speed_var"].clamp_min(1e-12).sqrt().float(),
                                some[..., 0].float(), flag, torch.zeros_like(flag) if p is None else pair_seen.float()), -1)
        return x, evidence

    def change(self, v, v_all, now, b, same):
        """Difference from the previous measurement with the same pattern of sources."""
        known = now["any"] & (same >= 0) & (now["pattern"] == b["pattern"])
        return dict(value=(self.bridge(v) - self.bridge(take(v_all, same))) * known[..., None], known=known)

    def scale(self, x):
        return (x - self.aux_mean) / self.aux_sd

    @torch.no_grad()
    def fit_scale(self, by_tool, floor=0.05):
        """by_tool: packed rows [N, 120] of each fit tool. Only quantities in physical units are scaled. Trunks already
        trained on the previous scale are rewritten so that they compute the same function as before."""
        mean = torch.stack([x.mean(0) for x in by_tool]).mean(0)
        sd = torch.stack([(x - mean).square().mean(0) for x in by_tool]).mean(0).sqrt().clamp_min(floor)
        old_mean, old_sd = self.aux_mean.clone(), self.aux_sd.clone()
        self.aux_mean[SCALED], self.aux_sd[SCALED] = mean[SCALED], sd[SCALED]
        for experts in (self.provisional, self.experts):
            first = experts.trunk.net[0]
            first.bias += first.weight @ ((self.aux_mean - old_mean) / old_sd)
            first.weight *= self.aux_sd / old_sd

    @torch.no_grad()
    def fit_observation(self, by_tool):
        """After P4 (handbook 6.3): centre and scale the 16 numbers on fresh events of the fit tools, equal weight per
        tool. Everything that already reads them is rewritten to give the same answers. by_tool: rows [N, 16] each."""
        if bool(self.filtering):
            raise RuntimeError("the state model already relies on this scale")
        n, old = self.bottleneck, (self.bottleneck.center.clone(), self.bottleneck.scale.clone())
        raw = [v * old[1] + old[0] for v in by_tool]
        n.fit(raw)
        times, plus = n.scale / old[1], (n.center - old[0]) / old[1]  # old value = new value * times + plus
        if isinstance(self.bridge, nn.Linear):
            self.bridge.bias += self.bridge.weight @ plus
            self.bridge.weight *= times
            return
        for experts in (self.provisional, self.experts):
            w, b = experts.trunk.net[0].weight, slice(0, 16)
            w[:, 110] += w[:, b] @ plus  # present exactly when the observation is (column "emission valid")
            w[:, b] *= times
            w[:, 90:106] *= times        # a difference has no offset
        cell = self.progression.cell    # reads the observation only on events that have one
        cell.bias_ih += cell.weight_ih[:, 32:48] @ plus
        cell.weight_ih[:, 32:48] *= times
        first = self.state_wear.trunk[0]  # approximate on events without a measurement, whose entry is zero either way
        first.bias += first.weight[:, 32:48] @ plus
        first.weight[:, 32:48] *= times

    @torch.no_grad()
    def start_filter(self):
        """After P5: forecasts use the fitted state model. Gate columns that now receive its prior start at zero (10.4)."""
        self.filtering.fill_(True)
        for weight, columns in self.gates.state_columns():
            weight[:, columns] = 0.0

    @torch.no_grad()
    def start_experts(self):
        """Start of P7: the state experts take over the provisional trunk and gate; their own corrections start at zero."""
        self.experts.trunk.load_state_dict(self.provisional.trunk.state_dict())
        if self.experts.gate is not None:
            self.experts.gate.load_state_dict(self.provisional.gate.state_dict())
        for head in self.experts.heads:
            nn.init.zeros_(head.weight), nn.init.zeros_(head.bias)
        self.experts.start.copy_(self.provisional.start)
        self.experts_on.fill_(True)

    def predict(self, x, evidence, s, base, tilted=True, part=None):
        """Distribution of the remaining life. s: state summary whose macro mass weights the experts. part: the module whose
        experts, tilt and free gate answer; the network's own unless the prospective arm asks."""
        own, part = bool(self.experts_on), self if part is None else part
        if self.design.speeds == "moments":  # the column "speed of this node" becomes the mean speed
            x = (s["node"].to(x.dtype)[..., None] * x).sum(-2, keepdim=True)
            s = dict(s, macro=s["macro"].sum(-2, keepdim=True), node=s["node"].sum(-1, keepdim=True))
        q = (part.experts if own else self.provisional)(self.scale(x), evidence, base)
        node = s["node"].clamp_min(1e-300).log()[..., None]
        if q["mu"].shape[-1] == 1:
            log_w = node
        elif part.free_gate is not None:
            log_w = node + torch.log_softmax(part.free_gate(q["hidden"]), -1).double()
        else:
            log_w = s["macro"].clamp_min(1e-300).log()
        log_w = log_w - torch.logsumexp(log_w.flatten(-2), -1)[..., None, None]
        pooled = (s["node"].float()[..., None] * q["hidden"]).sum(-2)
        eta = part.tilt(pooled) if part.tilt is not None and tilted and own else None
        size = (log_w.exp() * (q["shift"].square() + q["spread"].square())).sum((-1, -2))
        return dict(life=forecast(log_w, q["mu"], q["sd"], eta, self.design.edges), eta=eta, pooled=pooled, correction=size, gate=q["gate"],
                    mu=q["mu"], sd=q["sd"], log_weight=log_w, raw_shift=q["shift"], raw_spread=q["spread"])

    # ---- the endpoint may already lie behind (handbook 9.7) ------------------------------------------------------------
    def unshifted(self, v, now):
        """Observations without the shift that belongs to their pattern of sources."""
        return v.double() - self.emission.offset[(now["pattern"] - 1).clamp_min(0)]

    def eight(self, s, v, now, b):
        """The filter over all eight states, the last one meaning "endpoint reached", without conditioning on survival.
        "macro" is conditional on being before the endpoint, for the experts; "node" is not."""
        k, start, j = s["kernels"], s["start"], s["kernels"].shape[-1]
        full = torch.cat((k, (1 - k.sum(-1, keepdim=True)).clamp_min(0)), -1)
        last = torch.zeros_like(full[..., :1, :])
        last[..., -1] = 1.0
        full = torch.cat((full, last), -2)
        p = self.prospective
        log_b = torch.cat((s["log_emission"], self.emission(v, now["pattern"], now["quality"], (p.mean, p.log_sd))), -1)
        state = torch.cat((self.generator.state, torch.tensor([s["log_emission"].shape[-1]])))
        mass = joint_filter.run(torch.cat((start, torch.zeros_like(start[..., :1])), -1), full, log_b, state, now["any"], b["valid"]).posterior
        alive = mass[..., :j] @ self.generator.group.to(mass.dtype)
        return dict(macro=alive / alive.sum((-1, -2), keepdim=True).clamp_min(1e-300), node=mass.sum(-1), reached=mass[..., -1].sum(-1))

    def absolute(self, time, x, evidence, s, base):
        """Distribution of the absolute endpoint: parts for `absolute_nll` and `absolute_cdf`, and the residual forecast."""
        o = self.predict(x, evidence, s, base, part=self.prospective)
        return dict(o, **self.prospective(o["pooled"], time))

    def rebase(self, o, base, tilted=True):
        """The same neural evidence around another physical forecast (handbook 6.11, third comparison)."""
        phys, usage = base["log_a"].float().clamp_min(0), base["log_usage"].float().clamp_min(0)
        new = torch.stack((phys, usage, phys - usage, base["s"].float(), base["force"].float()), -1)[..., None, :]
        x = torch.cat((o["x"][..., :111], new.expand(*o["x"].shape[:-1], 5), o["x"][..., 116:]), -1)
        return dict(self.predict(x, o["evidence"], o["state"], base, tilted), x=x, evidence=o["evidence"], state=o["state"])

    # ---- the whole pass ------------------------------------------------------------------------------------------
    def forward(self, b, base, value=None, encoded=None, tilted=True, keep_weights=False, detach_state=False, state=None, read=None):
        """b from streams.collate, base from training.crossfit. Every output at event i depends on events up to i only.

        detach_state: the filter reads the observation without sending gradients back into it. encoded, state, read: outputs
        of parts that are frozen in the current stage, computed earlier on the same batch."""
        e = self.encode(b) if encoded is None else encoded
        now = self.direct(b)
        v = self.observe(e, now)
        idx = self.index(b)
        blind = not bool(self.filtering)
        level = self.standard(self.expected(e, v, now, b, value)) if self.expects and state is None else None
        s = state if state is not None else self.blind(b["valid"].shape) if blind else self.state(v.detach() if detach_state else v, now, b, level)
        prior = s["gamma"] if blind else self.summary(s["filtered"].prior)["gamma"]
        r = self.read(e, b["time"], idx, prior, value, keep_weights=keep_weights, on=b["valid"]) if read is None else read
        p = self.progress(v, r, s["node"], now["any"], b) if self.design.progression else None
        bypass = self.bypass(b, self.adapters.scales["physical"]) * self.design.bypass
        x, evidence = self.pack(b["time"], b["gap"], v, now, self.change(v, v, now, b, b["same_pattern"]), r, s, p, bypass, base, b["pair_seen"])
        out = self.predict(x, evidence, s, base, tilted)
        wear_x = torch.cat((r["h"], self.bridge(v) * now["any"][..., None], bypass, s["gamma"].float()), -1)
        state_wear, residual = self.state_wear(wear_x, s["gamma"])
        return dict(out, encoded=e, v=v, now=now, state=s, read=r, wear=p, used=self.classes(s["gamma"]), state_wear=state_wear, wear_residual=residual,
                    x=x, evidence=evidence, bypass=bypass, prior=prior, expected=level)

    def branch(self, b, o, keep, base, value=None, tilted=True, feed=False, bank=None):
        """The forecast at every pass end if some of what arrived since the previous forecast had not (handbook 6.9, 9.6).

        o: output of forward on the same batch. keep: flags for force recording, photo, chip photo. A lost recording takes the
        clauses written from it along; feed=True (force only) loses the recording's own delivery and keeps the report. Withholding all
        three withholds the report too. The branch starts from the state after the previous forecast, replays the events in
        between without the withheld sources, and is never stored. Rows that are not pass ends are computed but meaningless.
        bank: output of `without`, needed when a report has to be told again."""
        keep, e, s0, r0 = tuple(map(bool, keep)), o["encoded"], o["state"], o["read"]
        at, seg = b["last_query"], b["segment"]  # [B, L], [B, L, S]
        if feed and keep != (False, True, True):
            raise ValueError("a lost delivery is defined for the force recording alone")
        n, here = at.shape[1], torch.arange(at.shape[1]).expand_as(at)
        whole = keep[:2] == (True, True)
        now = o["now"] if whole else self.direct(b, keep)
        partial = bool(((now["pattern"] != b["pattern"]) & now["any"]).any())  # one of two measurements of the same event
        v = self.observe(e, now) if partial else o["v"]
        blind = not bool(self.filtering)
        # ---- state
        if blind:
            s = self.blind(at.shape)
            prior_gamma = s["gamma"]
        else:
            log_all = self.emission(v, now["pattern"], now["quality"]) if partial and not self.expects else s0["log_emission"]
            if self.expects:
                wear = self.levels(b, o, v, now)
            mass = torch.where((at >= 0)[..., None, None], take(s0["filtered"].posterior, at), s0["start"][:, None])
            prior = mass
            for j in range(seg.shape[-1]):
                i = seg[..., j]
                moved = torch.einsum("bndl,bndlk->bndk", mass, take(s0["kernels"], i))
                moved = moved / moved.sum((-1, -2), keepdim=True).clamp_min(1e-300)
                if self.expects:
                    lb = self.emission(take(v, i), take(now["pattern"], i), take(now["quality"], i), level=self.standard(wear[j]))
                else:
                    lb = take(log_all, i)[..., None, :]
                like = torch.where(take(now["any"], i)[..., None, None], (lb - lb.amax((-1, -2), keepdim=True)).exp(), 1.0)[..., self.generator.state]
                new = moved * like
                there = (i >= 0)[..., None, None]
                prior = torch.where((i == here)[..., None, None], moved, prior)
                mass = torch.where(there, new / new.sum((-1, -2), keepdim=True).clamp_min(1e-300), mass)
            s, prior_gamma = self.summary(mass), self.summary(prior)["gamma"]
        # ---- sources
        force = keep[0] or feed
        new, report = b["latest"][..., 2] > at, b["latest"][..., 2]
        if not (force or keep[2]):
            report = torch.where(new, b["before"][..., 2], report)
        elif keep != ALL:
            bank = self.without(b, e) if bank is None else bank
            version = n * (1 + VERSIONS.index("feed" if feed else keep))
            told = take(bank["token_mask"][:, version: version + n, 25:].any(-1), report)
            report = torch.where(new, torch.where(told, report + version, b["before"][..., 2]), report)
        latest = torch.stack((*(b["latest"][..., m] if keep[m] else b["before"][..., m] for m in range(2)), report), -1)
        gone = torch.stack([(latest[..., m] % n != b["latest"][..., m]) | (latest[..., m] < 0) for m in range(3)], -1)
        idx = dict(latest=latest, memory=torch.where(gone[..., None], b["memory_before"], b["memory"]),
                   new=torch.where(latest >= 0, latest % n, -1) > at[..., None],
                   clause=b["clause_latest"] if force else take(b["clause_latest"], at).masked_fill(at < 0, -1),
                   gap=b["time"] - torch.where(at >= 0, take(b["time"], at), 0.0))
        trust = r0["r"] if bank is None else r0["r"].repeat(1, 1 + len(VERSIONS), 1)
        on = b["valid"] & b["query"]
        r = self.read(e if bank is None else bank, b["time"], idx, prior_gamma, value, trust_all=trust, on=on)
        # ---- wear
        p = None
        if self.design.progression:
            w0, prog, speeds, obs = o["wear"], self.progression, self.speeds(s["node"].shape[-1]), self.bridge(v)
            first = prog.initial(len(v), len(speeds))
            hidden = torch.where((at >= 0)[..., None, None], take(w0["hidden"], at), first[0][:, None])
            level = torch.where((at >= 0)[..., None], take(w0["level"], at), first[1][:, None])
            rate, before = prog.rate(hidden, r["measured"], speeds), level
            for j in range(seg.shape[-1]):
                i = seg[..., j]
                g = take(b["gap"], i)
                before = torch.where((i >= 0)[..., None], prog.advance(level, rate, g), level)
                h = torch.where((i == here)[..., None], r["h"], take(r0["h"], i))
                hidden, level = prog.update(hidden, before, h, take(obs, i), r["measured"], speeds, g, (i >= 0) & take(now["any"], i))
                rate = prog.rate(hidden, r["measured"], speeds)
            p = self.wear_summary(level, before, rate, s["node"], b["block"])
        bypass = o["bypass"] * keep[0]
        pair = b["pair_seen"] if keep[1] else take(b["pair_seen"], at) & (at >= 0)
        x, evidence = self.pack(b["time"], b["gap"], v, now, self.change(v, o["v"], now, b, b["same_pattern"]), r, s, p, bypass, base, pair)
        return dict(self.predict(x, evidence, s, base, tilted), state=s, read=r, wear=p, x=x, evidence=evidence, prior=prior_gamma, bank=bank)

    @torch.no_grad()
    def levels(self, b, o, v, now):
        """Wear expected before each event since the previous forecast, on the way a branch takes: a list of [B, L, D]."""
        at, seg, w0, prog, obs, out = b["last_query"], b["segment"], o["wear"], self.progression, self.bridge(v), []
        speeds, there = self.speeds(len(self.grid)), (at >= 0)[..., None]
        first = prog.initial(len(v), len(speeds))
        hidden = torch.where(there[..., None], take(w0["hidden"], at), first[0][:, None])
        level = torch.where(there, take(w0["level"], at), first[1][:, None])
        for j in range(seg.shape[-1]):
            i = seg[..., j]
            g, context = take(b["gap"], i), o["read"]["measured"]
            before = torch.where((i >= 0)[..., None], prog.advance(level, prog.rate(hidden, context, speeds), g), level)
            out.append(before)
            hidden, level = prog.update(hidden, before, take(o["read"]["h"], i), take(obs, i), context, speeds, g, (i >= 0) & take(now["any"], i))
        return out

    def describe(self):
        count = lambda m: 0 if m is None else sum(p.numel() for p in m.parameters())  # noqa: E731
        return dict(design=asdict(self.design), parameters={k: count(m) for k, m in self.named_children()}, total=count(self))
