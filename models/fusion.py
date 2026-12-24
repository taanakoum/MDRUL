"""WP05 fusion with optional additions that all read the same encoded tokens (guide 6.1-6.3).

`Evidence` keeps the original F0/F1 computation untouched. Each enabled part adds one block to `extra`, which the direct
head and the experts read next to the original inputs. With no part enabled the outputs equal WP05's.
"""
import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

import data.source  # noqa: F401
from wp05.fusion import Fusion
from wp09.reference import RefAdapters

from models.decomposition import Decomposition
from models.memory import SLOTS, recall
from models.observation import Bottleneck
from models.physical import ChipNumbers, PhysicalBypass
from models.reliability import Reliability
from models.wear import WearHead


# Quality numbers are shares between 0 and 1 (missing samples, dead axes, dark pixels). In clean recordings most are always 0, so
# their measured spread is WP05's floor of 0.0001 and one dead axis enters as 6,667 standard deviations (D-027). With this
# smallest spread no share can lie more than 10 away from its mean.
SHARE_SPREAD = 0.1


@dataclass(frozen=True)
class Architecture:
    """One field per intervention, so an arm states exactly what it changes. The defaults are WP09's A1."""
    fusion: str = "F1"
    regimes: int = 1
    bypass: str = "none"          # none, zero, absolute, relative
    interaction: str = "none"     # none, zero, latest, attention, repaired (attention with distinct queries and source marks)
    private: str = "none"         # none, shared, split
    reliability: str = "gate"     # gate (WP05), source_aware
    quality: str = "spread"       # spread (WP05: in units of the clean spread), share (spread of at least SHARE_SPREAD)
    observation: str = "pca"      # pca, supervised
    width: int = 16
    readout: str = "source"       # source (WP06 trunk), compact (guide 8.1)
    experts: str = "posterior"    # posterior, single, features
    location: str = "free"        # free, baseline
    wear: str = "none"            # none, level, increment
    classes: bool = False
    chips: bool = False           # chip-photo statistics as numbers
    reference: bool = False       # WP09's A1r: embeddings relative to the tool's early life (batch mode only)

    def __post_init__(self):
        allowed = dict(fusion=("F0", "F1"), bypass=("none", "zero", "absolute", "relative"),
                       interaction=("none", "zero", "latest", "attention", "repaired"), private=("none", "shared", "split"),
                       reliability=("gate", "source_aware"), quality=("spread", "share"), observation=("pca", "supervised"),
                       readout=("source", "compact"), experts=("posterior", "single", "features"),
                       location=("free", "baseline"), wear=("none", "level", "increment"))
        for k, v in allowed.items():
            if getattr(self, k) not in v:
                raise ValueError(f"{k} must be one of {v}, not {getattr(self, k)!r}")
        if self.observation == "supervised" and self.private == "none":
            raise ValueError("the supervised observation reads shared and private features")

    @property
    def splits(self):
        return self.private != "none" or self.interaction != "none" or \
            self.reliability == "source_aware"

    @property
    def shares(self):
        """The shared summary is a block of its own unless a history block already carries it."""
        return self.private != "none" and self.interaction == "none"

    @property
    def extra(self):
        """Width of the added readout block."""
        return (16 * self.chips + 16 * (self.bypass != "none") + 32 * (self.interaction != "none" or self.shares) + 48 * (self.private == "split")
                + self.width * (self.observation == "supervised") + 3 * (self.reliability == "source_aware"))


class Tap(nn.LayerNorm):
    """The original pooling norm, remembering its last output so that added blocks reuse the same encoding."""
    out = None

    def forward(self, x):
        self.out = super().forward(x)
        return self.out


class LatestImage(nn.Module):
    """Control for attention: the newest image delivered before this event, with its age. Same output width."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(34, 64), nn.GELU(), nn.Linear(64, 32))

    def forward(self, memory, times):
        value, seen = memory.value[:, :, 1, 0], memory.seen[:, :, 1, 0]
        age = torch.where(seen, times - memory.capture[:, :, 1, 0], 0.0).clamp_min(0)
        x = torch.cat((value * seen[..., None], torch.log1p(age / 100)[..., None].to(value.dtype), seen[..., None]), -1)
        return self.net(x)


def written_from_present(fresh, other_root):
    """[batch, event, modality]: true for a report that shares a physical source with another reading of the same event."""
    out = torch.zeros_like(fresh)
    out[..., 2] = fresh[..., 2] & (fresh[..., :2] & ~other_root[..., 2, :2]).any(-1)
    return out


class HistoricalAttention(nn.Module):
    """Four queries read the new evidence and up to two earlier summaries per modality.

    repaired: the first version starts its queries 30 times smaller than the term all four share, so they act as one; it
    also cannot tell a report from the recording it was written from, and counts both as sources (D-021)."""

    def __init__(self, balance=False, dropout=0.1, repaired=False):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(4, 32) * 0.02)
        self.condition, self.q, self.k, self.v = (nn.Linear(32, 32) for _ in range(4))
        self.kind, self.status = nn.Embedding(3, 32), nn.Embedding(2, 32)
        self.age = nn.Linear(1, 32)
        self.decay = nn.Parameter(torch.tensor(-2.0))
        self.out = nn.Linear(128, 32)
        self.norm = nn.LayerNorm(32)
        self.mix = nn.Sequential(nn.Linear(68, 16), nn.GELU(), nn.Linear(16, 1))
        nn.init.normal_(self.mix[-1].weight, std=1e-3)
        nn.init.constant_(self.mix[-1].bias, 2.2)
        self.null, self.none = nn.Parameter(torch.zeros(32)), nn.Parameter(torch.zeros(32))
        self.drop = nn.Dropout(dropout)
        self.balance = balance
        self.origin = None
        if repaired:
            with torch.no_grad():
                self.queries.copy_(nn.init.orthogonal_(torch.empty(4, 32)) * math.sqrt(32))
            self.origin = nn.Embedding(2, 32)  # own measurement, or written from another reading that is also present

    @staticmethod
    def eligible(fresh, memory, interaction):
        """Events where at least two physically different sources can be compared."""
        past = memory.seen.flatten(-2).any(-1)
        return fresh.any(-1) & (past | interaction), ~fresh.any(-1) & past

    def attend(self, query, key, kind, status, age, trust, mask, derived=None):
        """query (n, 32); key (n, k, 32); mask true where a key may be read. Returns (n, 32)."""
        n, k = mask.shape
        key = torch.where(mask[..., None], key, 0.0)
        age = torch.log1p(torch.where(mask, age, 0.0) / 100)[..., None].to(key.dtype)
        key = key + self.kind(kind) + self.status(status) + self.age(age)
        if self.origin is not None:
            key = key + self.origin((derived & mask).long())
        q = self.queries + self.condition(query)[:, None]
        split = lambda x: x.reshape(n, -1, 4, 8).transpose(1, 2)  # noqa: E731
        score = split(self.q(q)) @ split(self.k(key)).transpose(-1, -2) / math.sqrt(8)
        bias = torch.where(mask, trust, 1.0).clamp_min(1e-6).log() - F.softplus(self.decay) * age[..., 0]
        if self.balance:
            count = torch.stack([(mask & (kind == m)).sum(-1) for m in range(3)], -1).clamp_min(1)
            bias = bias - count.gather(-1, kind).to(bias.dtype).log()
        score = (score + bias[:, None, None]).masked_fill(~mask[:, None, None], -torch.inf)
        weight = score.softmax(-1)
        self.last_weight = weight.detach()
        mixed = (self.drop(weight) @ split(self.v(key))).transpose(1, 2).reshape(n, 4, 32)
        return self.out((q + mixed).flatten(1))

    def forward(self, tokens, fresh, summary, trust, memory, interaction, times, capture, valid, derived=None):
        both, only_past = self.eligible(fresh, memory, interaction)
        both, only_past = both & valid, only_past & valid
        out = torch.where(fresh.any(-1, keepdim=True), summary, self.none)
        on = both | only_past
        if on.any():
            n = int(on.sum())
            kinds = torch.arange(3, device=fresh.device)
            key = torch.cat((tokens[on].flatten(1, 2), memory.value[on].flatten(1, 2)), 1)
            mask = torch.cat((fresh[on].repeat_interleave(2, -1), memory.seen[on].flatten(1)), 1)
            kind = torch.cat((kinds.repeat_interleave(2), kinds.repeat_interleave(SLOTS))).expand(n, -1)
            status = (torch.arange(kind.shape[1], device=fresh.device) >= 6).long().expand(n, -1)
            when = torch.cat((capture[on].repeat_interleave(2, -1), memory.capture[on].flatten(1)), 1)
            age = (times[on][:, None] - torch.where(mask, when, 0.0)).clamp_min(0)
            weight = torch.cat((trust[on].repeat_interleave(2, -1), memory.trust[on].flatten(1)), 1)
            query = torch.where(only_past[on][:, None], self.null, summary[on])
            if self.origin is None:
                b = self.attend(query, key, kind, status, age, weight, mask)
                sources = memory.seen[on].flatten(1).sum(-1) + fresh[on].any(-1) + interaction[on]
            else:
                copies = torch.cat((derived[on].repeat_interleave(2, -1), memory.derived[on].flatten(1)), 1)
                b = self.attend(query, key, kind, status, age, weight, mask, copies)
                sources = (memory.seen & ~memory.derived)[on].flatten(1).sum(-1) + (fresh & ~derived)[on].sum(-1)
            x = torch.cat((summary[on], b, fresh[on].to(b.dtype), torch.log1p(sources.to(b.dtype))[:, None]), -1)
            beta = torch.where(only_past[on][:, None], 0.0, self.mix(x).sigmoid())
            out = out.masked_scatter(on[..., None], beta * summary[on] + (1 - beta) * b)
        return self.norm(out) * valid[..., None], both


class Evidence(Fusion):
    """Everything trained in the first supervised stage: fusion, added blocks, direct life head and wear head."""

    def __init__(self, arch, gap_s=100.0):
        super().__init__(arch.fusion)
        self.arch = arch
        if arch.reference:
            self.adapters = RefAdapters()
        for i, norm in enumerate(self.pool_norm):
            tap = Tap(norm.normalized_shape)
            tap.load_state_dict(norm.state_dict())
            self.pool_norm[i] = tap
        with torch.random.fork_rng(devices=[]):  # added parts never change the initial values of the original ones
            torch.manual_seed(torch.initial_seed() % 2**31 + 1)
            self.physical = PhysicalBypass(arch.bypass) if arch.bypass != "none" else None
            self.chips = ChipNumbers() if arch.chips else None
            self.parts = Decomposition(arch.private == "split") if arch.splits else None
            self.trust = Reliability(gap_s) if arch.reliability == "source_aware" else None
            self.interaction_block = {"latest": LatestImage, "attention": HistoricalAttention, "zero": LatestImage,
                                      "repaired": lambda: HistoricalAttention(repaired=True)}.get(arch.interaction, lambda: None)()
            self.bottleneck_block = Bottleneck(arch.width) if arch.observation == "supervised" else None
            self.widen = nn.Linear(arch.extra, 64, bias=False) if arch.extra else None
            self.wear_head = WearHead(arch.width, 2 if arch.wear == "increment" else 1) if arch.wear != "none" else None

    def fit_scales(self, by_tool, units):
        super().fit_scales(by_tool, units)
        if self.arch.quality == "share":
            for scale in self.qscale:
                scale.sd.clamp_(min=SHARE_SPREAD)
        if self.physical is not None:
            self.physical.fit(by_tool, units)
        if self.chips is not None:
            self.chips.fit(by_tool, units)

    def forward(self, b, conditions=None, stream=None):
        old = None if stream is None else stream["base"]
        if conditions is not None:  # settings of padded events never reach a layer, where they could overflow
            conditions = conditions.masked_fill(~b["valid"][..., None], 0.0)
        for tap in self.pool_norm:
            tap.out = None
        if self.arch.reference:
            if stream is not None:
                raise NotImplementedError("the early-reference arm runs on whole sequences only")
            self.adapters._ref = b["ref"]
        out = super().forward(b, conditions, stream=old)
        fresh, valid = out["fresh"], b["valid"]
        blocks, state = {}, None
        if self.parts is not None:
            tokens = out["h"].new_zeros((*valid.shape, 3, 2, 64))
            for m, tap in enumerate(self.pool_norm):
                if tap.out is not None:
                    tokens[:, :, m][fresh[:, :, m]] = tap.out
            z = tokens.mean(-2)
            shared = self.parts.share(z) * fresh[..., None]
            private = self.parts.separate(z, fresh)
            trust, share = out["reliability"], out["weights"]
            if self.trust is not None:
                age = torch.where(fresh, b["times"][..., None] - b["capture"], 0.0).clamp_min(0)
                trust, share = self.trust(out["emission_quality"], out["quality_known"] & fresh[..., None], shared, fresh,
                                          b["other_root"], age)
            summary = (share[..., None] * shared).sum(-2)
            derived = written_from_present(fresh, b["other_root"])
            memory, state = recall(shared, b["capture"], trust, fresh, None if stream is None else stream["memory"], derived)
            out.update(shared=shared, private=private, trust=trust, share=share, summary=summary)
            if self.arch.interaction in ("attention", "repaired"):
                blocks["interaction"], out["eligible"] = self.interaction_block(
                    self.parts.share(tokens), fresh, summary, trust, memory, b["interaction"], b["times"], b["capture"], valid,
                    derived)
            elif self.arch.interaction == "latest":
                blocks["interaction"] = self.interaction_block(memory, b["times"])
                out["eligible"] = memory.seen[:, :, 1, 0] & valid
            elif self.arch.interaction == "zero":
                blocks["interaction"] = summary.new_zeros(summary.shape)
            elif self.arch.shares:
                blocks["shared"] = summary
        if self.physical is not None:
            blocks["physical"] = self.physical(b, self.adapters.scales["physical"])
        if self.chips is not None:
            blocks["chips"] = self.chips(b)
        if self.arch.private == "split":
            blocks["private"] = private.flatten(-2)
        if self.bottleneck_block is not None:
            blocks["observation"] = self.bottleneck_block(summary, private, fresh)
            out["observation"] = blocks["observation"]
        if self.trust is not None:
            blocks["trust"] = trust
        out["extra"] = torch.cat(list(blocks.values()), -1) if blocks else None
        out["blocks"] = blocks
        if self.widen is not None:
            x = torch.cat((out["readout_history"], self.regime.expand(*valid.shape, -1)), -1)
            hidden = self.direct[2](F.gelu(self.direct[0](x) + self.widen(out["extra"])))
            out["direct"] = self.direct[3](hidden)
        if self.arch.location == "baseline":  # the head predicts the change relative to the age-only forecast
            out["direct"] = out["direct"] + F.pad(b["location"][..., None].to(out["direct"].dtype), (0, 1))
        out["stream"] = dict(base=out["stream"], memory=state)
        for tap in self.pool_norm:
            tap.out = None
        return out

    def wear_inputs(self, out):
        """History or interaction summary, and the descriptor block, for the wear head."""
        h = out["blocks"].get("interaction", out["chi_post"])
        p = out["blocks"].get("physical", h.new_zeros((*h.shape[:-1], 16)))
        return h, p
