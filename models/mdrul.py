"""The complete model: evidence, one CT-HMM, experts, wear and health class. No outcome enters a forward call.

With the default `Architecture()` it computes exactly what WP06's `Integrated` computes for arm A1 (tests/test_model.py).
"""
from dataclasses import dataclass, field

import torch
from torch import nn

import data.source  # noqa: F401
from wp03.model import CoreConfig, FactorialHMM, Packet
from wp06.model import quantiles

from data.batch import last_event, pack
from models.observation import project, standardize
from models.prognostics import Experts, moments
from models.state_mapping import StateToLabel, entropy

QUANTILES = (0.05, 0.1, 0.5, 0.95)


@dataclass(frozen=True)
class State:
    """Everything one tool carries between events. Never stored in the model."""
    tool: str
    references: tuple = ()     # packets of operations 1-4 that hold force, for the early reference
    events: frozenset = frozenset()
    time: float = 0.0
    evidence: dict | None = None
    posterior: torch.Tensor | None = None
    forecasts: dict = field(default_factory=dict)  # issued once per query and never changed


class MDRUL(nn.Module):
    def __init__(self, arch, evidence, observation_map, life_s):
        super().__init__()
        self.arch, self.map, self.evidence = arch, observation_map, evidence
        self.hmm = FactorialHMM(CoreConfig(regimes=arch.regimes, observations=arch.width), life_s)
        self.experts = Experts(arch, arch.extra)
        self.labels = StateToLabel() if arch.classes else None

    def train(self, mode=True, evidence=False):
        """The evidence part stays in evaluation mode unless it is being fine-tuned (stage S7b)."""
        super().train(mode)
        self.evidence.train(mode and evidence)
        return self

    def observe(self, out):
        if self.arch.observation == "pca":
            return project(self.map, out["h"], out["active"])
        return standardize(self.map, out["observation"], out["active"])

    def encode(self, b, stream=None, previous_time=0.0, grad=False):
        with torch.set_grad_enabled(grad and torch.is_grad_enabled()):
            blank = ~b["valid"][..., None]
            c = b["c_event"].float().masked_fill(blank, 0.0)
            out = self.evidence(b, c, stream=stream)
            packet = Packet(out["chi_pre"], c, out["status_context"], out["emission_quality"], out["quality_known"],
                            out["emission_age_s"], out["seen"], out["seen"], out["fresh"], b["object_count"])
            start = torch.full_like(b["times"][:, :1], previous_time)
            z = self.observe(out).masked_fill(blank, 0.0)
            return dict(z=z, packet=packet, interval=b["c_interval"].masked_fill(blank, 0.0), dt=torch.diff(b["times"], prepend=start).masked_fill(blank[..., 0], 0.0),
                        valid=b["valid"], times=b["times"], evidence=out,
                        location=b.get("location") if self.arch.location == "baseline" else None)

    def predict(self, e, prior=None, detached=False):
        """detached=True filters on a detached observation and context: the density term may not move the encoder."""
        packet, z = e["packet"], e["z"]
        if detached:
            packet, z = Packet(*(v.detach() for v in vars(packet).values())), z.detach()
        filtered, stages, regimes, regularizer = self.hmm(z, packet, e["interval"], e["dt"], e["valid"], prior=prior)
        generator = self.hmm.generator(packet.conditions)
        core = dict(filtered=filtered, q=generator, regularizer=regularizer)
        if detached:
            return core
        ev = e["evidence"]
        extra = ev["extra"]
        history, physical = self.evidence.wear_inputs(ev)
        compact = None
        if self.arch.readout == "compact":
            clock = torch.log1p(torch.stack((e["times"], e["dt"]), -1) / 100)
            compact = torch.cat((z, history.double(), physical.double(), packet.conditions.double(), stages,
                                 entropy(stages)[..., None], clock), -1)
        mu, sigma = self.experts(ev["readout_history"], self.hmm.o_embed.weight, extra, compact, stages, e["location"])
        gamma = filtered.log_gamma.exp()
        mean, within, between = moments(gamma, mu, sigma)
        t = generator[..., :-1, :-1]
        steps = torch.linalg.solve(-t, torch.ones_like(mu)[..., None]).squeeze(-1)
        core.update(gamma=gamma, D=stages, O=regimes, mu=mu, sd=sigma, mean=mean, within=within, between=between,
                    passage_mean=100 * (gamma * steps).sum(-1), evidence=ev)
        if self.evidence.wear_head is not None:
            core["wear"] = self.evidence.wear_head(history, physical, z, stages)
        if self.labels is not None:
            core["used"] = self.labels(stages)
        return core

    def forward(self, b):
        return self.predict(self.encode(b))

    @torch.no_grad()
    def step(self, state, packet, assets, condition, location=None):
        """Process one event. Returns the new state; a query adds its forecast to `state.forecasts`."""
        if packet.event in state.events or packet.time < state.time:
            raise ValueError(f"event {packet.event} repeats or goes back in time")
        b = last_event(pack([(*state.references, packet)], assets))
        b["c_event"] = b["c_interval"] = condition[None, None]
        if location is not None:
            b["location"] = torch.tensor([[location]], dtype=torch.float64)
        e = self.encode(b, state.evidence, state.time)
        out = self.predict(e, state.posterior)
        early = (packet,) if "F" in packet.readings and packet.op <= 4 else ()
        forecasts = state.forecasts
        if packet.query:
            one = {k: v[0, -1] for k, v in out.items() if torch.is_tensor(v) and v.ndim >= 2}
            one["quantiles"] = quantiles(out["filtered"].log_gamma[0, -1], one["mu"], one["sd"], QUANTILES)
            forecasts = {**forecasts, packet.event: one}
        return State(state.tool, state.references + early, state.events | {packet.event}, packet.time,
                     e["evidence"]["stream"], out["gamma"][:, -1], forecasts)
