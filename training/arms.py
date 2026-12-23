"""Experiment arms from configs/experiments.yaml: each names its parent and states its one change."""
from dataclasses import dataclass, field

import yaml

from data.release import ROOT
from models.fusion import Architecture

WEIGHTS = dict(wear=0.0, classes=0.0, redundancy=0.0, rank=0.0, confidence=0.0, clock=0.0, rising=0.0, optimism=0.0,
               risk=0.0)
STAGES = ("fusion", "hmm", "expert", "joint")


@dataclass(frozen=True)
class Arm:
    name: str
    parent: str | None
    change: str
    architecture: Architecture = Architecture()
    weights: dict = field(default_factory=dict)
    stages: tuple = STAGES       # "tune" in place of "joint" also trains the evidence part (S7b)
    joint_hmm_rate: float = 1e-3  # WP09's value; the guide proposes 1e-4
    damaged: bool = False        # corrupted recordings and photos in training
    text: str = "log"            # log, words, force, none, shuffled
    condition_dropout: float = 0.0  # WP09's A1c, for datasets with real operating settings
    endpoint: str = "released"   # released, inspection
    pretrain: tuple = ()         # stages of training/pretrain.py; needs the owner's approval

    def __post_init__(self):
        unknown = set(self.weights) - set(WEIGHTS)
        if unknown or not set(self.stages) <= {*STAGES, "tune"}:
            raise ValueError(f"{self.name}: unknown weights or stages {sorted(unknown)} {self.stages}")
        if self.w("wear") > 0 and self.architecture.wear == "none":
            raise ValueError(f"{self.name}: a wear loss needs a wear head")

    def w(self, name):
        return self.weights.get(name, WEIGHTS[name])


def waves(path=None):
    """{name: wave, approval} of every registered arm."""
    raw = yaml.safe_load((path or ROOT / "configs/experiments.yaml").read_text(encoding="utf8"))["arms"]
    return {n: dict(wave=r["wave"], approval=r.get("approval", False)) for n, r in raw.items()}


def load(path=None):
    """{name: Arm}. A child inherits everything from its parent and overrides what it lists."""
    raw = yaml.safe_load((path or ROOT / "configs/experiments.yaml").read_text(encoding="utf8"))["arms"]
    done = {}

    def build(name):
        if name in done:
            return done[name]
        r = {k: v for k, v in raw[name].items() if k not in ("wave", "approval")}
        parent = r.pop("parent")
        base = build(parent) if parent in raw else Arm(name, parent, "")
        arch = {**vars(base.architecture), **r.pop("architecture", {})}
        weights = {**base.weights, **r.pop("weights", {})}
        kept = {k: getattr(base, k) for k in ("stages", "joint_hmm_rate", "damaged", "text", "condition_dropout", "endpoint", "pretrain")}
        r = {k: tuple(v) if isinstance(v, list) else v for k, v in r.items()}
        done[name] = Arm(name, parent, r.pop("change"), Architecture(**arch), weights, **{**kept, **r})
        return done[name]
    for name in raw:
        build(name)
    return done
