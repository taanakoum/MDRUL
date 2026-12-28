"""How V3 is trained: stages, ceilings, loss weights and teachers (V3 handbook 10). Every number is a registered starting value."""
from dataclasses import dataclass

from v21.training.pretrain import Plan

SEQUENCE = ("P3", "P4", "P5a", "P5b.0", "P5b.1", "P5c", "P6a", "P6b", "P7a", "P7b", "P7c", "P8a", "P8b", "P8c", "P9a", "P9b", "P9c")  # P3: P1 to P3
CEILING = {"P1": 50, "P2": 40, "P3": 30, "P4": 50, "P5a": 40, "P5b.0": 60, "P5b.1": 40, "P5c": 25, "P6a": 35, "P6b": 50, "P7a": 50, "P7b": 60, "P7c": 25,
           "P8a": 25, "P8b": 25, "P8c": 20, "P9a": 15, "P9b": 15, "P9c": 25}
# fixed lengths of a teacher's stages: it may not choose them by looking at the tool it is meant to judge
TEACHER = {"P1": 12, "P2": 10, "P3": 8, "P4": 15, "P5a": 15, "P5b.0": 20, "P5b.1": 12, "P5c": 8, "P6a": 12, "P6b": 15, "P7a": 15, "P7b": 20, "P7c": 8,
           "P8a": 8, "P8b": 6, "P8c": 5, "P9a": 5, "P9b": 5, "P9c": 8}


@dataclass(frozen=True)
class Weights:
    """L4, L6, L_new and L_joint."""
    progression: float = 0.3
    integrity: float = 0.1
    robust: float = 0.05
    diversity: float = 0.01
    unimodal: float = 0.1
    factors: float = 0.05
    innovation_first: float = 0.1  # in P4 and P8c
    neural: float = 0.5            # L_N beside L_mix
    risk: float = 0.2
    moments: float = 0.1
    routing: float = 0.01          # KL of the expert weights from the posterior
    classes: float = 0.1
    sequence: float = 0.1
    state_wear: float = 0.05
    order: float = 0.01
    path: float = 0.1
    innovation: float = 0.05       # in P9
    divergence: float = 0.001
    revision: float = 0.0          # 0.1: the eligible zero-gap term of L_rev (registered arm)
    agreement: float = 0.0         # 0.01: in P8b, towards the risk that simulated wear gives (registered arm, handbook 8.10)


@dataclass(frozen=True)
class How:
    pretrain: Plan = Plan()
    encoder: str = "E1"               # E0, E1, E2
    ranks: str = "default"            # default 8/8/4, high 16/8/8
    mix: bool = True                  # learned mixture of four depths, or the last one
    adapted: tuple = ("force", "image")  # families whose blocks learn; text has no independent material here
    extras: tuple = ("cross", "joint", "divergence")
    learned_gap: bool = False
    diagonal: bool = False            # the future forecast without correlations
    weights: Weights = Weights()
    stages: tuple = SEQUENCE
    ceilings: tuple = ()              # (stage, epochs) pairs that replace the table above: smoke tests and fixed budgets
    altered: bool = True
    refresh: int = 5                  # epochs between two readings of the memories that P5b.1 and P5c hold fixed
    trajectory: str = "full"          # deterministic, diffusion, jumps, full, none; ar and flow: a sampler that learns from paths of full
    paths: int = 64
    locations: bool = True            # observed-location supervision of the wear paths
    structural_paths: int = 1024      # simulated lives behind every forecast of branch S
    agree_at: tuple = (100.0, 300.0, 600.0)   # horizons of the agreement term, those where the simulated risk is better than age alone (v3.evaluation.disagreement)
    teacher_router: str = "recursive"  # recursive: the router inside a teacher has teachers of its own; uniform: equal weights there
    combine: str = "sum"              # sum, gradnorm, project
    select: str = "nll"
    value_inputs: str = "teacher"     # teacher: what the excluded network itself saw; student: this network's own numbers
    frozen: tuple = ()                # parts that keep their start in every stage: what does training them add?
    clip: bool = True                 # training targets of usefulness cut at the 1st and 99th percentile of the fit rows

    def ceiling(self, stage):
        return dict(self.ceilings).get(stage, CEILING[stage])
