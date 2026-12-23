"""What a fit receives. Inputs and labels are separate objects; labels cover the outer-training tools only."""
from dataclasses import dataclass, field

from data import endpoints


@dataclass(frozen=True)
class Cohort:
    """Inputs of every tool of one outer fold."""
    dataset: str
    fold: dict      # train, test, inner
    series: dict    # {tool: WP02 Series}
    events: dict    # {tool: WP05 events}
    damaged: dict = field(default_factory=dict)  # {(family, level): {tool: {event key: damaged event}}}

    def context(self, u):
        return self.series[u].context


@dataclass(frozen=True)
class Labels:
    """Outcomes of a named set of tools."""
    tails: dict     # {tool: (kind, exact, lower, upper)}
    eligible: dict  # {event: remaining life} of released forecasts
    wear: dict = field(default_factory=dict)     # {event: um}
    classes: dict = field(default_factory=dict)  # {event: 0 sharp, 1 used}

    def only(self, tools, events):
        ids = {e.key for u in tools for e in events[u]}
        return Labels({u: self.tails[u] for u in tools}, *({k: v for k, v in d.items() if k in ids}
                                                           for d in (self.eligible, self.wear, self.classes)))


def labels(dataset, cohort, tools, events, version="released"):
    """Reads outcomes of `tools`. Log the look in docs/EXPOSURE.md."""
    ids = [e.key for u in tools for e in events[u]]
    wear = endpoints.wear(tools) if dataset == "nonastreda" else {}
    return Labels(endpoints.tails(dataset, cohort, tools, version), endpoints.valid_queries(dataset, cohort, ids),
                  {e: w for v in wear.values() for e, w in v.items() if e in set(ids)})
