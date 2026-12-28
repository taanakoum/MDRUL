"""The V2.1 network with measured cutting conditions (handbook 4.2, 7.2; V21-D3). The release of the main dataset records none, so there
the entry is always "unknown". MATWI gives speed, feed and depth for 16 of 17 tools: they enter the context of the gates, the
wear memory and the rates of the state model, each with its known flag."""
import contextlib
from unittest import mock

import data.source  # noqa: F401
import numpy as np
import torch

from v21.models.factors import OperatingContext
from v21.models.network import Network
from v21.training import stages, store, usefulness


class Known(OperatingContext):
    """While `now` is set, `measured` answers for the settings of the current batch instead of "unknown"."""

    now = None

    def measured(self, values, known):
        if self.now is not None:
            v, k = self.now
            shape = (len(v), *[1] * (values.ndim - 2), 3)
            values, known = v.view(shape).expand(values.shape), k.view(shape).expand(known.shape)
        return super().measured(values, known)


class Settled(Network):
    """With controls="none" it is the ordinary network."""

    def __init__(self, design, facts):
        super().__init__(design, facts)
        self.current = None
        if design.controls == "regime":
            with torch.random.fork_rng(devices=[]):
                own = Known()
            own.load_state_dict(self.operating.state_dict())
            self.operating = own

    def remember(self, b):
        if self.design.controls == "regime":
            v = b["regime"][:, 0]  # constant over a tool's life; the first event is never padding
            if not torch.equal(b["regime"][:, 0].nan_to_num(-1e9)[:, None].expand_as(b["regime"])[b["valid"]], b["regime"].nan_to_num(-1e9)[b["valid"]]):
                raise ValueError("the settings of a tool may not change along its life")
            known = v.isfinite() & (self.regime_sd > 0.02)
            self.current = ((v - self.regime_mean) / self.regime_sd).nan_to_num(0.0).float(), known

    def index(self, b):
        self.remember(b)
        return super().index(b)

    def branch(self, b, *a, **k):
        self.remember(b)
        return super().branch(b, *a, **k)

    def score(self, e, time, idx, prior, value=None):
        if self.design.controls != "regime":
            return super().score(e, time, idx, prior, value)
        if self.current is None or len(self.current[0]) != len(time):
            raise ValueError("the settings of this batch are not known")
        self.operating.now = self.current
        try:
            return super().score(e, time, idx, prior, value)
        finally:
            self.operating.now = None


def started(build):
    """`stages.build` finds the forecasts of a tool by the first letters of their names, which are T02 for the tool Set02, and then starts at
    half of the fitted lifetime. Here the network starts at the typical remaining life of the fit tools, as on the main dataset."""
    def made(role, design, seed):
        net = build(role, design, seed)
        y = [np.log([v / 100 for v in role.anchors.targets(u).values() if v > 0]) for u in role.fit]
        if any(len(v) for v in y):
            with torch.no_grad():
                net.start_life = float(np.mean([v.mean() for v in y if len(v)]))
                net.provisional.start.fill_(net.start_life), net.experts.start.fill_(net.start_life)
        return net
    return made


@contextlib.contextmanager
def used(sha):
    """Inside, courses and their teachers are built with this network and these replays, and their results are filed under `sha`."""
    from v21.matwi.roles import Cutting

    with mock.patch.object(stages, "Network", Settled), mock.patch.object(usefulness, "Replays", Cutting), mock.patch.object(store, "code", lambda: sha), \
            mock.patch.object(stages, "build", started(stages.build)):
        yield
