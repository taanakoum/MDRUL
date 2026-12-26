"""The audited V2.1 network as it is used inside V3. Its computations are unchanged; three things around them are added: a spreading adapter
is told which releases and tokens exist, recorded cutting conditions answer wherever V2.1 asks for them (V2.1 has no place for them and
always answers "unknown"), and one of the four queries can be silenced for a control."""
import contextlib

import torch

from v21.models.factors import OperatingContext
from v21.models.network import CUT, Network, put
from v21.models.root_attention import ROLES, RootAttention
from v3.adapters.stochastic import StochasticFactors

LEAST_SD = 0.02  # settings that hardly vary between the fit tools tell nothing and stay unknown (as in v21.matwi)


class Told(OperatingContext):
    """While `now` = (values, known) is set, it answers for "unknown"."""
    now = None

    def measured(self, values, known):
        if self.now is not None:
            if self.now[0].shape != values.shape:
                raise ValueError(f"settings of {tuple(self.now[0].shape)} rows for {tuple(values.shape)}")
            values, known = self.now[0].to(values.dtype), self.now[1]
        return super().measured(values, known)


class ThreeQueries(RootAttention):
    """The audited attention with one of its four queries silent."""
    silent = None

    def attend(self, role, q, *rest):
        out, some, share = super().attend(role, q, *rest)
        return (out * 0, some & False, share * 0) if role == self.silent else (out, some, share)


class Reference(Network):
    def __init__(self, design, facts, dropped=""):
        super().__init__(design, facts)
        self.operating.__class__ = Told
        self.there = None
        if dropped:
            self.attention.__class__, self.attention.silent = ThreeQueries, ROLES.index(dropped)

    # ---- which tokens exist ------------------------------------------------------------------------------------------
    def tokens(self, b, hide=None):
        out = super().tokens(b, hide)
        self.there = out[1]
        return out

    def words(self, x, mask):
        out = super().words(x, mask)
        self.there = out[1]
        return out

    def split(self, m, z, pooled, on):
        if isinstance(self.factors, StochasticFactors) and self.there is not None:
            there = self.there[..., CUT[m]: CUT[m + 1]] if self.there.shape[-1] == CUT[3] else self.there
            self.factors.valid = on, there if there.shape[:-1] == on.shape else put((there.shape[-1],), on, there)
        try:
            return super().split(m, z, pooled, on)
        finally:
            if isinstance(self.factors, StochasticFactors):
                self.factors.valid = None

    # ---- recorded cutting conditions -----------------------------------------------------------------------------------
    def governed(self, regime):
        """Settings [..., 3] in units of the fit tools, zero where unknown, and which are known. Without the design's `controls` nothing
        is known, whatever the stream carries."""
        if self.design.controls != "regime":
            return torch.zeros_like(regime), torch.zeros(regime.shape, dtype=torch.bool)
        known = regime.isfinite() & (self.regime_sd > LEAST_SD)
        return torch.where(known, (regime.nan_to_num(0.0) - self.regime_mean) / self.regime_sd, 0.0), known

    @contextlib.contextmanager
    def told(self, values, known):
        self.operating.now = values, known
        try:
            yield
        finally:
            self.operating.now = None
