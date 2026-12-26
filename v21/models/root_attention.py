"""Three scores per source, then four attention roles under a fixed budget per physical source (handbook 6.1 to 6.7, 6.10).

The budget decides how much weight a source gets; attention only decides where inside that source to look. Copies of a
report, or more stored photos, therefore cannot add weight."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from v21.models.factors import FORCE_SLOT, TOKENS, start
from v21.models.phase_generator import inverse_softplus

EPS = 1e-6
ROLES = ("shared", "complementary", "change", "conflict")


def family_nets(width, hidden, out=1):
    return nn.ModuleList(nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, out)) for _ in range(3))


def apply_family(nets, x):
    """x [..., 3, width] with one network per family."""
    return torch.stack([net(x[..., m, :]) for m, net in enumerate(nets)], -2)


class Gates(nn.Module):
    """Integrity r (is the recording sound?), content score u_fast, and predicted usefulness u_value in nats."""

    def __init__(self, typical_gap_s):
        super().__init__()
        self.integrity, self.fast, self.value = family_nets(24, 24), family_nets(52, 16), family_nets(28, 16)
        self.age = nn.Parameter(torch.full((3,), float(inverse_softplus(typical_gap_s / 100)), dtype=torch.float32))
        self.register_buffer("quality_mean", torch.zeros(3, 5))
        self.register_buffer("quality_sd", torch.ones(3, 5))
        self.register_buffer("value_scale", torch.ones(()))
        start(self)

    @torch.no_grad()
    def fit_quality(self, by_tool, floor=0.1):
        """Shares keep a spread of at least 0.1 (D-027), so a fault cannot enter as thousands of standard deviations."""
        for m in range(3):
            for j in range(5):
                rows = [q[:, m, j][q[:, m, j].isfinite()] for q in by_tool]
                rows = [r for r in rows if len(r)]
                if rows:
                    mean = torch.stack([r.mean() for r in rows]).mean()
                    self.quality_mean[m, j] = mean
                    self.quality_sd[m, j] = torch.stack([(r - mean).square().mean() for r in rows]).mean().sqrt().clamp_min(floor)

    def quality(self, q):
        known = q.isfinite()
        return torch.where(known, (torch.where(known, q, 0.0) - self.quality_mean) / self.quality_sd, 0.0), known.to(q.dtype)

    def freshness(self, age_s):
        """log of exp(-age / scale), per family."""
        return -(age_s / 100).to(self.age.dtype) / (F.softplus(self.age) + EPS)

    def state_columns(self):
        """First-layer columns that read the prior state; they start at zero when the filter is first available."""
        return [(net[0].weight, slice(15, 19)) for net in self.integrity] + [(net[0].weight, slice(32, 36)) for net in self.fast]


def masked_softmax(score, mask, dim=-1):
    """Zero where the mask is empty."""
    some = mask.any(dim, keepdim=True)
    w = torch.softmax(torch.where(some, score.masked_fill(~mask, -torch.inf), 0.0), dim)
    return torch.where(mask, w, 0.0)


class AgeCode(nn.Module):
    """Bias per head from cutting-time age, wall-clock age and whether the latter is known. "time2vec" adds sinusoids."""

    def __init__(self, kind="log", heads=4):
        super().__init__()
        self.kind = kind
        if kind == "time2vec":
            self.a, self.b = nn.Parameter(torch.randn(2, 8) * 0.5), nn.Parameter(torch.zeros(2, 8))
        self.out = nn.Linear(17 if kind == "time2vec" else 3, heads, bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self, age_s, wall_s=None):
        x = torch.log1p(age_s.clamp_min(0) / 100).float()
        w = torch.zeros_like(x) if wall_s is None else torch.log1p(wall_s.clamp_min(0) / 100).float()
        known = torch.zeros_like(x) if wall_s is None else torch.ones_like(x)
        if self.kind == "time2vec":
            y = torch.stack((x, w), -1)[..., None] * self.a + self.b
            y = torch.cat((y[..., :1], y[..., 1:].sin()), -1)
            y = torch.cat((y[..., 0, :], y[..., 1, :] * known[..., None]), -1)
            return self.out(torch.cat((y, known[..., None]), -1))
        return self.out(torch.stack((x, w, known), -1))


class RootAttention(nn.Module):
    """kind: "roles" (each query has its own evidence), "free" (four queries over the shared evidence), "latest" (no
    stored captures), "uniform" (equal weights inside a source), "zero" (branch off), "same_block" (last photo of the same block)."""

    def __init__(self, kind="roles", queries=4, time_code="log", dropout=0.1, mixer_start=0.0):
        super().__init__()
        if kind not in ("roles", "free", "latest", "uniform", "zero", "same_block"):
            raise ValueError(f"unknown attention {kind}")
        self.kind, self.n = kind, queries
        self.query = nn.Parameter(torch.zeros(4, 32))
        self.from_gate = nn.Linear(32, 32, bias=False)
        self.lift = nn.Linear(16, 32, bias=False)      # private parts to key width
        self.key = nn.ModuleList(nn.Linear(32, 32, bias=False) for _ in ROLES)
        self.val = nn.ModuleList(nn.Linear(32, 32, bias=False) for _ in ROLES)
        self.family, self.status = nn.Embedding(3, 32), nn.Embedding(3, 32)  # status: new, still the latest, stored
        self.derived = nn.Embedding(2, 32)                                   # measured, or written about a measurement
        self.age = AgeCode(time_code)
        self.out = nn.Linear(128, 32)
        self.direct = nn.Linear(32, 32, bias=False)    # only for "same_block"
        self.mixer = nn.Sequential(nn.Linear(68, 16), nn.GELU(), nn.Linear(16, 1))
        self.empty = nn.Parameter(torch.zeros(32))
        self.drop = nn.Dropout(dropout)
        start(self)
        nn.init.normal_(self.query, std=0.02)
        nn.init.zeros_(self.mixer[-1].weight)
        nn.init.constant_(self.mixer[-1].bias, mixer_start)
        row = torch.cat([torch.full((t,), m) for m, t in enumerate(TOKENS)])
        root = row.clone()
        root[TOKENS[0] + TOKENS[1] + FORCE_SLOT] = 0  # the force clause belongs to the force recording
        self.register_buffer("row_family", row)
        self.register_buffer("row_root", root)
        self.register_buffer("row_derived", (row == 2).long())

    def attend(self, role, q, content, root, mask, bias, root_weight):
        """q [N, 32]; content [N, K, 32]; root [K]; mask [N, K]; bias [N, K, 4 heads]; root_weight [N, 3]. Softmax inside
        each source, then the fixed source weights, renormalized over the sources that have something to show here."""
        k = self.key[role](content).unflatten(-1, (4, 8))
        v = self.val[role](content).unflatten(-1, (4, 8))
        score = torch.einsum("nhd,nkhd->nkh", q.unflatten(-1, (4, 8)), k) / math.sqrt(8) + bias
        if self.kind == "uniform":
            score = score * 0
        out, used, share = 0.0, 0.0, []
        for r in range(3):
            on = mask & (root == r)
            a = masked_softmax(score, on[..., None].expand_as(score), -2)
            w = root_weight[:, r] * on.any(-1)
            out = out + w[:, None, None] * torch.einsum("nkh,nkhd->nhd", self.drop(a), v)
            used = used + w
            share.append(a * w[:, None, None])
        some = used > 0
        scale = torch.where(some, 1 / used.clamp_min(1e-9), 0.0)
        return out.flatten(-2) * scale[:, None], some, sum(share) * scale[:, None, None]

    def forward(self, h_gate, rows, root_weight, trust, n_sources, keep_weights=False):
        """rows: dict of evidence for N forecasts, see Network.evidence. Returns h_read, role outputs, mixer and masks."""
        q = self.query + self.from_gate(h_gate)[:, None]
        tag = lambda family, status, derived: self.family(family) + self.status(status) + self.derived(derived)  # noqa: E731
        logr = torch.log(trust.detach().clamp_min(EPS))
        n = len(h_gate)
        # tokens of the latest capture of each source, then stored summaries (two recent ones and one of the same block)
        fam = torch.arange(3).repeat_interleave(rows["old_mask"].shape[-1])
        zeros = torch.zeros_like(fam)
        root = torch.cat((self.row_root, fam))
        use_old = rows["old_mask"].flatten(1) & (self.kind != "latest")
        mask = torch.cat((rows["token_mask"], use_old), 1)
        status = torch.where(rows["is_new"][:, self.row_family], 0, 1)
        tags = torch.cat((self.family(self.row_family) + self.status(status) + self.derived(self.row_derived),
                          tag(fam, zeros + 2, (fam == 2).long()).expand(n, -1, -1)), 1)
        bias = torch.cat((self.age(rows["age"])[:, self.row_family] + logr[:, self.row_family, None],
                          self.age(rows["old_age"]).flatten(1, 2) + torch.log(rows["old_trust"].flatten(1).clamp_min(EPS))[..., None]), 1)
        shared = torch.cat((rows["shared_tokens"], rows["old_shared"].flatten(1, 2)), 1) + tags
        roles = []
        if self.kind == "zero":
            outs = [(h_gate.new_zeros(n, 32), torch.zeros(n, dtype=torch.bool), None)] * 4
        else:
            roles.append((0, shared, root, mask, bias))
            if self.kind == "free":
                roles += [(p, shared, root, mask, bias) for p in (1, 2, 3)]
            else:
                private = self.lift(torch.cat((rows["private_tokens"], rows["old_private"].flatten(1, 2)), 1)) + tags
                roles.append((1, private, root, mask, bias))
                # change since the previous capture, and since the last one of the same block
                diff = rows["shared"][:, :, None] - rows["old_shared"][:, :, [0, 2]]
                f2 = torch.arange(3).repeat_interleave(2)
                step = rows["age"][:, :, None] * 0 + (rows["old_age"][:, :, [0, 2]] - rows["age"][:, :, None])
                roles.append((2, diff.flatten(1, 2) + tag(f2, f2 * 0, (f2 == 2).long()), f2,
                              (rows["old_mask"][:, :, [0, 2]] & rows["available"][:, :, None]).flatten(1) & (self.kind != "latest"),
                              self.age(step).flatten(1, 2) + logr[:, f2, None]))
                f1 = torch.arange(3)
                other = rows["available"][:, None] & ~torch.eye(3, dtype=torch.bool)
                mean = (other[..., None] * rows["shared"][:, None]).sum(2) / other.sum(2).clamp_min(1)[..., None]
                roles.append((3, rows["shared"] - mean + tag(f1, f1 * 0, (f1 == 2).long()), f1, rows["available"] & other.any(2),
                              self.age(rows["age"]) + logr[..., None]))
            outs = [self.attend(p, q[:, p], c, r, m, b, root_weight) for p, c, r, m, b in roles]
        o = torch.stack([x[0] if p < self.n else x[0] * 0 for p, x in enumerate(outs)], 1)
        on = torch.stack([x[1] for x in outs], 1) & (torch.arange(4) < self.n)
        h_b = self.out(o.flatten(1))
        if self.kind == "same_block":  # a plain control: one residual step from the last photo of the same block
            h_b = h_gate + self.direct(rows["old_shared"][:, 1, 2] * rows["old_mask"][:, 1, 2, None])
        beta = torch.sigmoid(self.mixer(torch.cat((h_gate, h_b, rows["available"].float(), n_sources[:, None].float()), -1)))[:, 0]
        captures = rows["available"].sum(1) + use_old.sum(1)
        beta = torch.where(on.any(1) & (captures > 1), beta, 1.0)
        h = beta[:, None] * h_gate + (1 - beta[:, None]) * h_b
        some = rows["available"].any(1)
        h = torch.where(some[:, None], h, self.empty)
        return dict(h=h, roles=o, role_on=on, current_share=torch.where(some, beta, 0.0),
                    attention=[x[2] for x in outs] if keep_weights else None)


def diversity(roles, on):
    """Mean squared cosine between the outputs of different roles, over pairs that both saw something."""
    x = F.normalize(roles, dim=-1, eps=1e-6)
    gram = (x @ x.transpose(1, 2)).square()
    pair = (on[:, None] & on[:, :, None]) & torch.triu(torch.ones(4, 4, dtype=torch.bool), 1)
    return torch.where(pair, gram, 0.0).sum() / pair.sum().clamp_min(1)
