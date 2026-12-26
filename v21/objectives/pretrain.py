"""Losses of the pretraining stages P1 to P3 (handbook 5.1 to 5.8). Everything here except the network itself is temporary.

Arrays are padded per tool: [U, n, ...] with a mask. A mean is taken within a row, then over a tool's rows, then over tools."""
import torch
from torch import nn
from torch.nn import functional as F

from models.physical import supported
from objectives import vicreg
from objectives.masked_features import hide, revealing
from v21.models.factors import start
from v21.objectives.supervised import huber, reduce

TAU = 0.1        # frozen in the first registered comparison (handbook 10.4)
HORIZONS = (1, 2, 4)
FEWEST_PHOTOS = 4
# kinds of force descriptors: (positions among the 8 per axis, positions among the 12 joint ones)
KINDS = dict(level=((0, 1, 2, 3), (3, 4, 5)), shape=((4, 5, 6), ()), spectrum=((7,), (6, 7, 8, 9, 10, 11)), coupling=((), (0, 1, 2)))


def mean(value, keep):
    """[U, n] -> scalar: rows, then tools with support. None without any."""
    return reduce(value, keep, torch.ones(len(value), dtype=value.dtype))


def small(layer):
    """The first guess of a decoder is the training mean (zero after scaling), not noise worse than it."""
    nn.init.normal_(layer.weight, std=1e-3)
    nn.init.zeros_(layer.bias)
    return layer


def kind_mask(kind):
    """[60] descriptors of one kind (absolute and relative halves), and the tokens built from them [16]."""
    axis, joint = KINDS[kind]
    one = torch.zeros(16, dtype=torch.bool)
    for j in axis:
        one[j] = one[j + 8] = True
    other = torch.zeros(12, dtype=torch.bool)
    other[list(joint)] = True
    tokens = torch.zeros(16, dtype=torch.bool)
    tokens[12:15], tokens[15] = bool(axis), bool(joint)
    return torch.cat((one.repeat(3), other)), tokens


# ---- P1 ------------------------------------------------------------------------------------------------------------
class Decoders(nn.Module):
    """P1's temporary heads. The kind decoder reads the 32-wide shared part, which P2 then inherits (handbook 10.4)."""
    rate = 3e-4

    def __init__(self):
        super().__init__()
        self.tokens, self.descriptors = small(nn.Linear(64, 256)), small(nn.Linear(64, 60))
        self.kind = nn.Sequential(start(nn.Linear(32, 64)), nn.GELU(), small(nn.Linear(64, 60)))
        self.photo = start(nn.Linear(64, 32))


def force(net, x, gone=None, tokens=None):
    """Tokens and pooled vector of force recordings x [N, ...] with descriptors `gone` [N, 60] removed and tokens hidden."""
    known = x["physical"].isfinite()
    if gone is not None:
        known = known & ~gone
    t, on = net.adapters.force(x["force_x"], x["force_mask"], x["physical"].nan_to_num(0.0), known, x["reference"], x["axes"], tokens)
    return t, on, net.adapters.pooled(0, t, on)


def rowwise(value, keep):
    """Mean over the last dimension where `keep`, and which rows had any."""
    n = keep.sum(-1)
    return torch.where(keep, value, 0.0).sum(-1) / n.clamp_min(1), n > 0


def masked(net, heads, x, generator):
    """L_F for force recordings x [N, ...]: rebuild hidden tokens, and the descriptors that would have given them away.
    Returns per-row losses, their masks, and the same losses of a training-mean guess."""
    valid = x["force_mask"] & x["axes"][..., None]
    hidden = hide(valid, generator)
    some, gone = hidden.flatten(1).any(-1), revealing(hidden)
    t, _, pooled = force(net, x, gone, torch.cat((hidden.flatten(1), torch.zeros(len(hidden), 4, dtype=torch.bool)), -1))
    s = net.adapters.scales
    target = s["force"](x["force_x"], valid[..., None]).detach().flatten(1, 2)
    token = huber(heads.tokens(t[:, :12]) - target).mean(-1)
    known = x["physical"].isfinite() & supported(x["axes"]) & s["physical"].known
    phi = s["physical"](x["physical"].nan_to_num(0.0), known).detach()
    rest = huber(heads.descriptors(pooled) - phi)
    want = gone & known & some[:, None]
    a, a_on = rowwise(token, hidden.flatten(1))
    p, p_on = rowwise(rest, want)
    blind = rowwise(huber(target).mean(-1), hidden.flatten(1))[0], rowwise(huber(phi), want)[0]
    return a, a_on, p, p_on, blind


def kinds(net, heads, x, generator):
    """L_phys: another draw hides one kind of descriptor with every token built from it; the shared part must supply it."""
    names = list(KINDS)
    draw = [kind_mask(names[i]) for i in torch.randint(0, len(names), (len(x["axes"]),), generator=generator).tolist()]
    gone, tokens = torch.stack([d[0] for d in draw]), torch.stack([d[1] for d in draw])
    s = net.adapters.scales["physical"]
    known = x["physical"].isfinite() & supported(x["axes"]) & s.known
    phi = s(x["physical"].nan_to_num(0.0), known).detach()
    _, on, pooled = force(net, x, gone, tokens)
    shared = net.factors.norm[0](net.factors.shared[0](pooled))
    want = gone & known & on[:, :12].any(-1, keepdim=True)
    value, keep = rowwise(huber(heads.kind(shared) - phi), want)
    return value, keep, rowwise(huber(phi), want)[0]


def photo(net, x, mask):
    return net.adapters.pooled(1, *net.adapters.image(x, mask))


def relit(net, heads, mild, mask, generator):
    """L_I over photos of all tools: two of the four lightly relit versions [N, 4, 9, 384]."""
    if len(mild) < FEWEST_PHOTOS:
        return None
    pick = torch.stack([torch.randperm(4, generator=generator)[:2] for _ in range(len(mild))])
    at = torch.arange(len(mild))
    a, b = (heads.photo(photo(net, mild[at, pick[:, i]], mask)) for i in range(2))
    return vicreg.loss(a, b)


# ---- P2 ------------------------------------------------------------------------------------------------------------
class Heads(nn.Module):
    """P2's temporary parts: the two maps that compare changes, and the tool classifier behind a reversed gradient."""
    rate = 3e-4

    def __init__(self, tools):
        super().__init__()
        self.change = nn.ModuleList(start(nn.Linear(32, 32, bias=False)) for _ in range(2))
        self.who = nn.Sequential(start(nn.Linear(51, 32)), nn.GELU(), start(nn.Linear(32, tools)))


class Reverse(torch.autograd.Function):
    """Identity forwards; multiplies the gradient by -strength backwards."""

    @staticmethod
    def forward(ctx, x, strength):
        ctx.strength = strength
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.strength * g, None


def matching(score, distance, allowed, width, need=None):
    """Symmetric soft cross-entropy (handbook 5.2). score, distance, allowed [R, C]; targets fall off with distance/width.

    need(distance, allowed) -> [rows] chooses usable anchors; by default those with at least two candidates."""
    need = need or (lambda d, m: m.sum(-1) > 1)
    out = []
    for s, d, m in ((score, distance, allowed), (score.T, distance.T, allowed.T)):
        rows = need(d, m)
        if not rows.any():
            continue
        s, d, m = s[rows], d[rows], m[rows]
        target = torch.softmax((-d / width).masked_fill(~m, -torch.inf).to(s.dtype), -1)
        logp = torch.log_softmax(s.masked_fill(~m, -torch.inf), -1).masked_fill(~m, 0.0)
        out.append(-(target * logp).sum(-1).mean())
    return torch.stack(out).mean() if out else None




def aligned(sf, si, keep, position, width):
    """L_FI: force and photo of a pass among the passes of the same tool. sf, si [U, n, 32], keep [U, n]."""
    out = []
    for a, b, k, x in zip(sf, si, keep, position):
        if k.sum() > 1:
            x = x[k]
            d = (x[:, None] - x[None]).abs()
            out.append(matching(similarity(a[k], b[k]) / TAU, d, torch.ones_like(d, dtype=torch.bool), width))
    return torch.stack(out).mean() if out else None


def similarity(a, b):
    return F.normalize(a, dim=-1, eps=1e-6) @ F.normalize(b, dim=-1, eps=1e-6).T


def crossed(sf, si, wear, unit, scale):
    """L_cross: force of one tool against photos of the others, matched by measured wear. An anchor needs a close positive
    (within half the scale) and a real negative (beyond one and a half)."""
    d = (wear[:, None] - wear[None]).abs()
    other = unit[:, None] != unit[None]
    need = lambda d, m: (m & (d <= 0.5 * scale)).any(-1) & (m & (d >= 1.5 * scale)).any(-1)  # noqa: E731
    return matching(similarity(sf, si) / TAU, d, other, scale, need)


def increments(heads, first, last, gap, rate, ends, width):
    """L_inc over intervals between two passes of one block. first, last: (force, photo) shared parts [R, 32]; gap [R] in
    100 s; rate [R] measured wear per 100 s; ends [R, 2] identifies the two captures, so that intervals sharing a recording
    are never each other's candidates."""
    if len(gap) < 2 or float(rate.max() - rate.min()) < 1e-9:
        return None
    x = [heads.change[m]((last[m] - first[m]) / gap.clamp_min(1e-3)[:, None].to(last[m].dtype)) for m in range(2)]
    share = (ends[:, None, :, None] == ends[None, :, None, :]).flatten(2).any(-1)
    allowed = ~share | torch.eye(len(gap), dtype=torch.bool)
    return matching(similarity(*x) / TAU, (rate[:, None] - rate[None]).abs(), allowed, width)


def identity(heads, s, context, level, unit, strength):
    """L_D: guess the tool from shared content, measured settings and the wear third; the content is pushed the other way.
    Thirds that hold a single tool are left out. Tools count equally within a third. Returns loss, share used, accuracy."""
    keep = torch.zeros(len(unit), dtype=torch.bool)
    weight = torch.zeros(len(unit))
    for k in range(3):
        here = level == k
        tools = unit[here].unique()
        if len(tools) > 1:
            keep |= here
            for u in tools:
                weight[here & (unit == u)] = 1 / (len(tools) * int((here & (unit == u)).sum()))
    if not keep.any():
        return None, 0.0, None
    x = torch.cat((Reverse.apply(s[keep], strength), context[keep].detach().to(s.dtype), F.one_hot(level[keep], 3).to(s.dtype)), -1)
    logits = heads.who(x)
    w = weight[keep]
    loss = (F.cross_entropy(logits, unit[keep], reduction="none") * w).sum() / w.sum()
    return loss, float(keep.float().mean()), float((logits.argmax(-1) == unit[keep]).float().mean())


# ---- P3 ------------------------------------------------------------------------------------------------------------
class Future(nn.Module):
    """P3's temporary predictor of how the summary will change over the next 1, 2 and 4 passes."""
    rate = 1e-4

    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(32, 32, batch_first=True)
        for name, p in self.gru.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(p)
            elif "weight_hh" in name:
                for part in p.data.chunk(3):
                    nn.init.orthogonal_(part)
            else:
                nn.init.zeros_(p)
        self.ahead = nn.ModuleList(nn.Sequential(start(nn.Linear(32, 32)), nn.GELU(), small(nn.Linear(32, 32))) for _ in HORIZONS)
        self.order = start(nn.Linear(32, 1, bias=False))

    def forward(self, summary):
        """[U, P, 32] -> predicted change beyond the clock's share, [U, P, 3, 32]; position t has seen passes up to t."""
        h = self.gru(summary)[0]
        return torch.stack([net(h) for net in self.ahead], 2)


class Clock:
    """C_h: the part of a change that time alone explains; a ridge on [1, log exposure, log last gap], fixed during P3."""

    def __init__(self, summary, time, gap, valid, adjusted=True, penalty=0.1):
        x = torch.stack((time.clamp_min(1.0).log(), gap.clamp_min(1.0).log()), -1).double()
        w = valid.double() / valid.sum(1, keepdim=True).clamp_min(1) / len(valid)
        self.mean = (w[..., None] * x).sum((0, 1))
        self.sd = (w[..., None] * (x - self.mean).square()).sum((0, 1)).sqrt().clamp_min(1e-6)
        self.maps = []
        for h in HORIZONS:
            if not adjusted:  # the unadjusted control
                self.maps.append((torch.zeros(2, 32, dtype=torch.float64), torch.zeros(32, dtype=torch.float64)))
                continue
            z, keep = (x - self.mean) / self.sd, ahead(valid, h)
            y = summary.double().roll(-h, 1) - summary.double()
            v = keep.double() / keep.sum(1, keepdim=True).clamp_min(1)
            v = v / v.sum()
            zm, ym = (v[..., None] * z).sum((0, 1)), (v[..., None] * y).sum((0, 1))
            z, y = z - zm, y - ym
            b = torch.linalg.solve(torch.einsum("un,uni,unj->ij", v, z, z) + penalty * torch.eye(2, dtype=torch.float64), torch.einsum("un,uni,unj->ij", v, z, y))
            self.maps.append((b, ym - zm @ b))

    def __call__(self, time, gap):
        """[U, P, 3, 32]"""
        z = (torch.stack((time.clamp_min(1.0).log(), gap.clamp_min(1.0).log()), -1).double() - self.mean) / self.sd
        return torch.stack([z @ b + a for b, a in self.maps], 2).float()


def ahead(valid, h):
    """[U, P] positions whose h-th next pass exists."""
    out = valid.clone()
    out[:, max(0, valid.shape[1] - h):] = False
    out[:, : max(0, valid.shape[1] - h)] &= valid[:, h:]
    return out


def future(guess, teacher, clock, valid, anchors):
    """L_future, and the same loss of "nothing changes" and of the clock alone. guess, clock [U, P, 3, 32], teacher [U, P, 32]."""
    teacher, terms = teacher.detach(), []
    for j, h in enumerate(HORIZONS):
        keep = ahead(valid, h) & anchors
        change = teacher.roll(-h, 1) - teacher
        rows = [huber(guess[:, :, j] + clock[:, :, j] - change).mean(-1), huber(change).mean(-1), huber(clock[:, :, j] - change).mean(-1)]
        got = [mean(r, keep) for r in rows]
        if got[0] is not None:
            terms.append(torch.stack(got))
    return torch.stack(terms).mean(0) if terms else None


def ordered(score, time, keep, gap):
    """L_ord: a later pass scores at least 0.1 higher when `gap` seconds lie between. score, time, keep [U, n]."""
    later = (time[:, None] - time[:, :, None] >= gap) & keep[:, None] & keep[:, :, None]
    return mean((0.1 - (score[:, None] - score[:, :, None])).clamp_min(0).flatten(1), later.flatten(1))


def spread_floor(summary, keep):
    """V(s): hinge on the spread of each coordinate over the rows of all tools."""
    return vicreg.variance(summary[keep]) if keep.sum() >= FEWEST_PHOTOS else None


def effective_rank(z):
    """exp of the entropy of the covariance spectrum (handbook 5.7)."""
    v = torch.linalg.eigvalsh(torch.cov(z.double().T)).clamp_min(0)
    p = v / v.sum().clamp_min(1e-30)
    return float(torch.exp(-(p * p.clamp_min(1e-30).log()).sum()))


