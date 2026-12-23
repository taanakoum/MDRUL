"""S1a: rebuild hidden force tokens and descriptors from what stays visible (cached features, not waveforms)."""
import torch
from torch import nn
from torch.nn import functional as F

from models.physical import supported


def hide(valid, generator, share=0.4, whole_axis=0.15):
    """valid: [event, 3 axes, 4 bins]. Hides neighbouring time bins on one or more axes, about 40% of the valid tokens,
    or a complete axis with probability 0.15. Events where nothing would stay visible hide nothing."""
    out = torch.zeros_like(valid)
    for i in range(len(valid)):
        axes = torch.nonzero(valid[i].any(-1)).flatten().tolist()
        if len(axes) < 2 and valid[i].sum() < 2:
            continue
        order = [axes[j] for j in torch.randperm(len(axes), generator=generator).tolist()]
        if float(torch.rand((), generator=generator)) < whole_axis and len(axes) > 1:
            out[i, order[0]] = valid[i, order[0]]
            continue
        want = max(1, round(share * int(valid[i].sum())))
        for a in order:
            left = want - int(out[i].sum())
            if left <= 0:
                break
            length = min(left, 3)
            start = int(torch.randint(0, 4 - length + 1, (), generator=generator))
            out[i, a, start: start + length] = valid[i, a, start: start + length]
        if not (valid[i] & ~out[i]).any():
            out[i] = False
    return out


def revealing(hidden):
    """Descriptors that depend on a hidden token. Axis descriptors use the whole recording, so one token hides them all."""
    clean = ~hidden.any(-1)
    return ~supported(clean)


class MaskedForce(nn.Module):
    """Holds the temporary parts: the mask vector and both decoders. None of them exists after this stage."""

    def __init__(self):
        super().__init__()
        self.mask = nn.Parameter(torch.zeros(64))
        self.tokens, self.descriptors = nn.Linear(64, 256), nn.Linear(64, 60)
        for d in (self.tokens, self.descriptors):  # the first guess is the training mean, not noise worse than it
            nn.init.normal_(d.weight, std=1e-3)
            nn.init.zeros_(d.bias)

    def encode(self, evidence, b, hidden):
        """The adapters' force output with hidden tokens replaced before mixing and revealing descriptors removed."""
        def swap(module, args, out):
            return torch.where(hidden[..., None], self.mask, out)
        gone = revealing(hidden)
        physical = torch.where(gone, torch.nan, b["physical"])
        handle = evidence.adapters.proj["force"].register_forward_hook(swap)
        try:
            blank = torch.zeros_like
            x = torch.where(hidden[..., None], 0.0, b["x"]["F"])
            return evidence.adapters(x, b["mask"]["F"], blank(b["x"]["I"]), blank(b["mask"]["I"]), blank(b["x"]["T"]),
                                     blank(b["mask"]["T"]), physical, physical.isfinite(), b["reference"], b["axes"])["force"]
        finally:
            handle.remove()

    def forward(self, evidence, pool, b, hidden):
        """b holds a flat list of force events. Returns the loss and the same loss of a training-mean guess (zero)."""
        out, mask = self.encode(evidence, b, hidden)
        scale = evidence.adapters.scales
        target = scale["force"](b["x"]["F"], b["mask"]["F"][..., None]).detach()
        got = self.tokens(out[:, :12]).reshape(target.shape)
        known = b["physical"].isfinite() & scale["physical"].known & supported(b["axes"])
        wanted = revealing(hidden) & known & hidden.any(-1).any(-1)[:, None]
        phi = scale["physical"](b["physical"], known).detach()
        guess = self.descriptors(pool(evidence, 0, out, mask))

        def loss(a, p):
            tokens = F.huber_loss(a[hidden], target[hidden]) if hidden.any() else a.sum() * 0
            rest = F.huber_loss(p[wanted], phi[wanted]) if wanted.any() else p.sum() * 0
            return tokens + 0.5 * rest
        return loss(got, guess), loss(torch.zeros_like(got), torch.zeros_like(guess)).detach()
