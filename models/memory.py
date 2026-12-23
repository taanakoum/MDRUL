"""What a tool has already delivered. An event only ever sees deliveries made strictly before it (guide 6.2)."""
from dataclasses import dataclass

import torch
from torch.nn import functional as F

SLOTS = 2  # stored summaries per modality


@dataclass(frozen=True)
class Memory:
    value: torch.Tensor    # [batch, event, modality, slot, 32]
    capture: torch.Tensor  # [batch, event, modality, slot] cutting time of the acquisition
    trust: torch.Tensor
    seen: torch.Tensor
    derived: torch.Tensor  # a report written from a recording that arrived with it


def empty(batch, device=None):
    shape = (batch, 1, 3, SLOTS)
    return Memory(torch.zeros((*shape, 32), device=device), torch.zeros(shape, dtype=torch.float64, device=device),
                  torch.zeros(shape, device=device), *(torch.zeros(shape, dtype=torch.bool, device=device) for _ in range(2)))


def previous(fresh):
    """Index of the last and second-to-last delivery strictly before each event, per modality; -1 where none exists."""
    n = fresh.shape[1]
    index = torch.where(fresh, torch.arange(n, device=fresh.device)[None, :, None], -1).cummax(1).values
    last = F.pad(index[:, :-1], (0, 0, 1, 0), value=-1)
    out = [last]
    for _ in range(SLOTS - 1):
        out.append(torch.where(out[-1] >= 0, last.gather(1, out[-1].clamp_min(0)), -1))
    return torch.stack(out, -1)


def recall(value, capture, trust, fresh, stored=None, derived=None):
    """(memory before each event, memory to carry on after the last one). `stored` comes from an earlier chunk."""
    b = len(fresh)
    stored = empty(b, fresh.device) if stored is None else stored
    # stored slots become virtual earlier events (oldest first); one empty event at the end reads the final state
    fields = ("value", "capture", "trust", "seen", "derived")
    old = [torch.stack([getattr(stored, k)[:, 0, :, s] for s in reversed(range(SLOTS))], 1) for k in fields]
    now = (value, capture.double(), trust, fresh, torch.zeros_like(fresh) if derived is None else derived)
    full = [torch.cat((o.to(x.dtype), x, torch.zeros_like(x[:, :1])), 1) for o, x in zip(old, now)]
    index = previous(full[3])
    seen = index >= 0
    rows = torch.arange(b, device=fresh.device)[:, None, None, None]
    kinds = torch.arange(3, device=fresh.device)[None, None, :, None]
    take = index.clamp_min(0)
    m = Memory(*(x[rows, take, kinds] for x in full[:3]), seen, full[4][rows, take, kinds] & seen)
    part = lambda s: Memory(*(getattr(m, k)[:, s] for k in fields))  # noqa: E731
    return part(slice(SLOTS, -1)), part(slice(-1, None))
