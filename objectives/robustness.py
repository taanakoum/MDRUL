"""Losses on pairs of the same event, clean and damaged (guide 6.4)."""
import torch


def _mean(value, keep):
    return (value * keep).sum() / keep.sum().clamp_min(1)


def quality_order(clean, damaged, keep, margin=0.1):
    """Trust in a damaged reading should lie at least `margin` below trust in the clean one."""
    return _mean((margin - clean + damaged).clamp_min(0), keep)


def no_false_confidence(clean_sd, damaged_sd, keep):
    """A forecast after losing information may not be narrower than the clean one, which is held fixed."""
    return _mean((clean_sd.detach().clamp_min(1e-6).log() - damaged_sd.clamp_min(1e-6).log()).clamp_min(0), keep)


def pairs(clean, damaged_events):
    """Readings that arrive in both versions and are damaged in one. damaged_events: [batch, event, modality]."""
    return clean["fresh"] & damaged_events


def damaged_flags(traces, clean_traces, length, device=None):
    """Marks readings whose content differs although event and source are the same."""
    out = torch.zeros(len(traces), length, 3, dtype=torch.bool)
    for i, (a, b) in enumerate(zip(traces, clean_traces)):
        for j, (p, q) in enumerate(zip(a, b)):
            for m, k in enumerate("FIT"):
                if k in p.readings and k in q.readings:
                    out[i, j, m] = p.readings[k].payload is not q.readings[k].payload
    return out.to(device)
