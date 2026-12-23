"""Packs replayed events for the model. Adds what WP05's packer leaves out: operation number and joint references."""
from dataclasses import dataclass

import data.source  # noqa: F401
import numpy as np
import torch
from wp02.features import fallback_reference
from wp05.batch import pack as wp05_pack

EARLY = 4  # operations that form a tool's early reference


@dataclass(frozen=True)
class Assets:
    """Everything fitted on the fit tools before training starts."""
    fit: tuple
    force: np.ndarray  # (3, 8) early reference used while a tool has none of its own
    joint: np.ndarray  # (12,) the same for the joint descriptors
    life_s: float


def fit_assets(series, fit, life_s):
    """series: {tool: WP02 Series}. Only the fit tools are read; each has equal weight."""
    fit = tuple(sorted(fit))
    per_tool = []
    for u in fit:
        early = series[u].joint[series[u].operation <= EARLY]
        per_tool.append([np.median(c[np.isfinite(c)]) if np.isfinite(c).any() else np.nan for c in early.T])
    known = np.isfinite(per_tool).any(0)
    joint = np.zeros(12)
    joint[known] = np.nanmedian(np.array(per_tool)[:, known], 0)
    return Assets(fit, fallback_reference([series[u] for u in fit]), joint, float(life_s))


def joint_relative(packets, fallback):
    """Joint descriptors minus the median of earlier values at operations 1-4 of the same tool."""
    out, early = np.full((len(packets), 12), np.nan, np.float32), []
    for i, p in enumerate(packets):
        r = p.readings.get("F")
        if r is None:
            continue
        now = np.asarray(r.payload["joint"], float)
        base = fallback.copy()
        if early:
            pool = np.array(early)
            seen = np.isfinite(pool).any(0)
            base[seen] = np.nanmedian(pool[:, seen], 0)
        out[i] = now - base
        if p.op <= EARLY:
            early.append(now)
    return out


def pack(views, assets):
    b = wp05_pack(views, assets.force)
    shape = b["valid"].shape
    relative = np.full((*shape, 12), np.nan, np.float32)
    other = np.zeros((*shape, 3, 3), bool)  # which readings of one event come from different physical sources
    for i, view in enumerate(views):
        relative[i, : len(view)] = joint_relative(view, assets.joint)
        for j, p in enumerate(view):
            for a, roots in p.ancestry.items():
                for c, more in p.ancestry.items():
                    other[i, j, "FIT".index(a), "FIT".index(c)] = not set(roots) & set(more)
    chips, chip_time = np.full((*shape, 8), np.nan, np.float32), np.zeros(shape)
    for i, view in enumerate(views):
        for j, p in enumerate(view):
            if hasattr(p, "chips"):
                chips[i, j], chip_time[i, j] = p.chips, p.chip_time
    operation = np.zeros(shape, np.int64)
    for i, view in enumerate(views):
        operation[i, : len(view)] = [p.op for p in view]
    b["operation"] = torch.from_numpy(operation)
    b["chips"], b["chip_time"] = torch.from_numpy(chips), torch.from_numpy(chip_time)
    b["joint_relative"] = torch.from_numpy(relative)
    b["other_root"] = torch.from_numpy(other)
    return b


def last_event(b):
    return {k: last_event(v) if isinstance(v, dict) else v[:, -1:] for k, v in b.items()}


def pad(b, extra, value):
    """Append `extra` padded events holding extreme values, for the padding test."""
    out = {}
    for k, v in b.items():
        if isinstance(v, dict):
            out[k] = pad(v, extra, value)
        else:
            tail = torch.zeros((v.shape[0], extra, *v.shape[2:]), dtype=v.dtype)
            if v.dtype.is_floating_point:
                tail += value
            out[k] = torch.cat((v, tail), 1)
    return out
