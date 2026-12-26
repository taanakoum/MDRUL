"""What the generic controls of handbook 12.1 read: per event, everything delivered so far, in two forms.

"numbers": use and the 36 force descriptors of the last delivered recording, exactly the ridge's features, with their flags
and the ages of the last force recording and photo. "tokens": the frozen embeddings, averaged per source. Both are computed
from the same replayed stream as the full model's inputs, so a lost source is lost here too."""
import warnings

import data.source  # noqa: F401
import numpy as np
import torch


def last(fresh, x):
    """The value at the last True of `fresh` up to every row; NaN before the first."""
    at = np.maximum.accumulate(np.where(fresh, np.arange(len(fresh)), -1))
    return np.where((at >= 0).reshape(-1, *[1] * (x.ndim - 1)), x[at.clip(0)], np.nan), at


def times(s):
    """log and linear use; log age, presence and freshness of the last force recording and photo."""
    t, out = np.asarray(s["time"], float), []
    for m in (0, 1):
        capture, at = last(s["fresh"][:, m], s["capture"][:, m].astype(float))
        out += [np.log1p(np.where(at >= 0, t - np.nan_to_num(capture), 0).clip(0) / 100), (at >= 0) * 1.0, s["fresh"][:, m] * 1.0]
    return np.stack([np.log1p(t / 100), t / 1000, *out], 1)


def rows(s, kind):
    """[L, 44] or [L, 1672] of one stream: 8 numbers about time, then the contents. Unknown ones are NaN and get flags."""
    n, base = len(s["time"]), times(s)
    if kind == "numbers":
        x, _ = last(s["fresh"][:, 0], np.concatenate((s["absolute"].reshape(n, 24), s["joint"]), 1))
        return np.concatenate((base, x), 1).astype(np.float32)
    parts, width = [base], dict(force_x=256, image_x=384, slots=1024)
    for m, (k, mask) in enumerate((("force_x", "force_mask"), ("image_x", "image_mask"), ("slots", "slot_mask"))):
        x = np.full((n, width[k]), np.nan, np.float32)
        for i in np.flatnonzero(s["fresh"][:, m]):
            on = np.asarray(s[mask][i]).ravel()
            if on.any():
                tokens = np.stack([v if v is not None else np.zeros(width[k], np.float32) for v in s[k][i]]).reshape(-1, width[k])
                x[i] = tokens[on].mean(0)
        parts.append(last(np.isfinite(x[:, 0]), x)[0])
    return np.concatenate(parts, 1).astype(np.float32)


class Scale(torch.nn.Module):
    """Mean and spread over the undamaged streams of the fit tools, equal weight per tool; missing numbers become zero."""

    def __init__(self, by_tool):
        super().__init__()
        x = [np.asarray(v, float) for v in by_tool]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # a number no tool ever had stays unknown
            means, squares = (np.nanmean([np.nanmean(v**p, 0) for v in x], 0) for p in (1, 2))
        self.register_buffer("known", torch.from_numpy(np.isfinite(means)))
        self.register_buffer("mean", torch.from_numpy(np.nan_to_num(means)).float())
        self.register_buffer("sd", torch.from_numpy(np.sqrt(np.nan_to_num(squares - means**2).clip(1e-6))).float())

    def forward(self, x):
        on = x.isfinite() & self.known
        return torch.where(on, (x.nan_to_num(0.0) - self.mean) / self.sd, 0.0), on
