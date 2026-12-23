"""Simulated damage applied to raw force and photos, before any descriptor, encoder or text (guide 6.4)."""
import hashlib

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

LEVELS = ("moderate", "severe")
FORCE = ("noise", "gap", "dead_axis", "clipping", "drift")
IMAGE = ("blur", "dark", "bright", "low_contrast", "obstruction", "noise")
MILD = 4  # photometric variants for the visual consistency stage; not damage


def key(*parts):
    """A generator that depends only on what is damaged and how, so a rebuilt bank is identical."""
    return np.random.default_rng(int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8], "big"))


def force(x, family, level, source):
    """x: samples x 3 in newtons. Returns a damaged copy; missing samples are NaN."""
    severe, rng, x = level == "severe", key("force", family, level, source), np.array(x, float)
    n, sd = len(x), np.nanstd(x, 0)
    if family == "noise":
        x += rng.normal(0, 1, x.shape) * sd * (1.0 if severe else 0.25)
    elif family == "gap":  # the end of the recording is lost first, where the newest information is
        length = int(n * (0.6 if severe else 0.2))
        start = n - length - int(rng.integers(0, n - length + 1) * 0.2)
        x[start: start + length] = np.nan
    elif family == "dead_axis":
        x[:, rng.permutation(3)[: 2 if severe else 1]] = np.nan
    elif family == "clipping":
        limit = np.nanquantile(abs(x), 0.5 if severe else 0.9, axis=0)
        x = np.clip(x, -limit, limit)
    elif family == "drift":
        x += np.linspace(0, 1, n)[:, None] * sd * (3.0 if severe else 1.0) * rng.choice([-1, 1], 3)
    else:
        raise ValueError(f"unknown force damage {family}")
    return x


def image(im, family, level, source):
    severe, rng, im = level == "severe", key("image", family, level, source), im.convert("RGB")
    w, h = im.size
    if family == "blur":
        return im.filter(ImageFilter.GaussianBlur(min(w, h) / (50 if severe else 200)))
    if family == "dark":
        return ImageEnhance.Brightness(im).enhance(0.25 if severe else 0.6)
    if family == "bright":
        return ImageEnhance.Brightness(im).enhance(3.0 if severe else 1.6)
    if family == "low_contrast":
        return ImageEnhance.Contrast(im).enhance(0.2 if severe else 0.6)
    if family == "obstruction":  # a grey patch inside the central square the encoder sees
        side = min(w, h)
        size = int(side * np.sqrt(0.4 if severe else 0.12))
        left = (w - side) // 2 + int(rng.integers(0, side - size + 1))
        top = (h - side) // 2 + int(rng.integers(0, side - size + 1))
        im = im.copy()
        im.paste((90, 90, 90), (left, top, left + size, top + size))
        return im
    if family == "noise":
        a = np.asarray(im, float) + rng.normal(0, 60 if severe else 20, (h, w, 3))
        return Image.fromarray(a.clip(0, 255).astype(np.uint8))
    raise ValueError(f"unknown photo damage {family}")


def mild(im, index, source):
    """Small changes of light only: brightness, contrast and colour within 15%. Geometry is untouched."""
    rng, im = key("mild", index, source), im.convert("RGB")
    for tool in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color):
        im = tool(im).enhance(float(rng.uniform(0.85, 1.15)))
    return im


def bank():
    """Every (family, level) name used in caches and arms: 'force/noise', 'moderate', and so on."""
    return [(f"{kind}/{f}", level) for kind, names in (("force", FORCE), ("image", IMAGE)) for f in names for level in LEVELS]
