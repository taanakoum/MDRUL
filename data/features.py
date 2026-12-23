"""Features of the main Nonastreda cohort (10 tools, 512 passes) from raw files. Reads no label.

  python -B -m data.features force | image | text      each part once; finished parts are skipped
  python -B -m data.features check                     compares with the WP09 caches where both hold the same pass

Encoders, windows, crops and quality measures are WP09's own functions. Files go to cache_root/features/<version>/.
"""
import argparse
import json
import os
import subprocess
import time
import types
from functools import lru_cache
from pathlib import Path

import data.source  # noqa: F401
import numpy as np
import torch

from data import corruption
from data.cohort import Cohort
from data.provenance import check_text, chips_only
from data.release import ROOT, SUB, Release, folds, inputs, manifest

VERSION = "nonastreda-wear110-v1"
MISSING = np.full(5, np.nan)


def settings():
    from evaluation.baseline import local

    return local()


def folder():
    return Path(settings()["cache_root"]) / "features" / VERSION


def raw():
    return Path(settings()["raw_root"]) / "raw/nonastreda"


def rid(event):
    return event["event_id"].rsplit("/", 1)[0]


@lru_cache
def generator():
    """wp09/maintenance_log.py exactly as committed later in HMM-model, checked against manifest.json."""
    import hashlib

    m, path = manifest()["later_reference"], "wp09/maintenance_log.py"
    code = subprocess.run(["git", "-C", str(SUB), "show", f"{m['commit']}:{path}"], check=True, capture_output=True).stdout
    if hashlib.sha256(code).hexdigest() != m["files_sha256"][path]:
        raise ValueError("the text generator changed")
    module = types.ModuleType("maintenance_log")
    exec(compile(code, path, "exec"), module.__dict__)
    return module


def encoder(kind):
    import wp04.encoders as e
    from wp09 import paths

    os.environ.setdefault("HF_HOME", settings()["hf_home"])
    e.snapshot = paths.hub_snapshot  # verifies every weight file against its pinned checksum
    return e.load_encoder(kind)


def save(name, **arrays):
    folder().mkdir(parents=True, exist_ok=True)
    part = folder() / f".{name}.{os.getpid()}.npz"
    np.savez_compressed(part, **arrays)
    part.replace(folder() / f"{name}.npz")


def todo(names):
    return [n for n in names if not (folder() / f"{n}.npz").exists()]


# ---- extraction --------------------------------------------------------------------------------------------------
def describe(x, encode):
    """Everything the model reads from one force recording (samples x 3, the last 8.192 s)."""
    from wp02.features import physical_features
    from wp04.encoders import force_chunks, force_tokens
    from wp05.quality import force_quality

    t = np.arange(len(x)) / 1000
    absolute, joint = physical_features(x, t, 1000.0)
    tokens, count = force_tokens(encode, force_chunks(x, t, 1000.0, len(t)))
    quality = force_quality(x, t, 1000.0)
    quality[4] = np.nan  # Nonastreda has no measured time stamps
    return dict(absolute=absolute, joint=joint, tokens=tokens.numpy(), mask=count.numpy() > 0, quality=quality,
                axes=np.isfinite(x).sum(0) >= 32)


def extract_force():
    from scipy.io import loadmat
    from wp01.acquire import wave_hash

    names = todo(["force-clean", *(f"{f.replace('/', '-')}-{lv}" for f, lv in corruption.bank() if f.startswith("force"))])
    if not names:
        return
    used = {rid(e): e for v in inputs("nonastreda", "wear110").values() for e in v if e["kind"] == "pass_end" and e["source_id"]}
    native = {r["rid"]: r for r in Release().read("nonastreda/native-source-index.json")}
    waves, rows = {}, loadmat(raw() / "forces_xyz_raw.mat", variable_names=["baseDatastore"], simplify_cells=True)["baseDatastore"]
    for r in rows:
        i = Path(str(r[0])).stem
        if i in used:
            x = np.asarray(r[3]).T
            if wave_hash(x) != used[i]["source_hash"]:
                raise ValueError(f"{i}: the recording differs from the release")
            waves[i] = x[max(native[i]["start_sample"], native[i]["stop_sample"] - 8192): native[i]["stop_sample"]].copy()
    del rows
    encode = encoder("force")
    for name in names:
        start, out = time.monotonic(), []
        for i in sorted(waves):
            x = waves[i]
            if name != "force-clean":
                _, family, level = name.split("-")
                x = corruption.force(x, family, level, used[i]["source_hash"])
            out.append(describe(x, encode))
        save(name, ids=sorted(waves), **{k: [o[k] for o in out] for k in out[0]})
        print(name, len(out), f"{time.monotonic() - start:.0f}s", flush=True)


def extract_image():
    from PIL import Image
    from wp01.acquire import sha
    from wp04.encoders import image_tokens, image_transform
    from wp05.quality import image_quality

    names = todo(["image-clean", *(f"image-mild-{i}" for i in range(corruption.MILD)),
                  *(f"{f.replace('/', '-')}-{lv}" for f, lv in corruption.bank() if f.startswith("image"))])
    photos = [e for v in inputs("nonastreda", "wear110").values() for e in v if e["kind"] == "inspection" and e["source_id"]]
    if names:
        encode = encoder("image")
    for name in names:
        start, tokens, quality = time.monotonic(), [], []
        for i in range(0, len(photos), 8):
            pixels = []
            for e in photos[i: i + 8]:
                path = raw() / e["source_id"]
                if name == "image-clean" and sha(path) != e["source_hash"]:
                    raise ValueError(f"{path} differs from the release")
                with Image.open(path) as im:
                    im = im.convert("RGB")
                _, kind, *rest = name.split("-")
                if kind == "mild":
                    im = corruption.mild(im, int(rest[0]), e["source_hash"])
                elif kind != "clean":
                    im = corruption.image(im, kind, rest[0], e["source_hash"])
                x, visible = image_transform(im)
                pixels.append(x)
                quality.append(image_quality(im, visible))
            tokens.append(image_tokens(encode, torch.stack(pixels)).numpy())
        save(name, ids=[rid(e) for e in photos], tokens=np.concatenate(tokens), quality=quality)
        print(name, len(quality), f"{time.monotonic() - start:.0f}s", flush=True)
    if todo(["chips"]):
        ids = [rid(e) for e in photos]
        files = json.loads((raw() / "MANIFEST.json").read_bytes())["files"]
        for i in ids:
            if sha(raw() / f"chip/{i}.jpg") != files[f"chip/{i}.jpg"]["sha256"]:
                raise ValueError(f"chip photo {i} differs from the publisher's checksum")
        save("chips", ids=ids, values=[generator().photo_stats(raw() / f"chip/{i}.jpg", None)[:4] for i in ids])
        print("chips", len(ids), flush=True)


@lru_cache
def load(name):
    with np.load(folder() / f"{name}.npz") as f:
        rows = {k: f[k] for k in f.files if k != "ids"}
        return {str(i): {k: v[n] for k, v in rows.items()} for n, i in enumerate(f["ids"])}


def logs(events, force_name="force-clean", style="numbers"):
    """{pass-end event: {(uses force, uses chips): text}}. Force lost: only clock and chips; camera lost: no chip sentence."""
    from wp06.multimodal_features import report_text

    ml, forces, chips = generator(), load(force_name), load("chips")
    present = {e["event_id"]: rid(e) for e in events if e["kind"] == "pass_end" and e["source_id"]}
    force = {k: report_text(forces[i]["absolute"][:, 1]) for k, i in present.items()}
    photo = {i: chips_only(np.r_[v["values"], np.zeros(3)]) for i, v in chips.items()}
    both = ml.tool_logs(events, force, photo, style=style)
    alone = ml.tool_logs(events, dict.fromkeys(force, ""), photo, style=style)
    clock = ml.tool_logs(events, force, None, style=style)
    out = {k: {(True, True): both[k], (False, True): alone[k], (True, False): clock[k]} for k in both}
    for v in out.values():
        for text in v.values():
            check_text(text)
    return out


def force_names():
    return ["force-clean", *(f"{f.replace('/', '-')}-{lv}" for f, lv in corruption.bank() if f.startswith("force"))]


def extract_text():
    """All distinct texts, once. Includes the original force-only sentence and the graded-word style."""
    from wp04.encoders import text_tokens
    from wp06.multimodal_features import report_text

    if not todo(["text"]):
        return
    cohort = inputs("nonastreda", "wear110")
    phrases = {t for name in force_names() for style in (("numbers", "words") if name == "force-clean" else ("numbers",))
               for ev in cohort.values() for v in logs(ev, name, style).values() for t in v.values()}
    phrases |= {report_text(r["absolute"][:, 1]) for name in force_names() for r in load(name).values()}
    phrases = sorted(phrases - {""})
    model, tokenizer = encoder("text")
    start, tokens, lengths = time.monotonic(), [], []
    for i in range(0, len(phrases), 16):
        x, n = text_tokens(model, tokenizer, phrases[i: i + 16])
        tokens.append(x.numpy())
        lengths += n.tolist()
        if i % 320 == 0:
            print(f"text {i}/{len(phrases)}, {time.monotonic() - start:.0f}s", flush=True)
    if max(lengths) > 256:
        raise ValueError("a text is longer than the encoder's 256 tokens")
    save("text", ids=phrases, tokens=np.concatenate(tokens), length=lengths)


# ---- events ------------------------------------------------------------------------------------------------------
def text_quality(force_sentence, axes, length):
    from wp07_repair.features import text_quality as original

    if force_sentence:
        return np.array(original(force_sentence, axes, length))
    return np.array([np.nan, max(0, length - 256) / length, np.nan, 0.0, 0.0])


def events(tool_events, force_name="force-clean", image_name="image-clean", text="log"):
    """WP05 events of one tool. Chip photos are separate, never-delivered acquisitions: the text needs them as a source."""
    from wp05.pilot import payload
    from wp05.replay import Event, Reading, Report
    from wp06.multimodal_features import report_text

    forces, images, chips = load(force_name), load(image_name), load("chips")
    phrases = {} if text == "none" else load("text")
    style = "words" if text == "words" else "numbers"
    log = logs(tool_events, force_name, style) if text not in ("none", "force") else {}
    out, last_chip = [], None

    def told(event, sentence, axes, phrase):
        t = phrases[phrase]
        return Reading("T", event["event_id"] + "/report", event["tau_s"], payload(
            "T", t["tokens"], np.ones(1, bool), quality=text_quality(sentence, axes, int(t["length"]))))
    for e in tool_events:
        key, t, op, i = e["event_id"], e["tau_s"], e["operation"], rid(e)
        if e["kind"] == "pass_end":
            raw_, report = (), None
            if e["source_id"]:
                f, h = forces[i], str(e["source_hash"])
                raw_ = (Reading("F", h, t, payload("F", f["tokens"], f["mask"], quality=f["quality"], absolute=f["absolute"],
                                                   joint=f["joint"], axes=f["axes"])),)
                sentence = report_text(f["absolute"][:, 1])
                if text == "force" and sentence:
                    r = told(e, sentence, f["axes"], sentence)
                    report = Report(r.key, (h,), {(h,): r})
                elif log:
                    v, parents = log[key], (h,) if last_chip is None else (h, last_chip)
                    if last_chip is None:
                        variants = {(h,): told(e, sentence, f["axes"], v[True, True])}
                    else:
                        variants = {(h, last_chip): told(e, sentence, f["axes"], v[True, True]),
                                    (h,): told(e, sentence, f["axes"], v[True, False]),
                                    (last_chip,): told(e, "", f["axes"], v[False, True])}
                    report = Report(key + "/report", parents, variants)
            out.append(Event(key, op, t, raw_, report))
        else:
            v = images[i]
            out.append(Event(key, op, t, (Reading("I", str(e["source_hash"]), t, payload(
                "I", v["tokens"], np.ones(9, bool), quality=v["quality"])),), query=False))
            last_chip = f"chip:{i}"
            hidden = payload("I", np.zeros((9, 384), np.float32), np.zeros(9, bool), chips=chips[i]["values"])
            out.append(Event(key.rsplit("/", 1)[0] + "/chip", op, t, (Reading("I", last_chip, t, hidden),), query=False))
    return out


def mild(c):
    """{photo event: its lightly relit versions}, for the visual consistency stage."""
    rows = [load(f"image-mild-{i}") for i in range(corruption.MILD)]
    return {e.key: [r[e.key.rsplit("/", 1)[0]]["tokens"] for r in rows] for v in c.events.values() for e in v
            if any(r.kind == "I" and not r.key.startswith("chip:") for r in e.raw)}


def series(tool, tool_events):
    from wp02.data import Series, contexts

    passes, f = [e for e in tool_events if e["kind"] == "pass_end"], load("force-clean")
    n = len(passes)
    get = lambda k, shape: np.array([f[rid(e)][k] if e["source_id"] else np.full(shape, np.nan) for e in passes])  # noqa: E731
    context = contexts(Release().read("nonastreda/physical-context.json")[tool])
    return Series(ids=np.array([e["event_id"] for e in passes]), operation=np.array([e["operation"] for e in passes]),
                  tau=np.array([e["tau_s"] for e in passes]), absolute=get("absolute", (3, 8)), joint=get("joint", 12),
                  image=np.full((n, 19), np.nan), force_hash=np.array([str(e["source_hash"] or "") for e in passes]),
                  image_hash=np.array([""] * n), image_new_operation=np.full(n, -1), context=context)


def shuffled(tool_events, donor):
    """Texts of another tool at the same pass number: same style and clock range, wrong content (a control)."""
    from dataclasses import replace

    reports = [e.report for e in donor if e.report]
    out, i = [], 0
    for e in tool_events:
        if e.report and reports:
            other = reports[min(i, len(reports) - 1)]
            i += 1
            swap = {}
            for ids, r in e.report.variants.items():
                same = [v for k, v in other.variants.items() if len(k) == len(ids) and (k[0][:5] == "chip:") == (ids[0][:5] == "chip:")]
                swap[ids] = replace(r, payload=(same or list(other.variants.values()))[0].payload)
            e = replace(e, report=replace(e.report, variants=swap))
        out.append(e)
    return out


def cohort(fold, text="log", damaged=False, rotations=4):
    """Inputs of one outer fold. rotations=9 lets every training tool be validated once."""
    released = inputs("nonastreda", "wear110")
    f = folds("nonastreda", "wear110")[fold]
    train = sorted(f["train"])
    if rotations == 9:  # keep the registered rotations first, then the remaining tools in order
        first = [r["validation"] for r in f["inner"]]
        done = {u for v in first for u in v}
        f = {**f, "inner": [dict(validation=v) for v in first] + [dict(validation=[u]) for u in train if u not in done]}
    if len(f["inner"]) != rotations:
        raise ValueError(f"expected {rotations} rotations, found {len(f['inner'])}")
    kind = "log" if text == "shuffled" else text
    ev = {u: events(v, text=kind) for u, v in released.items()}
    if text == "shuffled":  # donors come from the training tools only
        ev = {u: shuffled(v, ev[train[(train.index(u) + 1) % len(train)] if u in train else train[0]]) for u, v in ev.items()}
    bank = {}
    if damaged:
        for family, level in corruption.bank():
            name = f"{family.replace('/', '-')}-{level}"
            k = dict(force_name=name) if family.startswith("force") else dict(image_name=name)
            hit = "F" if family.startswith("force") else "I"
            bank[family, level] = {u: {e.key: e for e in events(v, text=kind, **k) if any(r.kind == hit for r in e.raw)
                                       and not e.key.endswith("/chip")} for u, v in released.items()}
    return Cohort("nonastreda", f, {u: series(u, v) for u, v in released.items()}, ev, bank)


def check():
    """Same pass, same numbers as WP09's own caches? Prints the largest difference per field."""
    from evaluation.baseline import features_home

    home, worst = features_home() / "artifacts", {}
    force, image = load("force-clean"), load("image-clean")

    def note(k, a, b):
        a, b = np.nan_to_num(np.asarray(a, float), nan=-9e9), np.nan_to_num(np.asarray(b, float), nan=-9e9)
        worst[k] = max(worst.get(k, 0.0), float(abs(a - b).max()))
    n = 0
    for path in sorted((home / "wp09-mantis/features").glob("nonastreda-*.npz")):
        with np.load(path) as f:
            for i, e in enumerate(f["ids"]):
                r = force[str(e).rsplit("/", 1)[0]]
                n += 1
                for a, b in (("tokens", "tokens"), ("masks", "mask"), ("qf", "quality")):
                    note("force " + b, f[a][i], r[b])
            for i, e in enumerate(f["images"]):
                note("photo quality", f["qi"][i], image[str(e).rsplit("/", 1)[0]]["quality"])
        with np.load(home / "wp09-multimodal/features" / path.name) as f:
            for e, x in zip(f["events"], f["tokens"]):
                note("photo tokens", x, image[str(e).rsplit("/", 1)[0]]["tokens"])
        u = path.stem.split("-")[1]
        with np.load(next((home / "wp09-descriptors/cache").glob(f"*/nonastreda/{u}.npz"))) as f:
            for i, e in enumerate(f["ids"]):
                if str(f["force_hash"][i]):
                    note("descriptors", f["absolute"][i], force[str(e).rsplit("/", 1)[0]]["absolute"])
                    note("joint descriptors", f["joint"][i], force[str(e).rsplit("/", 1)[0]]["joint"])
    out = dict(passes=n, largest_difference=worst)
    (ROOT / "docs/audit/features-check.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("part", choices=("force", "image", "text", "check"))
    a.add_argument("--threads", type=int, default=2)
    x = a.parse_args()
    torch.set_num_threads(x.threads)
    dict(force=extract_force, image=extract_image, text=extract_text, check=check)[x.part]()
