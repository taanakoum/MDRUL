"""Runs the pinned WP09 code unchanged. Only file locations are redirected, in memory (PLAN.md C11).

Code is imported from vendor/hmm_model, which is read-only. Feature caches come from a separate checkout of the same
commit (`features_home()`), and every result goes to the folder given by the caller.
"""
import hashlib
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import yaml

from data.release import ROOT, SUB, manifest

HIDDEN = "(errors of test tools are not printed)"


def local():
    return yaml.safe_load((ROOT / "paths.local.yaml").read_text(encoding="utf8"))


def features_home():
    """Checkout of the pinned commit outside the repository. It holds the feature caches and runs the original code."""
    return Path(local()["cache_root"]) / f"wp09-{manifest()['hmm_model']['commit'][:7]}"


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def hide_test_errors(task, message):
    """Training logs of a refit may not show errors on its test tools (CLAUDE.md)."""
    return re.split(r"prediction-tool MAE", message)[0] + HIDDEN if task.endswith("/refit") and \
        "prediction-tool MAE" in message else message


def verify_freeze(freeze, features):
    """WP09's own freeze rule: code is checked in the submodule, artifacts in the feature checkout."""
    f = json.loads(Path(freeze).read_bytes())
    bad = [p for p, h in f["code_sha256"].items() if file_sha(SUB / p) != h]
    bad += [p for p, h in f["artifact_sha256"].items() if file_sha(Path(features) / p) != h]
    if bad:
        raise RuntimeError(f"frozen files changed: {bad[:5]}")
    return file_sha(freeze)


def connect(out, features=None):
    """WP09 modules with every write location under `out`. Applies to the whole process."""
    out = Path(out).resolve()
    features = Path(features or features_home()).resolve()
    if SUB in (out, *out.parents):
        raise ValueError("results may not be written inside the submodule")
    sys.dont_write_bytecode = True
    if str(SUB) not in sys.path:
        sys.path.insert(0, str(SUB))
    from wp09 import paths, recompute, reforecast, score, train

    if Path(train.__file__).resolve().parents[1] != SUB:
        raise RuntimeError(f"wp09 was imported from {train.__file__}, not from the submodule")
    for name, folder in (("DESCRIPTORS", "wp09-descriptors"), ("MULTIMODAL", "wp09-multimodal"),
                         ("MANTIS", "wp09-mantis")):
        setattr(paths, name, features / "artifacts" / folder)
    paths.FREEZE = features / "configs/wp09-freeze.json"
    train.OUT = recompute.FITS = out / "artifacts/wp09/fits"
    train.check_freeze = lambda: verify_freeze(paths.FREEZE, features)
    score.REPORT = out / "artifacts/wp09/score"
    recompute.ROOT = out  # it reads the protocol and the score from here and writes its report here
    original = train.trace if not hasattr(train.trace, "original") else train.trace.original

    def trace(task, message):
        original(task, hide_test_errors(task, message))

    trace.original = original
    train.trace = trace
    (out / "configs").mkdir(parents=True, exist_ok=True)
    protocol = (SUB / "configs/wp09.json").read_bytes()
    copy = out / "configs/wp09.json"
    if not copy.exists() or copy.read_bytes() != protocol:
        copy.write_bytes(protocol)
    return SimpleNamespace(paths=paths, train=train, score=score, recompute=recompute, reforecast=reforecast)


def inputs(wp09, dataset, fold):
    """(fold, series, tails, labels, events) of one outer fold through WP09's own loaders. Tails and labels cover the
    outer-training tools only."""
    wp09.paths.use_all_tool_caches()
    from wp07_repair.inputs import events_for

    split, series, tails, labels = wp09.train.load_outer(dataset, fold)
    return split, series, tails, labels, events_for(dataset, series)


VOLATILE = {"wall_s", "computed_on"}


def differences(a, b, path=""):
    """[(path, relative difference)] over two result trees. Times are skipped; anything not equal in kind is infinite."""
    if isinstance(a, dict) and isinstance(b, dict):
        rows = [(f"{path}/{k}", float("inf")) for k in set(a) ^ set(b) if k not in VOLATILE]
        return rows + [r for k in a if k in b and k not in VOLATILE for r in differences(a[k], b[k], f"{path}/{k}")]
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [r for i, (x, y) in enumerate(zip(a, b)) for r in differences(x, y, f"{path}/{i}")]
    number = (int, float)
    if isinstance(a, number) and isinstance(b, number) and not isinstance(a, bool) and not isinstance(b, bool):
        if a == b or (a != a and b != b):
            return []
        d = abs(a - b) / max(1.0, abs(a))
        return [(path, d if d == d else float("inf"))]
    return [] if type(a) is type(b) and a == b else [(path, float("inf"))]
