"""Verified reads of cohorts. Inputs and folds come from one function, outcomes from another; never both together."""
import hashlib
import json
import subprocess
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / "vendor/hmm_model"
INPUT_FIELDS = {"dataset", "tool", "event_id", "kind", "operation", "tau_s", "dt_s", "source_id", "source_hash",
                "capture_ns", "availability_ns", "availability_basis", "clock_version"}


@lru_cache
def manifest():
    return json.loads((ROOT / "manifest.json").read_text(encoding="utf8"))


@lru_cache
def config():
    return yaml.safe_load((ROOT / "configs/datasets.yaml").read_text(encoding="utf8"))


def _checked(data, expected, name):
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"checksum mismatch: {name}")
    return json.loads(data)


class Release:
    """The WP01 release named in manifest.json. Every read is checked against its own file list."""

    def __init__(self):
        m = manifest()["wp01_release"]
        self.root = SUB / "artifacts/wp01/releases" / m["id"]
        self.files = _checked((self.root / "release.json").read_bytes(), m["manifest_sha256"], "release.json")["files"]

    def read(self, name):
        return _checked((self.root / name).read_bytes(), self.files[name], name)["content"]


def later(path):
    """A file of the later HMM-model commit, read without checking that commit out."""
    m = manifest()["later_reference"]
    data = subprocess.run(["git", "-C", str(SUB), "show", f"{m['commit']}:{path}"], check=True,
                          capture_output=True).stdout
    return _checked(data, m["files_sha256"][path], path)


def _read(location):
    where, path = location.split(":", 1)
    if where == "release":
        return Release().read(path)
    value = later(path)
    return value.get("content", value)


def inputs(dataset, cohort="release"):
    """{tool: events in order}. Refuses any field that is not a known input."""
    tools = {}
    for e in _read(config()[dataset]["cohorts"][cohort]["inputs"]):
        if set(e) != INPUT_FIELDS:
            raise ValueError(f"unexpected input fields: {set(e) ^ INPUT_FIELDS}")
        tools.setdefault(e["tool"], []).append(e)
    return tools


def folds(dataset, cohort="release"):
    return _read(config()[dataset]["cohorts"][cohort]["folds"])


def outcomes(dataset, cohort="release"):
    """Labels: {landmarks, tails}. For fit tools and for scoring only; each look goes into docs/EXPOSURE.md."""
    return _read(config()[dataset]["cohorts"][cohort]["targets"])
