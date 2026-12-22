"""Pinned identities: the committed manifest matches the submodule, the release and the later label files."""
import json
import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.build_manifest import LATER, SUB, build, git  # noqa: E402


class Manifest(unittest.TestCase):
    def test_committed_manifest_matches_sources(self):
        self.assertEqual(json.loads((ROOT / "manifest.json").read_text(encoding="utf8")), build())

    def test_later_files_match_the_hashes_registered_in_hmm_model(self):
        overlay = json.loads(git("show", f"{LATER}:configs/wp09.json"))["release_overlay"]["nonastreda"]
        ours = json.loads((ROOT / "manifest.json").read_text(encoding="utf8"))["later_reference"]["files_sha256"]
        for entry in overlay.values():
            self.assertEqual(ours[entry["file"]], entry["sha256"])

    def test_leave_one_tool_out_folds(self):
        folds = json.loads(git("show", f"{LATER}:labelsets/nonastreda-loto-v1/folds.json"))["content"]
        tools = {u for f in folds for u in f["test"]}
        self.assertEqual((len(folds), len(tools)), (10, 10))
        for f in folds:
            self.assertEqual((len(f["train"]), len(f["test"])), (9, 1))
            self.assertFalse(set(f["train"]) & set(f["test"]))
            for r in f["inner"]:
                self.assertFalse(set(r["validation"]) & set(f["test"]))
                self.assertFalse(set(r["validation"]) & set(r["train"]))

    def test_submodule_cannot_be_pushed_and_data_stay_out_of_git(self):
        url = git("remote", "get-url", "--push", "origin").decode()
        self.assertIn("DISABLED", url)
        tracked = subprocess.run(["git", "-C", str(ROOT), "ls-files"], check=True, capture_output=True, text=True).stdout
        self.assertIsNone(re.search(r"(?m)^(paths\.local\.yaml|artifacts/)|\.(pt|npz|mat|safetensors)$", tracked))
        self.assertTrue((SUB / "wp09/score.py").exists())


if __name__ == "__main__":
    unittest.main()
