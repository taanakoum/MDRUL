"""RUCHE_RUNBOOK.md against the scripts and the registry: every command can be printed, costs what the page says, and every arm is in its table."""
import csv
import importlib.util
import itertools
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEXT = (ROOT / "RUCHE_RUNBOOK.md").read_text(encoding="utf8")
LATER = {"configs/placement.yaml", "experiments/locked.json"}  # made on the way


def bash():
    git = shutil.which("git")
    here = [p / "bin/bash.exe" for p in Path(git).parents] if os.name == "nt" and git else []  # the bash of Windows itself is another system
    return next((str(p) for p in here if p.exists()), None if os.name == "nt" else shutil.which("bash"))


def blocks(kind):
    return re.findall(rf"^```{kind}\n(.*?)^```", TEXT, re.S | re.M)


def commands():
    """Every call of a submit script in a block or between backticks, without comments and without --go."""
    found = re.findall(r"^bash slurm/\w*submit\.sh [^#\n]*", "\n".join(blocks("bash")), re.M) + re.findall(r"`(bash slurm/\w*submit\.sh [^`]*)`", TEXT)
    return sorted({c.replace("--go", "").strip() for c in found})


def names(cell):
    """`t_{ar,flow}_{on,off}` stands for four arms."""
    out = []
    for word in re.findall(r"`([^`]+)`", cell):
        parts = re.split(r"\{([^}]*)\}", word)
        out += ["".join(p) for p in itertools.product(*(p.split(",") if i % 2 else [p] for i, p in enumerate(parts)))]
    return out


@unittest.skipUnless(bash(), "needs bash")
class Commands(unittest.TestCase):
    def ask(self, wanted, card="v100"):
        """What the scripts print, in a folder that has only them and a placement made up here. Nothing is submitted: --go is never given."""
        with tempfile.TemporaryDirectory() as d:
            shutil.copytree(ROOT / "slurm", Path(d) / "slurm")
            (Path(d) / "configs").mkdir()
            (Path(d) / "configs/placement.yaml").write_text(f"places:\n  P4: {card}\n  P7b: cpu\nworkers:\n  {card}: 4\nmps:\n  {card}: true\n", newline="\n")
            subprocess.run(["git", "init", "-q"], cwd=d, check=True)
            one = lambda c: subprocess.run([bash(), "-c", c], cwd=d, capture_output=True, text=True)  # noqa: E731
            with ThreadPoolExecutor(4) as pool:
                return dict(zip(wanted, pool.map(one, wanted)))

    def test_every_command_can_be_printed(self):
        wanted = commands()
        self.assertGreater(len(wanted), 40)
        for c, got in self.ask(wanted).items():
            with self.subTest(c):
                self.assertEqual((got.returncode, got.stderr), (0, ""))
                self.assertIn("nothing was submitted", got.stdout)

    def test_costs(self):
        rows = dict(re.findall(r"^\| `(bash slurm/[^`]+)` \| (\d+ (?:GPU|core)-hours?) \|$", TEXT, re.M))
        used = {tuple(c.split()[1:3]) for c in commands()}
        self.assertEqual(used - {tuple(c.split()[1:3]) for c in rows}, {("slurm/v3_submit.sh", s) for s in ()})   # each kind of step is in the table
        for c, got in self.ask(list(rows)).items():
            with self.subTest(c):
                self.assertRegex(got.stdout, rf"cost:.*at most {rows[c].removesuffix('s')}")
        first = list(rows)[:6]
        total = {u: sum(int(rows[c].split()[0]) for c in first if u in rows[c]) for u in ("GPU", "core")}
        self.assertIn(f"**{total['GPU']} GPU-hours and {total['core']} core-hours**", TEXT)

    def test_a_training_on_the_other_card(self):
        got = self.ask(["bash slurm/v3_submit.sh train 4 24 --wave 1", "bash slurm/v3_submit.sh train 5 24 --wave 1"], "a100")
        self.assertEqual([g.returncode for g in got.values()], [0, 2])

    def test_blocks_are_bash(self):
        for b in blocks("bash"):
            with self.subTest(b[:60]):
                got = subprocess.run([bash(), "-n"], input=b.encode(), capture_output=True)
                self.assertEqual((got.returncode, got.stderr), (0, b""))


class Names(unittest.TestCase):
    def test_every_arm_is_listed_once_with_its_wave(self):
        listed = {}
        for cell, wave in re.findall(r"^\| [^|]+ \| ([^|]+) \| (\d) \|$", TEXT, re.M):
            for a in names(cell):
                self.assertNotIn(a, listed)
                listed[a] = int(wave)
        with (ROOT / "experiments/jobs.csv").open(encoding="utf8", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(listed, {r["arm"]: int(r["wave"]) for r in rows})
        self.assertIn(f"**{len(listed)}** different ones", TEXT)
        self.assertIn(f"**{len(rows):,}** with seed 0", TEXT)

    def test_modules_and_files_exist(self):
        for m in set(re.findall(r"python -B -m ([\w.]+)", TEXT)) - {"wp09.prefetch"}:  # that one is in the submodule
            self.assertIsNotNone(importlib.util.find_spec(m), m)
        self.assertTrue((ROOT / "vendor/hmm_model/wp09/prefetch.py").exists())
        for p in set(re.findall(r"(?<![\w/.-])((?:scripts|slurm|docs|configs|experiments|v3|v21|tests|vendor)/[\w./-]*\w\.\w+)", TEXT)) - LATER:
            self.assertTrue((ROOT / p).exists(), p)


if __name__ == "__main__":
    unittest.main()
