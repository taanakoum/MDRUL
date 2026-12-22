"""Write manifest.json: the pinned identities this project depends on. Verifies before it writes.

  python -B scripts/build_manifest.py          write
  python -B scripts/build_manifest.py --check  compare with the committed file
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / "vendor/hmm_model"
PIN = "07de0dcc3abff3b0c3a0c353fd43a8be20f299fc"
LATER = "d82e40c6a5139d23ce4cfd6306f29e5dbdb1b22e"  # read with `git show`, never checked out
RELEASE = "ac0d595d6273a04d3004056e5a62db24691516a9fdffbdff752efdd562951c40"
SCORING = ("wp09/score.py", "wp09/recompute.py", "wp09/train.py", "wp07_repair/warning.py", "wp05/pilot.py",
           "wp05/replay.py", "configs/wp09.json", "configs/encoders.json")
LATER_FILES = ("labelsets/nonastreda-wear-v1/overlay/inputs.non-gap-v1.json",
               "labelsets/nonastreda-wear-v1/overlay/targets.non-gap-v1.json",
               "labelsets/nonastreda-wear-v1/overlay/targets.non-gap-v1.iso.json",
               "labelsets/nonastreda-wear-v1/wear.json", "labelsets/nonastreda-loto-v1/folds.json",
               "wp09/maintenance_log.py", "rca_analysis/a1rw_posthoc.py")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def git(*args):
    return subprocess.run(["git", "-C", str(SUB), *args], check=True, capture_output=True).stdout


def build():
    head = git("rev-parse", "HEAD").decode().strip()
    if head != PIN:
        raise SystemExit(f"submodule is at {head}, expected {PIN}")
    if git("status", "--porcelain").strip():
        raise SystemExit("submodule has local changes; it is read-only")
    current = json.loads((SUB / "artifacts/wp01/CURRENT.json").read_bytes())
    if current["release"] != RELEASE:
        raise SystemExit("WP01 release differs from the registered one")
    folder = SUB / "artifacts/wp01/releases" / RELEASE
    raw = (folder / "release.json").read_bytes()
    if sha(raw) != current["manifest_sha256"]:
        raise SystemExit("release.json fails its checksum. The hashes are of CRLF bytes: check the submodule out "
                         "with core.autocrlf=true (README, 'Line endings').")
    files = json.loads(raw)["files"]
    bad = [n for n, d in files.items() if sha((folder / n).read_bytes()) != d]
    if bad:
        raise SystemExit(f"release files fail their checksums: {bad[:3]}")
    encoders = json.loads((SUB / "configs/encoders.json").read_bytes())["encoders"]
    return dict(
        hmm_model=dict(url="https://github.com/taanakoum/HMM-model", path="vendor/hmm_model", commit=PIN),
        wp01_release=dict(id=RELEASE, manifest_sha256=current["manifest_sha256"], files_verified=len(files)),
        encoders=encoders,
        source_files_sha256={p: sha((SUB / p).read_bytes()) for p in SCORING},
        later_reference=dict(commit=LATER, use="labels, folds, synthetic text and existing filter; read with git show",
                             files_sha256={p: sha(git("show", f"{LATER}:{p}")) for p in LATER_FILES}),
        guide_sha256=sha((ROOT / "docs/guide/Project14_MDRUL_Implementation_Guide.md").read_bytes()
                         .replace(b"\r\n", b"\n")),
    )


def main():
    text = json.dumps(build(), indent=1) + "\n"
    dest = ROOT / "manifest.json"
    if "--check" in sys.argv:
        same = dest.read_text(encoding="utf8") == text
        print("manifest matches" if same else "manifest differs")
        raise SystemExit(0 if same else 1)
    dest.write_text(text, encoding="utf8", newline="\n")
    print("wrote", dest)


if __name__ == "__main__":
    main()
