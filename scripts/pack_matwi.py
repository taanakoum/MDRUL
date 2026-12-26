"""Packs what the frozen encoders need from MATWI: the two force windows of every recording, the square around the tool of every
photo, and the two published tables. The 18 GB release stays on the laptop.

  python -B scripts/pack_matwi.py        writes <raw_root>/transfer/mdrul-matwi.tar and its .sha256

MATWI's licence is not confirmed (PLAN.md): this pack is for the owner's own account on the cluster and may not be passed on."""
import hashlib
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
from data.features import raw  # noqa: E402
from v21.matwi.features import VERSION, folder, released  # noqa: E402


def main():
    names, out = ["sets.csv", "labels.csv", *(f"{p}-{u}.{e}" for u in sorted(released()) for p, e in (("windows", "npz"), ("squares", "zip")))], raw().parents[2] / "transfer/mdrul-matwi.tar"
    gone = [n for n in names if not (folder() / n).exists()]
    if gone:
        raise SystemExit(f"not extracted yet: {gone}")
    if out.exists():
        raise SystemExit(f"{out} exists already; move it away to build a new one")
    with tarfile.open(out, "w") as tar:
        for n in names:
            tar.add(folder() / n, f"cache/features/{VERSION}/{n}")
    with out.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    Path(f"{out}.sha256").write_text(f"{digest}  {out.name}\n", encoding="utf8", newline="\n")
    print(f"{len(names)} files, {out.stat().st_size / 2**20:.0f} MB: {out}")


if __name__ == "__main__":
    main()
