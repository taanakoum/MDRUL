"""Packs what V2.1 training reads: the frozen features of Nonastreda and the published label table. No raw recording, photo or
encoder is needed on the cluster, and both computers then train on the same numbers.

  python -B scripts/pack_v21.py        writes <raw_root>/../transfer/mdrul-v21-features.tar and its .sha256
"""
import hashlib
import json
import sys
import tarfile
from io import BytesIO
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
from data.features import VERSION, folder, raw  # noqa: E402


def files():
    """{name in the pack: file}. Workpiece photos and anything made from them are not in this folder (D-006)."""
    out = {f"cache/features/{VERSION}/{p.name}": p for p in sorted(folder().glob("*.npz")) if not p.name.startswith((".", "clauses-part"))}
    return dict(out, **{"data/raw/nonastreda/labels.csv": raw() / "labels.csv"})


def main():
    names, out = files(), raw().parents[2] / "transfer/mdrul-v21-features.tar"
    if out.exists():
        raise SystemExit(f"{out} exists already; move it away to build a new one")
    sums = {n: hashlib.sha256(p.read_bytes()).hexdigest() for n, p in names.items()}
    out.parent.mkdir(exist_ok=True)
    with tarfile.open(out, "w") as tar:
        for n, p in names.items():
            tar.add(p, n)
        listed = json.dumps(sums, indent=1).encode()
        info = tarfile.TarInfo("cache/features/v21-sha256.json")
        info.size = len(listed)
        tar.addfile(info, BytesIO(listed))
    with out.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    Path(f"{out}.sha256").write_text(f"{digest}  {out.name}\n", encoding="utf8", newline="\n")
    print(f"{len(names)} files, {out.stat().st_size / 2**20:.0f} MB: {out}")


if __name__ == "__main__":
    main()
