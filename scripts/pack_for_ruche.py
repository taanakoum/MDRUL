"""Packs the raw files the cluster needs: force recordings, tool photos and chip photos. Workpiece photos stay out (D-006).

  python -B scripts/pack_for_ruche.py        writes <raw_root>/../transfer/mdrul-data.tar.gz and its .sha256
"""
import hashlib
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
from data.features import raw, rid  # noqa: E402
from data.release import inputs  # noqa: E402


def files():
    events = [e for v in inputs("nonastreda", "wear110").values() for e in v]
    photos = [e for e in events if e["kind"] == "inspection" and e["source_id"]]
    return sorted({"forces_xyz_raw.mat", "MANIFEST.json", *(e["source_id"] for e in photos), *(f"chip/{rid(e)}.jpg" for e in photos)})


def main():
    names, out = files(), raw().parents[2] / "transfer/mdrul-data.tar.gz"
    if any(n.startswith("work") for n in names):
        raise ValueError("workpiece photos may not be packed")
    if out.exists():
        raise SystemExit(f"{out} exists already; move it away to build a new one")
    out.parent.mkdir(exist_ok=True)
    with tarfile.open(out, "w:gz", compresslevel=1) as tar:
        for n in names:
            tar.add(raw() / n, f"raw/nonastreda/{n}")
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    Path(f"{out}.sha256").write_text(f"{digest}  {out.name}\n", encoding="utf8", newline="\n")
    print(f"{len(names)} files, {out.stat().st_size / 2**20:.0f} MB: {out}")


if __name__ == "__main__":
    main()
