"""Restore the public MCEq database using its pinned URL, size and SHA-256."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def matches(path, metadata):
    return (path.is_file() and path.stat().st_size == metadata["bytes"]
            and checksum(path) == metadata["sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Verify without network access")
    args = parser.parse_args()
    metadata = json.loads((ROOT / "data/mceq_manifest.json").read_text(encoding="utf-8"))
    path = (ROOT / metadata["path"]).resolve()
    if not path.is_relative_to((ROOT / "data/mceq").resolve()):
        raise SystemExit("Manifest target must stay inside data/mceq")
    if matches(path, metadata):
        print(f"PASS: {metadata['path']} ({metadata['bytes']:,} bytes)")
        return
    if args.check_only:
        raise SystemExit("Database missing or checksum mismatch")
    if path.exists():
        raise SystemExit("Existing database has a different checksum; preserve or rename it before downloading")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    if temporary.exists():
        raise SystemExit(f"Partial download exists: {temporary}; inspect or remove it before retrying")
    print(f"Downloading {metadata['bytes']:,} bytes from {metadata['url']}")
    with urlopen(metadata["url"], timeout=120) as response, temporary.open("xb") as stream:
        for chunk in iter(lambda: response.read(1024 * 1024), b""):
            stream.write(chunk)
    if not matches(temporary, metadata):
        raise SystemExit(f"Downloaded file failed integrity checks: {temporary}")
    temporary.replace(path)
    print(f"PASS: restored {metadata['path']}")


if __name__ == "__main__":
    main()
