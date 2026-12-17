"""Opt-in download of complete public MS COCO 2017 validation inputs."""
import argparse
import contextlib
import fcntl
import json
import os
import re
import sys
import tempfile
import time
import zipfile
import zlib
from pathlib import Path

from spatial_ig.download import download_file
from .stimuli import atomic_bytes
from .confirmation import sha_file

BASE = "https://images.cocodataset.org"
ANNOTATION = "annotations/instances_val2017.json"


def _download(url, path):
    for attempt in range(3):
        try:
            return download_file(url, path)
        except (RuntimeError, OSError) as error:
            if attempt == 2:
                raise
            print(f"Download interrupted ({error}); retrying from cached partial file.", file=sys.stderr)
            time.sleep(2 ** attempt)


def _publish_member(root, archive, name):
    # All names originate from our whitelist or validated numeric COCO IDs.
    info = archive.getinfo(name)
    path = root / name
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Output escapes COCO cache: {path}")
    if path.exists():
        raw = path.read_bytes()
        if len(raw) == info.file_size and zlib.crc32(raw) == info.CRC:
            return path
        raise ValueError(f"Existing {path} differs from official ZIP. Choose a new cache or move the mismatched file.")
    raw = archive.read(info)  # zipfile checks the member CRC.
    atomic_bytes(path, raw)
    return path


@contextlib.contextmanager
def _source(root, relname):
    path = root / "downloads" / relname.rsplit("/", 1)[-1]
    _download(f"{BASE}/{relname}", path)
    try:
        with zipfile.ZipFile(path) as archive:
            yield archive
    except zipfile.BadZipFile as error:
        # Preserve corrupt bytes for inspection; the next invocation can refetch them.
        with tempfile.NamedTemporaryFile(prefix=path.name+".invalid-", dir=path.parent, delete=False) as fp:
            quarantine = Path(fp.name)
        os.replace(path, quarantine)
        raise ValueError(f"Invalid ZIP was moved to {quarantine}. Re-run the command to download a fresh archive.") from error


def populate(root, expected_count=5000):
    root = Path(root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root/".endpoint-coco-download.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        print("Preparing official COCO 2017 validation annotations ...", flush=True)
        with _source(root, "annotations/annotations_trainval2017.zip") as archive:
            registry = _publish_member(root, archive, ANNOTATION)
        doc = json.loads(registry.read_bytes())
        filenames = [image["file_name"] for image in doc["images"]]
        if (len(filenames) != expected_count or len(set(filenames)) != len(filenames) or
            any(not re.fullmatch(r"\d{12}\.jpg", name) for name in filenames)):
            raise ValueError("COCO registry has invalid or unexpected validation image names.")
        print(f"Preparing {expected_count} validation JPEG files ...", flush=True)
        with _source(root, "zips/val2017.zip") as archive:
            for i, name in enumerate(sorted(filenames), 1):
                _publish_member(root, archive, "val2017/" + name)
                if i % 500 == 0:
                    print(f"Verified {i}/{expected_count}", flush=True)
        result = {"image_count": len(filenames), "registry_sha256": sha_file(registry),
                  "archive_sha256": {name:sha_file(root/"downloads"/name)
                  for name in ("val2017.zip", "annotations_trainval2017.zip")}}
        atomic_bytes(root/"endpoint_coco_receipt.json", json.dumps(result, indent=2).encode()+b"\n")
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="local COCO cache (allow about 2 GB free)")
    args = parser.parse_args()
    result = populate(args.root)
    print(f"Complete: {result['image_count']} JPEGs at {args.root.resolve()}", flush=True)


if __name__ == "__main__":
    main()
