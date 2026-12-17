"""Downloads official data assets; never executes downloaded dataset code."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import tarfile
import urllib.request
import zipfile

COCO_ANNOTATIONS_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
COCO_IMAGE_BASE = "http://images.cocodataset.org/val2017/"
# These IDs are from the authors' dataset_zoo/aro_datasets.py, inspected 2026-10-30.
WHATSUP_ASSETS = {
    "A": {
        "json": "controlled_images_dataset.json", "directory": "controlled_images",
        "json_id": "1ap8mmmpQjLIjPGuplkpBgc1hoEHCj4hm",
        "archive_id": "19KGYVQjrV3syb00GgcavB2nZTW5NXX0H",
    },
    "B": {
        "json": "controlled_clevr_dataset.json", "directory": "controlled_clevr",
        "json_id": "1unNNosLbdy9NDjgj4l8fsQP3WiAAGA6z",
        "archive_id": "13jdBpg8t3NqW3jrL6FK8HO93vwsUjDxG",
    },
}


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(url: str, destination: str | Path) -> Path:
    """Atomic download with HTTP Range resume and size validation when available."""
    destination = Path(destination).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and destination.stat().st_size:
        return destination
    partial = destination.with_name(destination.name + ".part")
    offset = partial.stat().st_size if partial.exists() else 0
    headers = {"User-Agent": "spatial-path-ig/1.0 (research data preparation)"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            resumed = response.status == 206 and offset > 0
            mode = "ab" if resumed else "wb"
            expected = response.headers.get("Content-Length")
            received = 0
            with partial.open(mode) as stream:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    stream.write(chunk)
                    received += len(chunk)
            if expected is not None and received != int(expected):
                raise OSError(f"Incomplete download: received {received}, expected {expected}")
        if not partial.stat().st_size:
            raise OSError("Empty download")
        os.replace(partial, destination)
    except Exception as error:
        raise RuntimeError(f"Could not download {url} to {destination}. "
                           "Retry the preparation job, or place the official file at this path. "
                           f"Original error: {error}") from error
    return destination


def _safe_target(root: Path, name: str) -> Path:
    target = (root / name).resolve()
    if not target.is_relative_to(root.resolve()):
        raise ValueError(f"Unsafe archive member: {name}")
    return target


def safe_extract_tar(archive: str | Path, destination: str | Path) -> None:
    """Extract only ordinary files/directories, rejecting paths and links escaping root."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as container:
        for member in container.getmembers():
            target = _safe_target(destination, member.name)
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                target.parent.mkdir(parents=True, exist_ok=True)
                source = container.extractfile(member)
                if source is None:
                    raise ValueError(f"Unreadable archive member {member.name}")
                with source, target.open("wb") as stream:
                    shutil.copyfileobj(source, stream)
            else:
                raise ValueError(f"Unsupported archive member (link/device): {member.name}")


def ensure_coco_annotations(config: dict) -> Path:
    root = Path(config.get("root", "data/raw/coco")).expanduser()
    annotation = Path(config.get("annotations", root / "annotations/instances_val2017.json")).expanduser()
    if annotation.is_file():
        return annotation
    if not config.get("download", True):
        raise FileNotFoundError(f"Missing COCO annotation file: {annotation}")
    archive = download_file(config.get("annotations_url", COCO_ANNOTATIONS_URL),
                            root / "downloads/annotations_trainval2017.zip")
    with zipfile.ZipFile(archive) as container:
        member = "annotations/instances_val2017.json"
        annotation.parent.mkdir(parents=True, exist_ok=True)
        temporary = annotation.with_suffix(".json.part")
        with container.open(member) as source, temporary.open("wb") as stream:
            shutil.copyfileobj(source, stream)
        os.replace(temporary, annotation)
    return annotation


def ensure_coco_image(config: dict, image: dict) -> Path:
    root = Path(config.get("root", "data/raw/coco")).expanduser()
    image_root = Path(config.get("images", root / "val2017")).expanduser()
    filename = image["file_name"]
    if Path(filename).name != filename:
        raise ValueError(f"Unexpected COCO filename: {filename}")
    destination = image_root / filename
    if destination.is_file():
        return destination
    if not config.get("download", True):
        raise FileNotFoundError(f"Missing COCO image: {destination}")
    return download_file(config.get("image_base_url", COCO_IMAGE_BASE).rstrip("/") + "/" + filename, destination)


def _gdrive_file(file_id: str, destination: Path) -> Path:
    if destination.is_file() and destination.stat().st_size:
        return destination
    try:
        import gdown
    except ImportError as error:
        raise RuntimeError("What'sUp auto-download needs gdown. Install the package requirements.") from error
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    try:
        result = gdown.download(id=file_id, output=str(partial), quiet=False, resume=True)
        if result is None or not partial.is_file() or partial.stat().st_size == 0:
            raise OSError("Google Drive did not return a data file")
        os.replace(partial, destination)
    except Exception as error:
        raise RuntimeError(
            f"What'sUp download failed for {destination.name}. Google Drive can impose a quota. "
            "Download the authors' file manually into the configured whatsup.root and rerun, "
            "or use the explicit pairs_csv import described in docs/DATA.md. "
            f"Original error: {error}") from error
    return destination


def ensure_whatsup(config: dict) -> dict[str, Path]:
    root = Path(config.get("root", "data/raw/whatsup")).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    annotations = {}
    for subset in config.get("subsets", ["A", "B"]):
        if subset not in WHATSUP_ASSETS:
            raise ValueError(f"Unknown What'sUp subset {subset!r}; supported: A, B")
        asset = WHATSUP_ASSETS[subset]
        annotation = root / asset["json"]
        image_dir = root / asset["directory"]
        if not annotation.is_file():
            if not config.get("download", True):
                raise FileNotFoundError(f"Missing What'sUp annotations: {annotation}")
            _gdrive_file(asset["json_id"], annotation)
        # Parse immediately: HTML/Drive quota pages must not pass as cached JSON.
        with annotation.open(encoding="utf-8") as stream:
            items = json.load(stream)
            if not isinstance(items, list):
                raise ValueError(f"Unexpected What'sUp annotation format: {annotation}")
        def present(item):
            recorded = Path(item["image_path"])
            candidates = [root / recorded]
            if recorded.parts and recorded.parts[0] == "data":
                candidates.append(root / Path(*recorded.parts[1:]))
            return any(path.is_file() for path in candidates)
        # Checking every annotated image makes reruns recover an interrupted extraction.
        if not all(present(item) for item in items):
            if not config.get("download", True):
                raise FileNotFoundError(f"Missing What'sUp images: {image_dir}")
            archive = _gdrive_file(asset["archive_id"], root / "downloads" / (asset["directory"] + ".tar.gz"))
            safe_extract_tar(archive, root)
        annotations[subset] = annotation
    return annotations


def download_assets(cfg: dict) -> dict:
    """Prepare metadata/images for enabled datasets. COCO JPEGs are fetched on selection."""
    result = {}
    if cfg.get("kind") == "shapes":
        return result
    if cfg.get("coco", {}).get("enabled", True):
        path = ensure_coco_annotations(cfg.get("coco", {}))
        result["coco_annotations"] = {"path": str(path), "sha256": sha256_file(path)}
    wc = cfg.get("whatsup", {})
    if wc.get("enabled", True) and not wc.get("pairs_csv"):
        result["whatsup_annotations"] = {
            key: {"path": str(path), "sha256": sha256_file(path)}
            for key, path in ensure_whatsup(wc).items()
        }
    return result
