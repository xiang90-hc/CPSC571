"""Verified, offline entry point for the archived Qwen2.5-VL scorer."""
import hashlib
import json
from pathlib import Path

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
REVISION = "66285546d2b821cf421d4f5eb2576359d3770cd3"
SNAPSHOT_MANIFEST = Path(__file__).with_name("qwen_snapshot.json")
ANSWER_IDS = [48432, 53177]
ADAPTER_SHA256 = "723dcbe086260fd620f31b639b9f31db9157238957f577d5b56eeabb529fa0c1"


def resolve_model_path(model_path):
    """Accept a concrete snapshot directory, or the official name if it is cached."""
    if model_path and str(model_path) != MODEL_ID:
        path = Path(model_path).expanduser().resolve()
        if not path.is_dir():
            raise FileNotFoundError(f"Set MODEL_PATH to the local {MODEL_ID} snapshot: {path}")
        return path
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(MODEL_ID, revision=REVISION, local_files_only=True)).resolve()


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_snapshot(model_path):
    """Read and verify the actual model shards, tokenizer, chat template and configs."""
    snapshot = resolve_model_path(model_path)
    raw = SNAPSHOT_MANIFEST.read_bytes()
    manifest = json.loads(raw)
    if (manifest["model_id"], manifest["revision"]) != (MODEL_ID, REVISION):
        raise RuntimeError("The bundled checkpoint manifest identifies an unexpected model.")
    for name, record in manifest["files"].items():
        path = snapshot / name
        if not path.is_file():
            raise FileNotFoundError(f"Incomplete local Qwen snapshot; missing {path}")
        if path.stat().st_size != record["bytes"] or _sha256(path) != record["sha256"]:
            raise RuntimeError(f"Checkpoint contents differ from {MODEL_ID}@{REVISION}: {name}")

    # Some Transformers loaders prioritize sidecar overrides and single-file weights.
    # Reject only files that can supersede the verified model, tokenizer or template.
    overrides = ("model.safetensors", "adapter_config.json", "chat_template.jinja",
                 "chat_templates", "processor_config.json", "added_tokens.json",
                 "special_tokens_map.json", "video_preprocessor_config.json")
    extra = [n for n in overrides if (snapshot / n).exists()]
    if extra:
        raise ValueError(f"Snapshot contains unregistered processor/weight overrides: {extra}")
    return {"model_id": MODEL_ID, "revision": REVISION,
            "manifest_sha256": hashlib.sha256(raw).hexdigest(),
            "files_sha256": {name: item["sha256"] for name, item in manifest["files"].items()}}


def make_scorer(model_path):
    """Production scoring uses the same FP32, SDPA math and MRoPE as the dev run."""
    import torch
    from spatial_ig import model as implementation

    if not torch.cuda.is_available():
        raise RuntimeError("No visible CUDA GPU. Run the scoring stage in a Bouchet GPU allocation.")
    if _sha256(Path(implementation.__file__)) != ADAPTER_SHA256:
        raise RuntimeError("The loaded spatial_ig/model.py differs from the frozen development adapter.")
    snapshot = resolve_model_path(model_path)
    identity = verify_snapshot(snapshot)
    torch.manual_seed(42)
    torch.set_num_threads(2)
    scorer = implementation.QwenScorer({
        "model_id": str(snapshot), "revision": REVISION, "device": "cuda",
        "dtype": "float32", "image_size": 448, "answer_positive": "above",
        "answer_negative": "below", "local_files_only": True, "math_sdpa": True,
    })
    if scorer.answer_ids != ANSWER_IDS or scorer.n_tokens != 256 or scorer.hidden_size != 2048:
        raise RuntimeError("Unexpected answer tokens or visual representation for the frozen checkpoint.")
    scorer.endpoint_snapshot_config_sha256 = identity["files_sha256"]["config.json"]
    scorer.endpoint_model_identity = dict(identity, adapter_sha256=ADAPTER_SHA256,
                                         torch=str(torch.__version__), transformers="4.57.1",
                                         dtype="float32", answer_ids=list(scorer.answer_ids))
    return scorer
