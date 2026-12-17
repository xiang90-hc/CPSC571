"""Frozen Qwen2.5-VL scoring with differentiable post-merger visual features.

API verified against transformers v4.57.1 modeling_qwen2_5_vl.py:
https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py

Injection mirrors the official model's masked_scatter of visual features into
input embeddings. Explicit official MRoPE position IDs avoid mutable rope caches.
The vision transformer runs only when encoding a real image, never at IG points.
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps
import torch

PINNED_TRANSFORMERS = "4.57.1"


@dataclass
class PromptContext:
    inputs: dict[str, torch.Tensor]
    text_embeddings: torch.Tensor
    image_mask: torch.Tensor
    position_ids: torch.Tensor
    question: str
    image_path: str


class QwenScorer:
    """One image, one question, and one GPU. Not a generation/accuracy evaluator.

    ``score`` is log P(answer_positive) - log P(answer_negative) at the first
    assistant token. Both candidate answers must be exactly one token. Inputs
    containing multiple images/videos and sharded device maps are unsupported.
    """

    def __init__(self, model_config: dict[str, Any]):
        import transformers
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        if transformers.__version__ != PINNED_TRANSFORMERS:
            raise RuntimeError(
                f"This adapter is validated for transformers=={PINNED_TRANSFORMERS}; "
                f"found {transformers.__version__}. Use the supplied environment."
            )
        self.config = dict(model_config)
        self.model_id = str(model_config.get("model_id", model_config.get("name", model_config.get("id", "Qwen/Qwen2.5-VL-3B-Instruct"))))
        self.revision = str(model_config.get("revision", "main"))
        self.device = torch.device(model_config.get("device", "cuda"))
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("Qwen GPU run requires CUDA. Submit through Slurm; use backend=mock only for CPU pipeline checks.")
        self.image_size = int(model_config.get("image_size", 448))
        if self.image_size <= 0 or self.image_size % 28:
            raise ValueError("image_size must be a positive multiple of 28, e.g. 448 or 392.")
        dtype_name = str(model_config.get("dtype", "bfloat16"))
        aliases = {"bf16": torch.bfloat16, "bfloat16": torch.bfloat16,
                   "fp32": torch.float32, "float32": torch.float32,
                   "fp16": torch.float16, "float16": torch.float16}
        if dtype_name not in aliases:
            raise ValueError(f"Unsupported dtype: {dtype_name}")
        self.dtype = aliases[dtype_name]
        if self.device.type == "cpu" and self.dtype != torch.float32:
            raise ValueError("CPU Qwen runs require dtype=float32; the supplied mock backend is much smaller.")
        local_only = bool(model_config.get("local_files_only", False))
        self.processor = AutoProcessor.from_pretrained(
            self.model_id, revision=self.revision, local_files_only=local_only,
            min_pixels=self.image_size**2, max_pixels=self.image_size**2,
            use_fast=False, trust_remote_code=False,
        )
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.model_id, revision=self.revision, local_files_only=local_only,
            torch_dtype=self.dtype, attn_implementation="sdpa",
            trust_remote_code=False,
        ).to(self.device).eval()
        self.model.requires_grad_(False)
        self.model.config.use_cache = False
        self.model.config.text_config.use_cache = False
        self.n_tokens = (self.image_size // 28) ** 2
        self.hidden_size = int(self.model.config.text_config.hidden_size)
        if int(self.model.config.vision_config.spatial_merge_size) != 2 or int(self.model.config.vision_config.patch_size) != 14:
            raise RuntimeError("This adapter expects Qwen2.5-VL patch_size=14 and spatial_merge_size=2.")
        self.positive = str(model_config.get("answer_positive", "left"))
        self.negative = str(model_config.get("answer_negative", "right"))
        self.answer_ids = []
        for answer in (self.positive, self.negative):
            ids = self.processor.tokenizer.encode(answer, add_special_tokens=False)
            if len(ids) != 1:
                raise ValueError(f"Candidate {answer!r} tokenizes as {ids}; one-token scoring requires exactly one token.")
            self.answer_ids.append(ids[0])
        if self.answer_ids[0] == self.answer_ids[1]:
            raise ValueError("Positive and negative answer token IDs must differ.")
        # Force SDPA's mathematical implementation for stable input gradients;
        # FlashAttention is not needed for these short sequences.
        self.math_sdpa = bool(model_config.get("math_sdpa", True))

    def _attention_context(self):
        if self.device.type == "cuda" and self.math_sdpa:
            from torch.nn.attention import SDPBackend, sdpa_kernel
            return sdpa_kernel(backends=[SDPBackend.MATH])
        return nullcontext()

    def _image(self, image_path: str | Path) -> Image.Image:
        with Image.open(image_path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            # Shared deterministic letterboxing for real images. Generated images
            # already have the target size and therefore remain unchanged.
            return ImageOps.pad(image, (self.image_size, self.image_size),
                                method=Image.Resampling.LANCZOS, color=(128, 128, 128))

    def _validate_grid(self, grid: torch.Tensor) -> None:
        expected = [1, self.image_size // 14, self.image_size // 14]
        if grid.shape != (1, 3) or grid[0].detach().cpu().tolist() != expected:
            raise RuntimeError(f"Unexpected image grid {grid.detach().cpu().tolist()}, expected {[expected]}.")

    def encode_image(self, image_path: str | Path) -> torch.Tensor:
        """Return detached [N,D] FP32 CPU features in raster token order."""
        pixels = self.processor.image_processor(images=[self._image(image_path)], return_tensors="pt")
        pixels = {key: value.to(self.device) for key, value in pixels.items() if isinstance(value, torch.Tensor)}
        self._validate_grid(pixels["image_grid_thw"])
        # no_grad, not inference_mode: cached tensors must be usable in later
        # autograd graphs. Official get_image_features returns one tensor/image.
        with torch.no_grad(), self._attention_context():
            features = self.model.get_image_features(
                pixel_values=pixels["pixel_values"], image_grid_thw=pixels["image_grid_thw"])
            if not isinstance(features, (tuple, list)) or len(features) != 1:
                raise RuntimeError("Unexpected get_image_features output; check pinned Transformers version.")
            h = features[0].detach().float().cpu().contiguous()
        if h.shape != (self.n_tokens, self.hidden_size) or not torch.isfinite(h).all():
            raise RuntimeError(f"Invalid visual features: shape={tuple(h.shape)}")
        return h

    def prepare_prompt(self, image_path: str | Path, question: str) -> PromptContext:
        messages = [{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": str(question)}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        # Ensure standalone candidate IDs also represent continuations at this
        # assistant boundary. A token merging across that boundary would break F.
        prefix_ids = self.processor.tokenizer.encode(text, add_special_tokens=False)
        for answer, answer_id in zip((self.positive, self.negative), self.answer_ids):
            continuation = self.processor.tokenizer.encode(text + answer, add_special_tokens=False)
            if continuation != prefix_ids + [answer_id]:
                raise RuntimeError(f"Candidate {answer!r} changes tokenization at the assistant boundary.")
        processed = self.processor(text=[text], images=[self._image(image_path)],
                                   padding=False, return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in processed.items() if isinstance(value, torch.Tensor)}
        self._validate_grid(inputs["image_grid_thw"])
        image_mask = inputs["input_ids"] == int(self.model.config.image_token_id)
        if inputs["input_ids"].shape[0] != 1 or int(image_mask.sum()) != self.n_tokens:
            raise RuntimeError("Prompt must contain exactly one image with the configured number of tokens.")
        with torch.no_grad():
            text_embeddings = self.model.get_input_embeddings()(inputs["input_ids"]).detach()
            position_ids, _ = self.model.model.get_rope_index(
                input_ids=inputs["input_ids"], image_grid_thw=inputs["image_grid_thw"],
                attention_mask=inputs.get("attention_mask"))
        return PromptContext(inputs, text_embeddings, image_mask, position_ids.detach(),
                             str(question), str(image_path))

    def score(self, H: torch.Tensor, context: PromptContext) -> torch.Tensor:
        """Differentiable scalar F. Keeps H's graph across device/dtype casts."""
        if H.shape != (self.n_tokens, self.hidden_size):
            raise ValueError(f"Expected H shape {(self.n_tokens, self.hidden_size)}, got {tuple(H.shape)}.")
        h = H.to(device=self.device, dtype=context.text_embeddings.dtype)
        image_mask = context.image_mask.unsqueeze(-1).expand_as(context.text_embeddings)
        embeds = context.text_embeddings.masked_scatter(image_mask, h)
        with self._attention_context():
            outputs = self.model(
                inputs_embeds=embeds, position_ids=context.position_ids,
                attention_mask=context.inputs.get("attention_mask"),
                use_cache=False, return_dict=True, logits_to_keep=1,
            )
            logits = outputs.logits[0, -1].float()
            score = logits[self.answer_ids[0]] - logits[self.answer_ids[1]]
        return score

    def normal_score(self, context: PromptContext) -> float:
        """Reference ordinary image forward, including the real vision encoder."""
        with torch.no_grad(), self._attention_context():
            output = self.model(**context.inputs, use_cache=False, return_dict=True, logits_to_keep=1)
            logits = output.logits[0, -1].float()
            return float((logits[self.answer_ids[0]] - logits[self.answer_ids[1]]).cpu())

    def metadata(self) -> dict[str, Any]:
        import transformers
        return {
            "backend": "qwen", "model_id": self.model_id,
            "requested_revision": self.revision,
            "resolved_revision": getattr(self.model.config, "_commit_hash", None),
            "transformers": transformers.__version__, "torch": torch.__version__,
            "dtype": str(self.dtype), "device": str(self.device),
            "image_size": self.image_size, "n_visual_tokens": self.n_tokens,
            "hidden_size": self.hidden_size, "answer_positive": self.positive,
            "answer_negative": self.negative, "answer_token_ids": self.answer_ids,
            "score_definition": "first_token_logit_positive_minus_negative",
            "injection": "post_merger_raster_features_into_inputs_embeds_with_official_mrope",
            "math_sdpa": self.math_sdpa,
        }

    def close(self) -> None:
        del self.model
        if self.device.type == "cuda":
            torch.cuda.empty_cache()


class MockScorer:
    """Small differentiable image function for plumbing tests, NOT a VLM.

    Its scores are explicitly tagged MOCK in metadata. Never use its outputs as
    experimental evidence. The function has nonlinear token interactions so IG
    and patching exercise autograd instead of returning fabricated constants.
    """

    def __init__(self, model_config: dict[str, Any] | None = None):
        self.config = dict(model_config or {})
        self.device = torch.device("cpu")
        self.image_size = int(self.config.get("image_size", 448))
        self.grid_size = self.image_size // 28
        self.n_tokens = self.grid_size**2
        self.hidden_size = 3
        self.positive = str(self.config.get("answer_positive", "left"))
        self.negative = str(self.config.get("answer_negative", "right"))

    def encode_image(self, image_path: str | Path) -> torch.Tensor:
        with Image.open(image_path) as source:
            image = ImageOps.pad(source.convert("RGB"), (self.image_size, self.image_size),
                                 method=Image.Resampling.LANCZOS, color=(128, 128, 128))
            small = image.resize((self.grid_size, self.grid_size), Image.Resampling.BOX)
            return torch.tensor(np.asarray(small, dtype=np.float32).reshape(-1, 3) / 255.0)

    def prepare_prompt(self, image_path: str | Path, question: str) -> dict[str, Any]:
        import hashlib
        # Deterministic prompt sensitivity, with no claim to language semantics.
        digest = hashlib.sha256(str(question).encode("utf-8")).digest()
        return {"image_path": str(image_path), "question": str(question),
                "sign": 1.0 if digest[0] % 2 == 0 else -1.0}

    def score(self, H: torch.Tensor, context: dict[str, Any]) -> torch.Tensor:
        coordinates = torch.linspace(-1.0, 1.0, self.grid_size, device=H.device, dtype=H.dtype)
        if self.positive.lower() == "above":
            coordinates = coordinates.repeat_interleave(self.grid_size)
        else:
            coordinates = coordinates.repeat(self.grid_size)
        color = H[:, 0] - H[:, 2]
        z = (coordinates * color).sum() / max(self.n_tokens / 16.0, 1.0)
        interaction = 0.2 * (H[:, 0] * H[:, 1]).mean()
        return float(context["sign"]) * (3.0 * torch.tanh(z) + interaction)

    def normal_score(self, context: dict[str, Any]) -> float:
        with torch.no_grad():
            return float(self.score(self.encode_image(context["image_path"]), context))

    def metadata(self) -> dict[str, Any]:
        return {"backend": "mock", "model_id": "MOCK_NONLINEAR_IMAGE_FUNCTION_NOT_A_VLM",
                "mock": True, "torch": torch.__version__, "image_size": self.image_size,
                "n_visual_tokens": self.n_tokens, "hidden_size": self.hidden_size,
                "answer_positive": self.positive, "answer_negative": self.negative,
                "score_definition": "synthetic_nonlinear_function_for_pipeline_testing_only"}

    def close(self) -> None:
        pass
