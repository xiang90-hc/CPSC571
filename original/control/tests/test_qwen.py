"""Offline adapter checks using a randomly initialized, tiny real Qwen2.5-VL."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from endpoint import qwen


class SnapshotChecks(unittest.TestCase):
    def test_checks_shard_contents_not_only_file_size(self):
        import hashlib
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            shard = root / "test.safetensors"
            shard.write_bytes(b"valid")
            m = {"model_id": qwen.MODEL_ID, "revision": qwen.REVISION, "files": {
                shard.name: {"bytes": 5, "sha256": hashlib.sha256(shard.read_bytes()).hexdigest()}}}
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps(m))
            with patch.object(qwen, "SNAPSHOT_MANIFEST", manifest):
                self.assertEqual(qwen.verify_snapshot(root)["revision"], qwen.REVISION)
                shard.write_bytes(b"other")
                with self.assertRaisesRegex(RuntimeError, "Checkpoint contents differ"):
                    qwen.verify_snapshot(root)


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"),
                     "Install the pinned science environment for the real architecture test")
class TinyQwenChecks(unittest.TestCase):
    def test_native_injection_matches_and_gradients_reach_image_tokens(self):
        import torch
        import transformers
        from spatial_ig.model import PromptContext, QwenScorer, PINNED_TRANSFORMERS
        if transformers.__version__ != PINNED_TRANSFORMERS:
            self.skipTest("This architecture test uses the protocol's pinned transformers version")
        from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration
        from transformers import Qwen2VLImageProcessor
        from PIL import Image
        import numpy as np

        with torch.random.fork_rng(devices=[]), tempfile.TemporaryDirectory() as tmp:
            torch.manual_seed(151)
            scorer = QwenScorer.__new__(QwenScorer)
            scorer.image_size, scorer.n_tokens, scorer.hidden_size = 56, 4, 32
            scorer.device, scorer.dtype = torch.device("cpu"), torch.float32
            scorer.math_sdpa, scorer.answer_ids = True, [8, 9]
            cfg = Qwen2_5_VLConfig(
                text_config=dict(vocab_size=32, hidden_size=32, num_hidden_layers=2,
                    num_attention_heads=4, num_key_value_heads=2, intermediate_size=48,
                    rope_scaling={"type": "mrope", "mrope_section": [2, 1, 1]}),
                vision_config=dict(depth=1, hidden_size=32, out_hidden_size=32,
                    num_heads=4, intermediate_size=48, fullatt_block_indexes=[0],
                    patch_size=14, spatial_merge_size=2, temporal_patch_size=2, window_size=56),
                image_token_id=4, video_token_id=5, vision_start_token_id=3,
                vision_end_token_id=6, attn_implementation="sdpa")
            scorer.model = Qwen2_5_VLForConditionalGeneration(cfg).eval().requires_grad_(False)
            # Real CLIP-normalized patchification + encoder. The synthetic prompt
            # has a vision-start marker, 4 contiguous placeholders, and answer prefix.
            from types import SimpleNamespace
            processor = Qwen2VLImageProcessor(min_pixels=56**2, max_pixels=56**2)
            scorer.processor = SimpleNamespace(image_processor=processor)
            image = Path(tmp) / "frame.png"
            Image.fromarray(np.random.default_rng(151).integers(0, 256, (56,56,3), dtype=np.uint8)).save(image)
            features = scorer.encode_image(image)
            pix = dict(processor(images=[scorer._image(image)], return_tensors="pt"))
            ids = torch.tensor([[2,3,4,4,4,4,6,7]])
            mask = torch.ones_like(ids)
            pos, _ = scorer.model.model.get_rope_index(
                ids, image_grid_thw=pix["image_grid_thw"], attention_mask=mask)
            ctx = PromptContext(dict(input_ids=ids, attention_mask=mask, **pix),
                                scorer.model.get_input_embeddings()(ids), ids==4, pos,
                                "test question", str(image))
            h = features.detach().requires_grad_(True)
            injected = scorer.score(h, ctx)
            self.assertAlmostEqual(scorer.normal_score(ctx), float(injected.detach()), places=5)
            grad, = torch.autograd.grad(injected, h)
            self.assertEqual(tuple(grad.shape), (4,32))
            self.assertTrue(torch.isfinite(grad).all())
            self.assertTrue((grad.norm(dim=-1)>0).all())


if __name__ == "__main__":
    unittest.main()
