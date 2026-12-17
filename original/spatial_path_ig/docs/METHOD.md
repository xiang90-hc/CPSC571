# Method and output definitions

The experimental unit is a sequence (COCO) or an image pair (What'sUp). Every sequence has an immutable pair_id shared by movements, prompts, and role swaps. Development and test COCO object categories and source photographs are disjoint. The default design follows the final reduced plan in the supplied Markdown, not the earlier larger design.

## Scores and attribution

Let H_t contain merged visual tokens at a fixed raster grid. For each question q, define F(H,q) as the first assistant-token logit for `left` minus that for `right`. Both must be single-token continuations. Since both logits share a softmax denominator, this is exactly the corresponding single-token log-probability difference. No generated output, LLM judge, or teacher model is used.

For segment t, attribution of token i is the sum over its hidden dimensions of `(H[t+1,i]-H[t,i]) * average_gradient_i`, with midpoint quadrature along the straight line between the two feature tensors. Full path attribution adds segment vectors. The endpoint ablation integrates directly between H_0 and H_T. Both use the same actual number of gradient evaluations, including any failed first integration attempt on the path. Endpoint-only photo IG has a separate32→64-step limit.

The baseline `grad_x_delta` evaluates the gradient at the start of the same intervention. On segment rows it uses H_t; on endpoint rows it uses H_0. `delta_norm`, if enabled, uses the feature displacement norm and is direction-agnostic. The package never substitutes an attention map for signed gradient attribution.

Crossing frames also change occlusion because A stays in front. These trajectories do not isolate position from every other visual property.

The adapter uses Transformers4.57.1's get_image_features and official get_rope_index. Direct inputs_embeds injection is algebraically the same masked scatter used by normal image forward. Explicit position IDs preserve M-RoPE. The frozen vision encoder is bypassed after feature extraction; frozen decoder operations still build gradients with respect to the injected feature tensor. Feature interpolation and gradient accumulation areFP32; decoder inputs/weights areBF16 by default, so numerical completeness must be checked.

## Replacement metrics

A selected token set S creates a copy of H0 with H0[S] replaced by H1[S]. Raw delta is `F(patched)-F(H0)`. For `raise`, signed delta equals raw delta; for `lower`, it is negative raw delta. Success is `signed_delta > experiment.score_tolerance`, default0.001 (a numerical dead zone). To reproduce strict mathematical `>0`, set that tolerance to0 before freezing the experiment.

All tokens remain eligible for fixed-k ranking; if no negative attribution exists, the lowest scores may still be positive. Those cases remain in evaluation. Ties use deterministic raster order. Random repetitions use seeded permutations and nested subsets across k. Their raise/lower rows use identical subsets, then opposite signed deltas. This is a direction-neutral null and avoids redundant forward passes.

`alignment=with/against/flat` compares desired raise/lower direction to the actual unpatched endpoint delta of the evaluated segment or endpoint pair. It does not label whether the model answered correctly. What’sUp uses scope=endpoint and compares endpoint_ig, grad_x_delta, random, and optional delta_norm; no synthetic intermediate features are interpreted as observed frames.

## Statistical aggregation

Random repetitions are averaged per exact sequence/role/prompt/scope/segment/direction/k before method-minus-random pairing. Observations are averaged within each object-pair cluster, then pair means receive equal weight. Percentile bootstrap resamples pair means1000times by default. Datasets and splits remain separate. A single pair has no reliable cluster confidence interval; the report leaves it undefined.

The source plan's pair bootstrap is retained. Since multiple pairs can share one object, pair clusters are not fully independent draws of distinct objects; this small-course-project analysis should not be presented as broad object-population inference. What’sUp reversed subject/reference records share the same unordered object-pair cluster within each source subset.

Headline attribution metrics use spatial-changing sequences, while both_move controls are summarized separately. No sample is filtered by model correctness, endpoint sign change, or favorable effect size. Numerical IG failures are reported; a separate valid-IG sensitivity analysis does not replace the unfiltered results.

## Behavior and controls

Inspect endpoint sign flip and endpoint forced-choice correctness separately. Merely changing sign does not prove the predicted direction is correct. Role-swap score correlation/sign consistency and token-attribution correlation are descriptive. A joint translation keeps the true left/right relation fixed but can still change the model score. Report that change rather than enforcing it to zero.

Two cancellation diagnostics are stored: `ratio = 1-|sum_i A_i|/sum_i |A_i|` for the net path vector, and `segment_ratio` with the denominator summing absolute individual segment/token contributions before path accumulation. Undefined all-zero denominators are null, not manufactured perfect cancellation.

## Reproducibility and failure handling

Each run pins the Hub checkpoint revision, resolved YAML config, Python source digest, task manifest, and per-image SHA256. Each task records runtime versions, actual hidden size, candidate token IDs, injection checks, integration attempts, and time. Per-segment checkpoints permit interrupted tasks to resume. Completion is atomic: only verified .done.json outputs count in headline statistics. There is no automatic filtering or replacement with mock data if a real model/data download fails.

Source references:

- https://huggingface.co/docs/transformers/v4.57.1/en/model_doc/qwen2_5_vl
- https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py
- https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct
- https://github.com/amitakamath/whatsup_vlms
- https://cocodataset.org/#download

No novelty or positive outcome is claimed by the implementation itself.
