# Validation record

Prepared 2026-10-30 (America/New_York).

## Checks actually executed

- Analytic attribution tests: exact linear signed contributions, nonlinear midpoint convergence/retry, zero-delta treatment, completeness failure reporting, signed ranking and 0/all/subset replacement.
- A randomly initialized **tiny actual Qwen2.5-VL architecture** under Transformers4.57.1: ordinary image forward and injected visual-feature score agree; injected features have finite nonzero gradients; the injection path does not rerun the vision encoder. This is an architecture test, not a pretrained-model result.
- Data tests: COCO-format segmentation extraction, object/source-disjoint splits, 5dev+24test sequence count, image bounds, labels, constant-relative-position controls, visible-mask occlusion handling, What'sUp explicit labels/pairing, missing-file errors, and archive traversal rejection.
- Statistical tests: average random repetitions before matching, exact paired comparisons, equal pair weighting, deterministic cluster bootstrap, undefined one-pair CIs, separation of controls, partial-result disclosure, and detection of modified outputs/configuration.
- Runner tests: complete CPU pipeline, completed-task skipping, interrupted-segment checkpoint reuse, changed-input/config rejection, and score-orientation validation.
- Slurm tests: Bash syntax, dry-run without filesystem writes or submission, mocked sbatch dependency/account arguments and immutable snapshots with space-containing paths. No real sbatch job was submitted.
- Fresh end-to-end CPU mock smoke: 3 sequences, both roles, all tasks complete, IG numerical checks passed, CSV/PNG/HTML generated. Representative figures were visually inspected. `example_output/mock_report/` contains those explicitly labeled mock outputs.
- The **actual default full YAML**, with only the raw-data cache path changed, generated the curated real COCO dataset successfully: 5dev+24test, 9frames each at448×448, 261RGB frames and corresponding masks. Real candidate crops were visually inspected; the 11 selected annotation IDs are included in configs/coco_selection.json. These validation images and source photographs are not redistributed in the ZIP.
- Official What'sUp annotation JSONs were retrieved and parsed:103Controlled-A +102Controlled-B complete left/right pairs. The provided50-pair sampler selects before evaluating model outputs.
- requirements.txt dependency resolution completed successfully (`pip install --dry-run`).

The automated test output and exact count are recorded in `validation_log.txt`.

## Environment used for local checks

Python3.12.14; torch2.8.0+cpu; torchvision0.23.0+cpu; Transformers4.57.1; NumPy2.3.5; pandas2.2.3; Matplotlib3.10.8; Pillow12.3.0; pytest9.2.0; pycocotools2.0.11. A pycocotools/NumPy deprecation warning appeared; assertions passed.

Bouchet setup instead creates Python3.11 and installs the exact versions in requirements.txt, with CUDA12.8 PyTorch2.8.0/torchvision0.23.0. The model API and PyTorch major/minor match the executed core tests; the entire pinned Bouchet environment has not been executed here.

## Not executed here

- No access to the user's Bouchet account or allocation; no cluster jobs submitted.
- No pretrained Qwen2.5-VL-3B GPU inference/gradient run. Run `bash scripts/submit.sh smoke` on Bouchet to verify hardware, model cache, BF16 behavior and numerical tolerances.
- No full What'sUp photo archive download or real-photo inference.
- No full real-model experimental results, accuracy claims, performance gains, or timing guarantees.

Use real smoke→dev→full outputs to determine scientific results. A passed code test is not evidence that path IG outperforms its baselines.
