# Spatial Path IG

This directory contains the original model interface, integration method, visual token replacement and standalone cluster scripts. To reproduce the five reported experiments, install the CPU dependencies in the [main reproduction guide](../../README.md), then run `python rerun.py replay` from the package root. The [experiment map](../../EXPERIMENTS.md) identifies the measurements behind each table.

For new inference, use `python rerun.py prepare` and `python rerun.py gpu --offline` from the package root in the Linux GPU environment described there. The model weights and the original cluster environment are external. The [historical suite](docs/FINAL_EXPERIMENTS.md) covers additional controls and development runs beyond the final paper.

## Standalone configuration

The following settings describe the older standalone scripts in this directory. For historical configuration details, see [the cluster notes](docs/BOUCHET.md). Make a separate working copy before changing any settings so that the package integrity checks continue to pass.

| File | Settings |
|---|---|
| `configs/cluster.env` | Slurm account, data and result paths, GPU, time limits and concurrency |
| `configs/full.yaml` | Object categories and pair counts, photo count, image size, IG steps, k, random repeats, roles and prompts |
| `configs/smoke.yaml` | Small GPU test with the pretrained Qwen model |
| `configs/mock.yaml` | CPU pipeline test without downloading model weights |

By default, `ACCOUNT=""` selects the default Slurm account. Run `slurm_checkup.sh` to check which accounts you can use. The default paths `work/data` and `work/runs` work when the package is in project storage. If the code is in your home directory, set absolute paths to project storage in `cluster.env`.

Edit the corresponding fields in the existing YAML and submit a new run. This example shows only a subset of the settings.

```yaml
experiment:
  # Keep all other required fields in the existing configuration.
  k_values: [2, 8, 32]
  random_repeats: 5
  roles: [ab, ba]
ig:
  steps: 16
  max_steps: 32
```

- Reduce the What'sUp sample to 30 pairs with `data.whatsup.max_pairs: 30`.
- For COCO alone, set `data.whatsup.enabled: false`. The report lists the datasets used.
- For 392-pixel images, set both `model.image_size` and `data.size` to 392. The geometry scales proportionally.
- Add a second question by appending a string containing `{A}` and `{B}` to `experiment.prompts`.
- Enable the feature change norm baseline with `experiment.delta_norm: true`.
- Reduce concurrency by setting `ARRAY_CONCURRENCY=1` in `cluster.env`.
- To use a 7B model, set `model.model_id` to the 7B variant in the same family and allocate sufficient GPU memory. This configuration has not been tested.

Use a separate configuration to run a variant.

```bash
cp configs/full.yaml configs/alternative.yaml
# Edit alternative.yaml
bash scripts/submit.sh full configs/alternative.yaml
```

Each run stores its own code and configuration snapshot. **Edits to the originals do not affect submitted jobs. Leave `run/source` and `run/config.json` unchanged.**

## Default experiment sizes

| Stage | Data | Roles | Integration steps |
|---|---|---|---|
| CPU mock | 3 shape sequences, 112 × 112, 3 frames each | AB, BA | 4 per segment, 8 if needed |
| GPU smoke | 1 shape sequence, 448 × 448, 3 frames | AB, BA | 4 per segment, 8 if needed |
| COCO dev | 3 categories, 2 pairs, 2 sequences moving A, 2 moving B and 1 moving both together | AB, BA | 16 per segment, 32 if needed |
| COCO test | 8 categories, 10 pairs, 20 sequences moving A or B and 4 moving both together | AB, BA | 16 per segment, 32 if needed |
| What'sUp | 50 left/right photo pairs sampled from subsets A and B with a fixed seed | AB, BA | 32 between endpoints, 64 if needed |

The full standalone run uses 448 × 448 images, a 16 × 16 visual token grid, a gray background and nine frames per COCO sequence. The token budgets are k = {1, 2, 4, 8, 16, 32}, with k = 8 in the main table. Defaults include 10 random repeats and 1,000 bootstrap samples. The full run has 74 sequence tasks, each evaluating both roles. Real photo pairs use only endpoint IG, grad × Δ and the random baseline. No intermediate frames are synthesized for those pairs.

The CPU preparation job downloads COCO and What'sUp automatically. It downloads only selected and candidate COCO photographs, avoiding the full val2017 image archive. See [docs/DATA.md](docs/DATA.md) for sources, manual selection and recovery from Google Drive quota failures. Automatic cutout screening may miss occlusion. Inspect the candidate contact sheet after the first development run.

## Reviewing results

Slurm launches the report job when the experiments finish. Open the following file.

```text
RUN_DIR/report/report.html
```

The report includes task counts, primary curves, the k = 8 table, paired differences from random selection, role swaps, score curves, IG errors and controls. COCO and What'sUp have separate summaries. Joint translation controls stay separate from the main results. Cases with incorrect answers or unchanged score signs remain in the analysis.

| Path | Contents |
|---|---|
| `report/summary.csv` | Means and pair-level bootstrap intervals by method, direction and k |
| `report/paired_vs_random.csv` | Paired differences from random selection and 95% confidence intervals |
| `report/main_k8.csv` | Main table, with a filename that changes with `main_k` |
| `report/behavior.csv` | Endpoint forced-choice accuracy, sign changes, role swaps and changes in controls |
| `report/completeness.csv` | Error, step count and pass status for each integration |
| `report/task_status.csv` | Completed, missing and failed tasks |
| `tasks/*/patches.csv` | Raw records for each replacement test |
| `tasks/*/attributions.npz` | Attribution vectors for each segment, the full path and the endpoint comparison |
| `data/coco/candidate_contact_sheet.jpg` | Contact sheet of candidate objects |
| `data/coco/selection.json` | Selected annotation IDs |

Export results without the model cache or intermediate features.

```bash
bash scripts/export_results.sh RUN_DIR
```

Extract `results_bundle.zip` from the path printed by the script and open `report/report.html` in a browser.

## Failures and recovery

```bash
# Reuse the same code and config, skip complete tasks and resume after completed segments.
bash scripts/submit.sh resume RUN_DIR

# Generate a partial report before all tasks have finished.
bash scripts/submit.sh report RUN_DIR
```

The summary includes only tasks with a `.done.json` marker that pass integrity checks. Failed tasks receive no score. The report shows the total number of tasks and the completion rate. Label partial results as such. Resuming verifies the code, configuration, input image and output fingerprints. Start a new run for changes to the code or settings.

If downloads or preparation fail before `tasks.jsonl` exists, fix the cache or path issue and repeat the original `smoke`, `dev` or `full` submission. The scripts reuse cached source data and model files.

## Method and interpretation

1. The forced-choice score is `F = logit(left) − logit(right)`. Each answer must occupy one token. The code also checks the assistant continuation boundary. This score measures a fixed two-way preference and does not measure free-generation accuracy.
2. The code extracts visual features once per image after the ViT merger. It uses embedding substitution equivalent to the pinned Transformers implementation and the official M-RoPE position IDs. This avoids repeating the ViT pass at each integration point while retaining actual gradients.
3. Each segment uses midpoint IG. Summing the contributions gives the full path attribution. The grad × Δ baseline uses the gradient at the start of each segment. The numerical completeness criterion is `abs_error <= atol + rtol*abs(ΔF)`. Relative error alone is unstable for very small ΔF.
4. Direct endpoint IG and full path IG receive the same gradient evaluation budget. By default the path costs 8 × 16 = 128 steps without retries. The endpoint budget includes any extra path evaluations needed for retries. What'sUp uses 32 steps, increasing to 64 when needed.
5. The H0 → H1 replacement uses tokens with the highest and lowest **signed** contributions for the two respective goals. Average the random repeats before paired comparisons. Random selection uses the same subset for raising and lowering the score, providing a direction-neutral control and allowing reuse of cached forward passes.
6. The main table separates interventions aligned with the segment's overall ΔF, opposed to it, and those with near-zero ΔF. Translating both objects together is a control. Role swapping tests the sign relationship between scores and attributions. Exact symmetry is not guaranteed.
7. The report flags failed completeness checks and keeps their diagnostics. By default the analysis retains those cases. Set `runtime.fail_on_completeness: true` to fail the task instead.

Passing a numerical check cannot establish the attribution hypothesis. Token replacement can move features outside the distribution of real images. Object pairs share individual objects, so a pair bootstrap cannot support unrestricted inference to a population of independent new objects. Draw conclusions from the observed intervals and cases. See [docs/METHOD.md](docs/METHOD.md) for details of the method and outputs.

## Validation and versions

```bash
# Run in an environment with the dependencies installed.
python -m pytest -q
bash scripts/local_smoke.sh
bash scripts/submit.sh --dry-run full
```

The pinned environment uses Python 3.11, torch 2.8.0, torchvision 0.23.0 and Transformers 4.57.1. It requires no vLLM, flash-attn, API key or paid model service. On download, the script records the actual Hub commit. Workers subsequently read the local cache. See [docs/VALIDATION.md](docs/VALIDATION.md) for test coverage.

The default implementation evaluates gradients one integration point at a time to limit GPU memory use. Runtime depends on the GPU, prompts, integration retries and dataset size. Estimate it from the smoke and development logs. The original estimate of fewer than 10 GPU-hours is not a guarantee.
