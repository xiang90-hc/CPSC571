# Experiment 5. Joint selection across question templates

For Table 5, follow the [package instructions](../../README.md). From the folder containing `rerun.py`, install the CPU dependencies and run `python rerun.py replay`. This recomputes the four held-out effects per task and writes `runs/replay/table5.csv`. See the [experiment map](../../EXPERIMENTS.md) for the paper's metrics and the [study design](Robust_Patch_Study_EN.html) for the earlier comparisons.

The procedure first selects positions on 40 trajectories using the original questions, then evaluates those positions on the same trajectories with rephrased questions. Each stage has separate checkpoints. The final paper uses a strict cutoff of 0.1 for the minimum signed effect. The original report also contains analyses at other thresholds.

## Check the inputs or rebuild the archived report

Run these commands from the package root. The second command requires Linux and a fresh output directory.

```bash
python tools/run_role_joint.py --experiment 5 --action audit
python tools/run_role_joint.py --experiment 5 --action replay --output runs/rebuilt
```

Find the rebuilt report in `runs/rebuilt/robust_patch/work/full/report/`. To run the model again, follow the GPU instructions in the package README. Run the COCO stage before the joint stage.

## Read the results

Open the [archived report](../../reference/robust_patch/work/full/report/report.html) or the rebuilt `report.html` in a browser. Keep the pages and tables together so their links continue to work.

| Files | What to inspect |
|---|---|
| `report.html`, `main.csv` | Seventeen strategies fixed before testing and one post hoc upper bound. The primary metric, `worst_signed`, takes the minimum of four signed effects per test condition, averages within each object pair and gives each pair equal weight. |
| `contrasts.csv`, `by_pair.csv` | Each contrast subtracts the right method from the left. The only primary comparison is `robust` against `mean`. Start with `worst_signed`, its interval, `positive_part` and `negative_shortfall`, then inspect `mean_signed` and `joint_success`. Multiply differences in success proportions by 100 for percentage points. |
| `thresholds.csv`, `strata.csv` | Success under strict thresholds, stratified by source and test questions. `test4` covers two roles and two answer orders on the test template. `source4` covers the prompts used for selection. `rev` means reversed answer order. `both_valid` records whether segment IG passed the original completeness check for both roles. |
| `diagnostics.html`, `natural.csv`, `leave_asset_out.csv` | Two-choice accuracy on unpatched images and sensitivity to excluding each of the eight source images in turn. Accuracy excludes unlabeled frames where objects align on the relevant axis. Ties count as errors. |
| `cases.html` | For each axis, inspect the first example in a fixed sort order for each outcome of the minimum rule against the mean rule. Outcomes include a win, a loss and ties with identical or different positions. Each case shows both templates, adjacent frames and the selected positions. An empty grid and warning indicate that only cached features are available. |
| `selections.csv` | 640 × 28 = 17,920 rows. The eight effect columns already include the target sign. For the random and equally weighted two-set baselines, compute each repeat’s minimum before averaging repeats. Averaging the questions across repeats first changes the metric. |
| `curves.csv`, `patch_scores.csv` | The 2,880 unpatched scores and the raw scores for distinct candidates. Join on `key`, frame number, prompt version and role. For `selections.csv`, concatenate `axis`, `_` and `task_id` to build `key`. The mask combines the frame number and eight indices. Include `key` whenever you compare masks across tasks. |
| `candidates.csv`, `attributions.npz` | All candidates and source signals by condition. `grid` stores k, with AB weight (8−k)/8. For `matched`, `repeat` is the zero-based index of the corresponding distinct IG candidate. For `random`, `in_random_search` identifies candidates eligible for the equal-budget search. |
| `frozen.json`, `plan.json`, `verification.json`, `run.json` | Source selections, signatures of the earlier archives, feature checks, job IDs by stage, timing, model metadata and control errors. The sibling `source/` and `tasks/` directories contain per-trajectory JSON files. |
| `Robust_Patch_Study_EN.html`, `old_diagnostics.json` | Study design and reanalysis of previous data. The new model measurements appear in the report tables. |

## Inputs for the standalone scripts

The legacy launcher defaults to the sibling project `../spatial_path_ig`. Its original `work/` directory, Python installation and model weights are external. To use a separate installation, set `RP_ORIGINAL`, `RP_EXPERIMENTS`, `RP_PYTHON` and `RP_SNAPSHOT` to the absolute paths of your project root, experiment directory, Python executable and model snapshot.

- The original environment uses Qwen2.5-VL-3B-Instruct, Transformers 4.57.1, FP32 with the SDPA math backend, 448 × 448 inputs and 256 × 2048 visual features. It checks the original PNG files first. For missing files it tries `features.pt` with a matching task fingerprint and then exact reconstruction from the local COCO cache. The earlier results ZIP alone cannot supply the model and inputs for inference.
- `reference.zip` contains the original segment IG, archived controls and task metadata. `role_swap_37104590.csv.gz` and `frozen_37106022.zip` provide earlier measurements. The run checks each original score, the measured effects of both IG sets in both answer orders, the original gradient candidates’ effects and the historical AB random sequence. The tolerance is 0.005 + 0.0005 × the absolute reference value, independent of the success threshold. Additional controls check empty and full replacement, feature hashes across stages and image versus feature injection scores when PNGs are available. The run stops on incompatible hardware or software results.
- `study.py` defines candidate generation and selection, `protocol.py` fixes the primary statistical comparison, `scoring.py` runs GPU measurements and `experiment.py` manages stages, checkpoints and archives. Keep all three earlier archives available at launch. All eight question texts are available in advance. The model scores the test prompts only after it records the source selections in `frozen.json` in the output directory.
- The random control applies the same historical AB position sequence to both roles for 10 repeats. The comparable random search uses the first m sets, where m is the number of distinct IG candidates in that condition. The stratified permutation fixes a random mapping at each frame step. Positions form 16 bins of 16 by L2 feature change. Both target directions use the same mapping. The object-pair bootstrap excludes variation across random seeds.
