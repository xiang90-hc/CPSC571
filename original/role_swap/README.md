# Experiment 4. Reusing eight positions after swapping object roles

For the results in Table 4, follow the [package instructions](../../README.md). From the folder containing `rerun.py`, install the CPU dependencies and run `python rerun.py replay`. The script computes directional success at **d > 0.1** from the archived scores and writes [Table 4](../../verified/table4.csv) to `runs/replay/table4.csv`. No cluster account is required.

The [archived report](../../reference/role_swap/work/full/report/report.html) and [case gallery](../../reference/role_swap/work/full/report/cases.html) describe the earlier analysis. That analysis used a cutoff of 0.001 and included cumulative path IG. The paper uses the adjacent-frame and direct endpoint results. See [the experiment map](../../EXPERIMENTS.md), [report guide](README_report.md), [background](evidence/Experiments_EN.md) and [study design](evidence/Study_design_EN.md).

## Check the inputs or rebuild the archived report

Run the following commands from the package root. The second command requires Linux and a fresh output directory.

```bash
python tools/run_role_joint.py --experiment 4 --action audit
python tools/run_role_joint.py --experiment 4 --action replay --output runs/rebuilt
```

The rebuilt files appear in `runs/rebuilt/role_swap/work/full/report/`. For new model inference, use the GPU instructions in the package README. Run the COCO stage before the role stage.

## Original experimental protocol

1. For each sequence with one moving object, test both increases and decreases under questions AB and BA. Swapping roles exchanges only the objects in the question. Keep the answer order fixed as left minus right or above minus below. Subtract each question's own unpatched score.
2. Apply a stable sort to the signed original attributions. Select the eight highest scores for an increase and the eight lowest for a decrease. Break ties by original position ID. For the same recipient and donor frames, test the source patch first, then feed exactly the same visual representation to the question with reversed roles. Prespecify the opposite direction for the target question. Multiply the observed change by +1 for an expected increase or −1 for a decrease. An effect above 0.001 counts as success.
3. The adjacent-frame comparison covers 40 trajectories × 2 source roles × 2 expected directions × 8 steps, giving 1,280 conditions. Cumulative path IG and direct endpoint IG each add 160 conditions that copy frame 8 features into frame 0. The 1,600 conditions exclude additional forward passes for original curves and same-question verification.
4. Recompute the nine baseline scores for both questions on every trajectory. Check zero replacement, full replacement and same-question top-eight effects. Verify each original intervention before scoring transfer. The initial checks use the first eligible trajectory on each axis. Stop if the absolute replay error exceeds `0.005 + 0.0005 × abs(original value)`. This numerical tolerance is independent of the success threshold. Record counts of changes crossing the success threshold.
5. Use current replay values for source and target-selected scores and also export the originals. The random control reuses ten original random interventions with the same target question and position budget. Average the ten binary outcomes for its success rate. Joint success requires the same positions to work on both questions. Its denominator includes all planned conditions. Alignment depends on the intact target score difference between the two frames and is independent of the eight chosen positions.
6. Read the original `ig_passed` flag. For endpoint analyses, the strict original criterion requires both direct endpoint IG and all adjacent segments to pass for a given role. The sensitivity analysis requires both roles to pass. The main table retains every observation.
7. The original run used Qwen2.5-VL-3B-Instruct in FP32, 448 × 448 inputs and 256 visual positions with 2,048 dimensions each. Every input uses the official MRoPE positions. The `frozen/` directory comes from `source/spatial_ig` in the final archive and includes the original scorer and local COCO reconstruction code. Inference runs entirely offline without downloading or retraining.

## Inputs for the standalone scripts

The legacy launcher expects a separate working environment. Its default project root is the sibling directory `../spatial_path_ig`. The original project's `work/` directory, Python installation and model weights are external. To use the legacy launcher, point `ROLE_ORIGINAL`, `ROLE_EXPERIMENTS`, `ROLE_PYTHON` and `ROLE_SNAPSHOT` to your project root, experiment directory, Python executable and local model snapshot. Use absolute paths.

- The script first looks for nine PNG frames that match the original hashes. If they are absent, it checks `checkpoints/features.pt` in the original task directory and reads only nine FP32 tensors with matching fingerprints. In that case, solid-color images supply the same visual grid and text positions while the cache provides all visual features. The case page marks missing original images. If neither input exists, the script rebuilds frames from local COCO photos and annotations using the original code and checks all PNG hashes. The COCO cache is under `work/data/coco` in the original project. All recovered files go under `work/` in this package.
- If the model, original environment or all three visual input sources are missing, check the paths first. Original scores cannot replace visual inputs. If replay values differ, inspect the environment and snapshot before proceeding. Keep the tolerance fixed.
