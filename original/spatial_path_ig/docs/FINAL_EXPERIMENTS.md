# Original experiment suite

The original suite used a completed development run's configuration, model revision, precision, integration tolerances, token budgets and seeds. It included a neighboring-image replacement test and a separate comparison of complete-path and direct endpoint IG.

## Reproduce the reported results

Start with the [main reproduction guide](../../../README.md) and run `python rerun.py replay` from the package root after installing the CPU dependencies. The [experiment map](../../../EXPERIMENTS.md) relates the saved scores to the five experiments in the paper. The [archived suite](../../../reference/suite/experiments/) supplies the horizontal COCO, vertical COCO and What'sUp measurements. The final analysis uses 20 single-object trajectories per COCO axis and 50 photograph pairs.

The matrix below documents a broader historical plan. Its standalone launcher requires the working directory of a completed development run. That directory is external to the replication package.

## Experiment matrix

| Experiment | Default task count | Change | Purpose |
| --- | ---: | --- | --- |
| `coco_left_right` | 24 | Held-out object pairs | Main local intervention test and endpoint ablation |
| `coco_above_below` | 24 | Vertical movement and above/below answers | Second spatial relation |
| `coco_background` | 24 | Dark solid background | Background-color sensitivity on matched objects |
| `coco_wording` | 24 | Alternate question template | Wording sensitivity on matched images |
| `whatsup_left_right` | 50 | Real photographs | Endpoint intervention transfer |
| `dev_dense_path` | 5 | 9 to 17 image anchors | Development-only path sampling sensitivity |
| `dev_dense_ig` | 5 | Double initial and maximum integration steps | Development-only numerical convergence |

The default total is 156 sequence tasks. Actual counts come from the selected development configuration and are recorded before submission in `experiment_plan.csv`. Each task includes both question roles. Each experiment retains the planned k values, primary k=8 if configured, random repetitions, Grad×Delta, and IG. COCO includes moving A, moving B, and joint translation. Complete-path and direct-endpoint IG use matched actual gradient evaluation counts inside each run. The density experiments are descriptive checks, and increasing image anchors also increases the total gradient budget.

Only one question template is used per experiment, so the alternate wording remains visible in the aggregated comparison. The alternate background is dark gray (RGB 64), or light gray if the baseline already uses RGB 64. This tests solid-background color sensitivity. It does not establish robustness to arbitrary natural backgrounds. Above/below transposes object movement coordinates while preserving sprite orientation and the baseline perpendicular offset. Crossing objects can still occlude one another, as in the existing left/right design.

What’sUp uses only the original left/right photographs. Its endpoint tests compare endpoint IG, Grad×Delta and random. The photographs have no observed intermediate trajectory. Relation labels such as on/under are not relabeled as above/below.

## Outputs of the original standalone suite

These paths describe a full historical run. The replication package includes only the inputs and outputs needed for the selected experiments and supplementary checks.

| File | Contents |
| --- | --- |
| `suite_status.json` | Expected/completed tasks and all experiment statuses |
| `summary/experiment_status.csv` | Completion, preparation/report errors and IG failure counts |
| `summary/main_k8.csv` | Main table, with experiment/relation columns |
| `summary/paired_vs_random.csv` | Within-observation method-minus-random comparisons |
| `summary/behavior.csv` | Accuracy, role swap and translation controls |
| `summary/completeness_summary.csv` | Numerical integration checks |
| `summary/intervention_cases.csv` | Strongest/weakest observed IG interventions with exact selected tokens |
| `experiments/NAME/report/report.html` | Per-experiment curves, attribution maps and cases |
| `development_reference/` | Original development report copied for density comparisons |
| `final_results.zip` | Frozen source, configurations, reports, raw patch/curve/attribution outputs and logs |

Tables retain each experiment, scope, direction and metric. A completed suite can contain numerically flagged IG observations. These are reported explicitly and retained in the primary summaries. Confidence intervals use object-pair clusters. Shared source objects make those clusters dependent, and development observations do not establish held-out generalization.

The primary success criterion is higher neighboring-image direction agreement and mean signed score change than random selection at matched k. Grad×Delta tests the added value of integration. Endpoint ablation may give mixed results without invalidating the local intervention finding. Report both directions, all valid test scenes, and strong and weak examples.
