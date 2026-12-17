# Reproducing Tables 1–8

Start with [README.md](README.md) and run `python rerun.py replay`. The analysis is in [audit_main.py](tools/audit_main.py) and [check_appendix.py](tools/check_appendix.py). These readers also accept a complete new run under `--input`. The top-level command `python rerun.py summarize --output runs/gpu` runs both readers on fresh results.

## Trace a table to the underlying data

Within [reference/suite/experiments/](reference/suite/experiments/) the directories are `coco_left_right`, `coco_above_below` and `whatsup_left_right`. Each has a configuration and a task manifest. Use `tasks/<task_id>/` for the original scores, measured effects, IG arrays and diagnostics. Exclude the eight additional COCO tasks with `movement=both_move`. The main study has 20 horizontal sequences, 20 vertical sequences and 50 pairs of photographs.

| Table | Inputs and computation |
| --- | --- |
| [1](verified/table1.csv) | In `curves.csv`, count labeled frames and questions by answer label. Exclude frame 4 from COCO accuracy. Each original frame is scored for both object roles. Image counts are frame instances. |
| [2](verified/table2.csv) | Count pairs, questions and goal-specific trials in `patches.csv` at k = 8. The ten Random repeats belong to one trial. |
| [3](verified/table3.csv) | In Small, average the indicator of d > 0.1. In Large and What'sUp, condition on opposing signs in `curves.csv`, target the source prediction and check for an actual sign change. The denominator counts comparisons. |
| [4](verified/table4.csv) | Use [interventions.csv](reference/role_swap/work/full/report/interventions.csv), selecting `segment_ig` and `endpoint_ig`. Assign direction from the target question, then compare the cross-role effect with the corresponding reselected and random effects. |
| [5](verified/table5.csv) | Read [joint candidates](reference/robust_patch/work/full/report/candidates.csv), [scores](reference/robust_patch/work/full/report/patch_scores.csv), [curves](reference/robust_patch/work/full/report/curves.csv) and [saved selections](reference/robust_patch/work/full/report/selections.csv). Select on the four original-wording prompts. Evaluate those fixed sets on the four rephrased prompts, with W equal to their minimum signed effect. |
| [6](verified/table6.csv) | Use the task ending in `B-bowl_flower` and compute mean signed Random effect over ten draws. Appendix B's additional greedy effects come from [cases.csv](reference/candidate/report/cases.csv), method `endpoint16`. The archived summary has final effects only. Run the greedy stage for a new step-by-step search. |
| [7](verified/table7.csv) | Use the vertical bear/vase sequence, segment 7, and the original and rephrased score checkpoints under `reference/robust_patch/work/full/{source,tasks}`. Rank all nine weights again, deduplicate and select by mean or minimum using only original prompts. |
| [8](verified/table8.csv) | Split both goals by sign relative to the full change. Recompute rates at 0.001, 0.1 and 1, and include failures in the mean. |

## Scoring and implementation details

- [model.py](original/spatial_path_ig/spatial_ig/model.py), [attribution.py](original/spatial_path_ig/spatial_ig/attribution.py) and [runner.py](original/spatial_path_ig/spatial_ig/runner.py) implement the model interface, midpoint IG and replacement. The input and source are represented by 256 visual embeddings with 2,048 channels each. The score is left minus right, or above minus below, at the first answer position. The higher of these two logits determines the forced-choice answer.
- **Small** uses `scope=segment, method=path_ig`. Each row is a straight-line integration over one adjacent pair. **Large** and **What'sUp** use `scope=endpoint, method=endpoint_ig`. Exclude `scope=endpoint, method=path_ig`, which sums multiple segments. Both baselines use the same frames and questions. The gradient baseline is `grad_x_delta`.
- In every trial, d is `raw_delta` for raise and its negative for lower. Directional success requires strict d > 0.1. Average the ten Random indicators when estimating rates. For Table 6, average the ten effects. A flip toward the less likely answer requires d greater than the initial absolute score. The historical tolerance applied to original scores produces no ties in this sample.
- Appendix B targets the second photograph's label for 77 initially opposed predictions. Section 5.3 targets the second prediction for 75 original model disagreements. Both counts have 28 successes. The overall 29/100 instead targets the initially less likely answer in every comparison.
- [Role swap](original/role_swap/) tests 1,440 transfers including failed source trials. In [joint selection](original/robust_patch/), the five strategies in table order are `random_search`, `grad_robust`, `measured_two`, `mean` and `robust`. Candidate ranking uses one answer order and original wording. The selection criterion uses both orders. A single held-out rephrasing is evaluated in both orders and both roles.
- Table 4 and Appendix A resample ten object pairs with replacement, using 50,000 draws with NumPy seed 42. The matched analysis restricts both sources to the same opposing goal at frame 0. The nominal exact McNemar calculation uses the 43 and 2 discordant outcomes.

## Diagnostics and figure data

The [IG diagnostic export](verified/ig_diagnostics.csv) uses `diagnostics.json` for each integral. The historical endpoint flag in `patches.csv` combines multiple checks. Of 820 direct integrations, 15 Small and one What'sUp integration remain outside tolerance after retry. The main estimates retain all of them. [Excluding flagged comparisons](verified/numerical_sensitivity.csv) gives 1,131/1,250 for Small and leaves the two reproduction counts unchanged.

[Figure 3](verified/figure3.csv), [Figure 4A](verified/figure4a.csv), [Figure 4B](verified/figure4b.csv), [Figure 8](verified/figure8_positions.csv), [Figure 9A](verified/figure9a.csv) and [Figure 9B](verified/figure9b.csv) have machine-readable data. Figure 1 is a schematic. Figures 2, 5, 6 and 7 use the bowl/vase, bowl/flower and bear/vase tasks. Consult [case checks](verified/appendix_checks.csv), `curves.csv`, `attributions.npz` and each condition's `data/` directory. Visual token IDs are zero-based in row-major order. The replay exports numbers and positions, without typesetting the figures.
