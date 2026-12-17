# Reading the Frozen Order results

Open `report.html` first, then inspect the nine-frame sequences and top-eight positions in `cases.html`. A pilot checks the procedure on one object pair and two trajectories. The full experiment covers 40 trajectories and 640 conditions. The `original` results come from Role Swap job 37104590. The `reversed` results come from the option-order test. Both use adjacent frames only.

## Primary comparison

In `contrasts.csv`, select `order=reversed`, `axis=all`, `alignment=all`, `subset=all` and `contrast=max_min_minus_sum_ig`. The `joint_success` column gives the Max-Min minus Sum difference in joint success rates. A difference of 0.01 represents one percentage point. The `worst_signed` column gives the difference in the mean of the smaller effect across the two questions in each condition. The `mean_signed` column compares the means of both effects.

The prespecified criterion for transfer across answer orders on these images requires positive differences in joint success and the weaker effect, plus a positive lower bound on the descriptive 95% interval for the joint success difference. If Max-Min beats only uniform selection, report only that gain.

If the advantage disappears, compare the oracle across the two orders and examine the gap between the oracle and Max-Min. A lower oracle suggests less opportunity in the candidate sets. A stable upper bound and a widening gap suggest sensitivity of the selection rule to phrasing. Both a falling bound and a widening gap can occur together. This experiment does not test unseen images or identify a neural mechanism.

## Files

| File | Unit and purpose |
| --- | --- |
| `main.csv` | Two orders and six methods, totaling 12 rows. Both orders use the same frozen selections. |
| `summary.csv` | Subgroups by axis, alignment with full-frame changes and IG completeness for both questions. Groups overlap. Empty groups retain counts. Do not add subgroup totals. |
| `contrasts.csv` | Paired differences between methods within each order. For `order=paired`, the difference is reversed minus original and includes only groups defined independently of alignment. |
| `by_pair.csv` | Statistics by object pair and method within each nonempty group. |
| `pairs.csv` | Each of the 640 rows specifies one movement step and one AB goal. BA has the opposite goal. |
| `interventions.csv` | Each of the 2,560 reversed-order rows describes one candidate and one question, including baseline, donor and patched scores, raw change and signed effect. |
| `baselines.csv` | Unmodified scores under both prompts for 720 role–frame combinations, including center frames without geometric labels. A `flip` requires opposite score signs. A `strict_flip` also requires both absolute scores to exceed 0.001. |
| `frozen_plan.csv`, `plan.json` | Candidates, predictions and decisions before intervention. The JSON also records the run signature and original-order audit. |
| `verification.json`, `run.json` | Trajectory checks, model and token IDs, original-score replay errors, Slurm jobs, code and input signatures. |

## Notation and statistics

- AB asks for A relative to B. BA asks for B relative to A. For both questions and both orders, F is the left − right or above − below logit difference at the first answer position. The goal sign is +1 for an increase and −1 for a decrease. The signed effect is the goal sign times the difference between patched F and recipient F for the same question and answer order.
- K_AB and K_BA each contain eight positions. For K_AB, `a` and `at` are the signed IG predictions for AB and BA. For K_BA, `bt` and `b` are the corresponding predictions. The fields `aa`, `ab`, `ba` and `bb` give the measured signed effects after reversal in that same order. The prefix `orig_` denotes the original order. Predictions use no reversed-order scores.
- Among the two candidate sets, `min_pick` maximizes the lower prediction and `sum_pick` maximizes the sum. Fixed AB and fixed BA always use the corresponding set. Uniform selection averages the two sets’ separate metrics. The oracle chooses the set with the larger measured minimum effect after observing both outcomes. It serves as a reference for these two sets only. Ties favor AB.
- Joint success requires both signed effects from the same set to exceed 0.001, independently of answer correctness or flips. Unmodified frame-to-frame changes with absolute magnitude at most 0.001 are `flat`. Larger changes are `with` or `against` the goal according to direction. A condition is `mixed` if the classifications differ across questions. Each order uses its own groups.
- The `source_success` column checks whether the question supplying the positions achieves its goal. The `cross_success` column checks the other question. Using K_AB tests transfer to BA, and using K_BA tests transfer to AB.
- The primary analysis uses `subset=all`. The `both_valid` subset retains only conditions where both original segment IG checks passed. The analysis averages within object pairs and then weights each observed pair equally. Paired differences compare methods in the same condition. Descriptive 95% intervals resample object pairs with replacement 20,000 times using seed 4710. A single pair gets no interval. Ten pairs share eight source objects, so the 640 conditions cannot be treated as independent observations.
