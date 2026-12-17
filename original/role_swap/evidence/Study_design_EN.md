# Which visual tokens change the model's spatial judgments when objects move?

**CPSC 471 / 571 · Original topic: Explaining Spatial Answer Changes through Visual Token Path Attribution**

Keep the proposal's research question, method, data and two evaluation metrics. Add a single control. Fix the eight visual positions chosen by the original question, repeat the patch under a question that swaps subject and reference object, and test whether the score change reverses. Adjacent frames remain the primary experiment. The endpoint comparison remains an ablation. The recent three-object experiment can provide supplementary evidence.

## 1. How prior work informs the design

| Work from the original proposal | Implications for this study |
|---|---|
| [Kamath et al., What’s “up”, EMNLP 2023](https://aclanthology.org/2023.emnlp-main.568/) | What’sUp tests spatial understanding using different arrangements of the same objects. Retain the paired real-photo validation. The photo pairs have no observed intermediate frames, so they cannot establish the value of a continuous path. |
| [Thrush et al., Winoground, CVPR 2022](https://arxiv.org/abs/2204.03162) | Questions with the same words but different compositions can test sensitivity to relations. Swap only the queried and reference objects, keeping answer order fixed. |
| [Sundararajan et al., Integrated Gradients, ICML 2017](https://proceedings.mlr.press/v70/sundararajan17a.html) | IG completeness constrains the sum of attributions. It provides no guarantee about patching any eight positions in isolation or reversing an intervention's effect after switching questions. |
| [Zhang & Nanda, Activation Patching, ICLR 2024](https://arxiv.org/abs/2309.16042) | The intervention and metric affect the conclusion. Use exactly the same visual representations, positions, donor and recipient for both questions. Compare each score with its own unpatched baseline. |

## 2. What the original proposal has answered

We checked sections 5 and 6 of `Proposal 2(1).pdf` against the original `final_results.zip`. The COCO figures below cover single-object motion, original wording and k = 8. Each axis uses ten object pairs, two choices of moving object and two question roles. For each target direction, this gives 40 endpoint trials or 320 adjacent-frame trials per axis. Repeated observations on a pair are correlated.

### 2.1. Scope of the main result

Compute IG separately for each adjacent pair, select eight positions for the predicted direction and copy values from the later frame to the earlier one. Each cell gives the directional success rate and mean score change in the predicted direction. Negate the raw change when the goal is to lower the score.

| Relation and goal | Adjacent-frame IG | Initial gradient × feature change | Random selection, ten draws |
|---|---:|---:|---:|
| Left/right, decrease | 98.75% / +0.567 | 72.50% / +0.178 | 50.53% / +0.003 |
| Left/right, increase | 97.50% / +0.475 | 75.94% / +0.142 | 47.97% / −0.003 |
| Above/below, decrease | 96.88% / +0.475 | 75.94% / +0.171 | 48.53% / +0.002 |
| Above/below, increase | 97.50% / +0.384 | 70.00% / +0.101 | 49.22% / −0.002 |

All four comparisons meet the proposal's criterion of outperforming random selection on both metrics at equal budget. They also exceed the simple gradient baseline. These percentages measure directional success of the intervention. Spatial answer accuracy should be reported separately. The original table uses `scope = segment` and `method = path_ig` for adjacent frames.

### 2.2. The endpoint ablation gave a negative result for cumulative path IG

Sum signed attributions at each position across the eight segments and choose eight positions once, or compute IG directly between the endpoint representations and choose eight positions. Both methods copy values from frame 8 into frame 0.

| Relation and goal | Cumulative path IG | Direct endpoint IG |
|---|---:|---:|
| Left/right, decrease | 60.0% / +0.202 | 80.0% / +1.423 |
| Left/right, increase | 65.0% / +0.086 | 65.0% / +0.579 |
| Above/below, decrease | 57.5% / +0.264 | 82.5% / +1.220 |
| Above/below, increase | 52.5% / +0.061 | 77.5% / +0.415 |

Direct endpoint IG has a larger mean effect in all four comparisons. Directional success ties for increases on the left/right axis. Local steps span smaller changes and allow positions to be selected again at each step. High local success can therefore coexist with weaker endpoint effects. This result answers the original ablation question.

### 2.3. Additional checks on the same trajectories

Pair rows from the original `patches.csv` files for both axes by experiment, trajectory, role, question and prespecified goal. Each of the 80 trajectory–question combinations has two goals, an increase and a decrease. Of the resulting 160 conditions, 133 succeeded on all eight adjacent steps. Of those, 49 showed an effect in the opposite direction when cumulative path IG selected positions for the endpoint patch.

To keep the same examples for both goals, require 8/8 successes for both an increase and a decrease on the same trajectory and question. This leaves 53 combinations. For these 53, cumulative path IG succeeds on 51/53 when the patch goal agrees with the score change between intact endpoints and 12/53 when it opposes that change. Across all 80 combinations, the corresponding counts are 73/80 and 21/80. Alignment uses the original endpoint score change, independently of the object's physical direction of motion.

This is a post hoc description. Keep the full main table. The selected subset of 53 cannot replace it. Given the difference in difficulty, the next analysis should also report separate strata for each direction.

## 3. Alternatives and two revisions

| Idea | Concern | Decision |
|---|---|---|
| Add templates, answer orders and test sets for three objects | The emphasis could shift toward prompt-format generalization and obscure the original motion attribution question. | Keep completed results as supplementary material and defer new templates and data. |
| Sample different numbers of intermediate frames from the nine-frame sequences | A useful extension, but the existing full-path and direct-endpoint comparison already answers the initial question. Subsampling also changes the path shape. | Defer. |
| Can the same visual positions explain opposite score changes after swapping roles? | The question connects directly to section 5 and the patch test in section 6. Existing attributions can be reused. | Make this the only new experiment. |

**First concern.** Does negative correlation between heatmaps establish that the same positions act in opposite directions? Map correlation measures the overall trend across 256 positions. Of the original 40 single-object trajectories, 39 showed negative correlation for cumulative path IG after swapping roles. Yet pairing AB increases with BA decreases and vice versa gave a mean overlap of only 2.11/8 positions across 80 set pairs. Direct endpoint IG gave 2.99/8. Alternative positions could substitute for one another. **The revised test patches the original positions directly.**

**Second concern.** If the effect reverses, many random positions might behave similarly. If it does not reverse, the target question may itself be hard to influence. **Compare the same target question under random positions and target-selected positions, and report aligned and opposed trials separately.** Retain failures in the main analysis regardless of whether the source succeeded.

## 4. New experiment with swapped roles and fixed positions

### 4.1. Example

A cup moves while a plate stays fixed. AB asks which side of the plate the cup is on. BA asks which side of the cup the plate is on. Both scores use log P(left) minus log P(right). If AB selects eight positions to raise that score, the prediction is that patching those exact eight positions into BA's visual input will lower BA's score. Always compare BA to its own unpatched baseline. This prediction can fail.

### 4.2. Fixed protocol

1. Use the original Qwen2.5-VL-3B-Instruct model in FP32 with 448 × 448 inputs and a 16 × 16 visual grid. Retain the images, questions, answer tokens and score function. Use 20 original single-object trajectories per axis. Report joint translation controls separately.
2. Alternate AB and BA as the source question. For an increase, select the eight highest signed attributions. For a decrease, select the eight lowest. Fix the positions before testing the other question. Preserve tie-breaking, answer order and patch direction. Swap only the objects in the question.
3. In the primary analysis, select positions independently at each of the eight adjacent steps. Copy the later visual representations to the corresponding positions in the earlier frame. In the supplementary comparison, use cumulative path IG and direct endpoint IG to select positions for the same endpoint patch. Read each method's original attribution files. Never reselect positions based on observed target effects.
4. Let d denote the expected source direction, +1 for an increase and −1 for a decrease. Define ΔF as the patched target score minus the original target score. The signed effect for the opposite prediction is R = −d × ΔF. Directional success requires R > 0.001. Also report mean R. Fix the sign at selection time, before measuring the source effect.
5. For the same frames, target direction and k, retrieve two original controls for the target question. The first averages ten random selections. The second uses the target question's own top eight as a reference with no guaranteed upper bound. Also report the fraction where the same positions meet both goals. Target success alone cannot demonstrate reversal for both questions.

### 4.3. Statistics and interpretation

- Split the main table by spatial axis and target direction. Average over moving objects, roles and frames within each pair before giving the ten object pairs equal weight. Report paired differences against random and target selection, individual pair results and descriptive intervals from resampling pairs. Reused objects limit independence and claims of generalization to other objects.
- Compare each goal with the target question's original score change between intact frames. Separate aligned and opposed trials and report absolute changes of at most 0.001 as a third stratum. Keep every observation in the main table. Also report coverage and results for trials where both questions pass the relevant original IG completeness checks.
- If both metrics beat random selection and both questions often reach their targets, some positions appear reusable across roles. Better performance from target selection would indicate value in reselecting positions. If effects hold only in aligned trials, limit the conclusion to those trials. If target selection is also weak, the evidence cannot attribute transfer failures to the role swap alone.
- A reversal alone cannot prove relational understanding. Object names also change order in the question. The intervention alters visual representations supplied to the language model. A local mixture of features may have no real image counterpart.

## 5. Workload, figures and report structure

**Estimated workload at the original scale.** The 40 trajectories × 2 source questions × 2 directions × 8 adjacent steps yield 1,280 new target patch scores. The two endpoint methods add 320, giving 1,600 conditions before accounting for verification, cache hits and baseline forward passes. Reusing original attributions and inputs avoids recomputing IG. If time is limited, prioritize figures and tables, since existing results already address the primary comparison and endpoint ablation.

**Inputs in the replication package.** The [archived experiments](../../../reference/suite/experiments/) are included. Follow the [package instructions](../../../README.md) for replay. For `coco_left_right` and `coco_above_below`, read the task lists, original configurations, `attributions.npz`, `curves.csv`, `patches.csv` and `diagnostics.json`. Keep that directory read-only and write outputs elsewhere. Start with one trajectory per axis. Reproduce existing source scores, top-eight positions and intervention effects before proceeding. If verification fails, check model version, visual positions, question text and baseline scores.

**Report order.** Start with a table comparing adjacent-frame IG, the initial gradient baseline and random selection. Use a second table for the endpoint ablation. Then show role-swap attributions and fixed-position interventions on identical images. Add real What’sUp photographs, backgrounds and wording results. Present the three-object answer-order study as a separate extension with its own denominator.

**Suggested figure.** For each example, plot the original AB and BA score curves over the same nine frames. Mark the same eight positions and show both questions' scores before and after patching. Use a rule fixed in advance to show one joint success and one source success with a target failure. For an empty category, report zero.

**Evidence at the time of this plan.** Sections 2 and 3 use the original archive and checks of existing tables and attribution arrays. Section 4 describes a proposed test. At this stage no new fixed-position transfer scores were available, no experimental code had changed and no jobs had been submitted.
