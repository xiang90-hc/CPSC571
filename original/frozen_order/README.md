# Frozen Order. Reversing answer options with fixed visual attributions

This supplementary study asks whether positions chosen under one answer order still move the two role scores in opposite directions when the choices are reversed. Its primary comparison is the difference in joint success rates between Max-Min IG and Sum IG. The archived study used a cutoff of 0.001. The final paper evaluates both answer orders under a different joint selection protocol in Experiment 5.

For the five experiments in the paper, follow the [package instructions](../../README.md) and [experiment map](../../EXPERIMENTS.md). The [Frozen Order report](../../reference/frozen_order/work/full/report/report.html), [case gallery](../../reference/frozen_order/work/full/report/cases.html) and [fixed selection plan](frozen_plan.csv) are available offline.

## Check the archived selections

After installing the CPU dependencies, run the following commands from the package root on Linux. The audit uses the bundled inputs and does not run model inference.

```bash
cd original/frozen_order
python -B experiment.py audit
```

Leave `reference.zip` and the compressed Role Swap interventions in this directory. They supply the original IG values and measured effects.

## Fixed experimental design

1. The 40 trajectories each move one object, with 20 trajectories per axis. Each trajectory has nine frames and eight adjacent steps. Each step has two conditions, raising AB and lowering BA or lowering AB and raising BA. This gives 640 conditions.
2. For AB and BA separately, sort the 256 original segment IG contributions in the desired direction using a stable sort. Keep eight positions per question and favor lower indices in ties. All predictions for the candidates K_AB and K_BA use only the original IG values. A target increase has sign +1 and a decrease has sign −1. Summing signed IG over each candidate for the two roles gives A(K) and B(K).
3. Compare fixed AB, fixed BA, uniform selection, Sum IG, Max-Min IG and an oracle evaluated in hindsight. Sum IG maximizes A(K) + B(K). Max-Min IG maximizes min(A(K), B(K)). Use double precision and choose K_AB on ties. The two IG rules disagree on 336 of 640 conditions. All conditions remain in the analysis.
4. Freeze all candidates, prompts and decisions and verify their SHA-256 digest. Replace only “left or right” with “right or left” and “above or below” with “below or above”. The AB and BA object roles stay the same. The score at the first answer position remains the left − right or above − below logit difference. All candidates go into `work/full/plan.json` before the first model call. The reversed prompt requires no gradients or new selections.
5. At eight visual positions, replace the features of recipient frame i with those of donor frame i+1. Score both candidates on both questions, yielding four scores per condition, 2,560 patches and 720 unmodified scores under reversed order. For each trajectory, also verify the 18 original-order baselines and two original interventions at the first step. Check identity and full replacements under reversed order. When original images are available, compare four scores from direct frame 0 inference with their counterparts from feature injection. Replay tolerance is 0.005 + 0.0005 × the absolute reference value. A breach stops the run. Effect size never determines sample inclusion.
6. For each question, subtract its unmodified score from the patched score under the same reversed prompt and role. Multiply the difference by the goal sign. Both signed changes must strictly exceed 0.001 for joint success. Also report the smaller measured effect, mean effect, source success and transfer success. Group by axis, alignment and original IG validity. Average within object pairs, then give pairs equal weight in a paired bootstrap with 20,000 draws and seed 4710. See `README_report.md` for the planned decision criteria.
7. Reference success counts under the original order are 514/640 for Max-Min, 480/640 for Sum, 927/1280 for uniform selection and 545/640 for the oracle. The exploratory comparison and reversal test reuse the same scenes, so these data cannot establish generalization to new images. This study covers only the option-order check from Section 7 of the original study design.

## Inputs for the standalone scripts

The legacy launcher defaults to the sibling project `../spatial_path_ig`. Its original `work/` directory, environment and model weights are external. To use a separate installation, set `ORDER_ORIGINAL`, `ORDER_EXPERIMENTS`, `ORDER_PYTHON` and `ORDER_SNAPSHOT` to the absolute paths of your project root, experiment directory, Python executable and model snapshot.

The study used Qwen2.5-VL-3B-Instruct, Transformers 4.57.1, PyTorch 2.8.0+cu128, FP32, the math SDPA backend, 448 × 448 images and 256 × 2048 visual features after merging.

The program first checks PNG hashes. Missing images trigger a search for the original `features.pt` with a matching fingerprint. This mode uses a solid image to define position encodings and reads all visual features from the cache. When neither source is available, the program tries to reconstruct the images from local COCO images and annotations and checks their hashes. It writes caches, logs and reports only under the local `work/` directory. If source images are unavailable, the case page displays position grids.
