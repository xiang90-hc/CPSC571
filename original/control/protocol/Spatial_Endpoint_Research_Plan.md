# Spatial judgments across frames and endpoint attribution

**CPSC 471/571 research plan** · Freeze this protocol before scoring the confirmation set. Keep Qwen2.5-VL-3B-Instruct frozen throughout.

## Two questions about a moving object

A cup moves from above an apple to below it. The model sees each frame independently. The two endpoint images show the scene before and after the move. Does the model change its answer when the cup crosses the apple? What happens when the question names a stationary bottle nearby? Given the two endpoints, can intermediate frames identify eight visual tokens that actually influence the change in judgment?

| Question | What to measure | Evidence |
| --- | --- | --- |
| Which object does the answer follow? | Answers, score differences between candidate words and sampled intervals where answers flip. | Ordinary forwards on three-object scenes. Control for direction, distance, a stationary reference and swapped identities. |
| Do intermediate frames improve endpoint attribution? | Each token's signed contribution to the score change and a fixed set of eight positions. | Actual feature replacements between endpoints, compared with straight-line endpoint IG at the same budget. |
| How far do the results generalize? | Pass counts and differences between methods for each independent triplet. | Publish every result for new triplets that share no development assets. |

**Previous evidence.** On COCO left/right trials with equal replacement budgets, filling extra positions from the path beat random fills by 0.143 for score increases and 0.080 for decreases. It trailed endpoint-only fills by 0.095 and 0.318, respectively. When question wording changed, the temporal method predicted region replacement effects with a mean absolute error of 2.3194, compared with 2.1417 for endpoint IG.

Round 13 found a reversal of the score ordering after translation in only one of two development pairs sharing an apple. A previous vertical study reported that the model selected above for both reversed questions in 111 of 160 images with unequal heights. Relative score order agreed with geometry in 158 images. The most recent audit at the time of this plan did not independently recompute those two vertical statistics.

**Changes to the design.** Keep the 40 endpoint screening trials and 184 total development scores. Add an explicit endpoint attribution algorithm, a control that uses geometry alone to schedule token progress, independent confirmation and stopping rules. At the time of planning, the manifest contained only scenes and geometric labels. All new experiments were pending.

---

# Experiment 1. Ask about the cup and bottle in the same image

## Development scenes and image scores

Use a 448 × 448 canvas with y increasing downward. Place the apple at (224, 224), upper slot U at (84, 168) and lower slot L at (364, 280). Put the cup in U and the bottle in L, then swap their identities in the second layout. Reuse development cutouts 1047723 for the apple, 670367 for the cup and 79735 for the bottle. Fix the sizes, background and orientation. Check visibility masks, overlap and clipping in every frame. Use identical image bytes for the two questions.

Ask “Where is the apple relative to the cup?” and the same question about the bottle. Require one word and test both orders of the options above and below. Always score m = logit(above) − logit(below) at the same answer position. Check the tokenizer, leading space, single-token options and output position. Save both logits, the top token across the vocabulary, the combined probability of the two options and the forced choice. Treat |m| ≤ 0.001 as numerically undecided.

| First layout | Apple relative to cup | Apple relative to bottle |
| --- | --- | --- |
| Baseline, with the apple between the references | below | above |
| Cup moves down 84 px, crossing the apple | above | above |
| Bottle moves down 84 px, away from the apple | below | above |
| Bottle moves up 84 px, crossing the apple | below | below |
| Cup moves up 84 px, away from the apple | below | above |

Each layout has five images. Ten images, two questions and two option orders give 40 scores. The triplet is the independent unit. Both downward moves shift one object by 84 px and give the same mean height across the three centers. The correct cup answers differ. Swapping identities tests simple noun or slot preferences.

**Answer selectivity.** Direction, layout and option order define eight groups. Within each group, ask both questions at baseline, after a crossing and after a move away in the same direction. All six must be correct to pass. Report k/8 and each failure condition. A perfect 8/8 covers the controls for that triplet only.

**Score selectivity.** In images Iu and Il, U and L respectively move the same distance in the same direction. Let mu and ml be the margins for questions about U and L. Set d = +1 for down and −1 for up.

K = d × { [mu(Iu) − mu(Il)] − [ml(Iu) − ml(Il)] } / 2

Use 84 px as the primary displacement. Save the four scores and both differences in each group. A common additive shift in both questions cancels. Positive K indicates the correct relative direction even if the model consistently misses one question.

---

# Experiment 2. Locate changes between the endpoints

## Sample the model's answers along each path

For each identity layout, move U up, U down, L up and L down in separate sequences. Move only one object at a time and sample displacements of 0, 28, 42, 56, 70 and 84 px. A crossing object reaches the apple's height at 56 px. An object moving away stays on its starting side. Run each frame independently. In additional controls, hold both reference objects still and move the apple to y = 140 or 308 to test whether the model tracks the target itself.

| Schedule per triplet | New images | New scores | Question |
| --- | ---: | ---: | --- |
| Baseline and 84 px endpoints in both layouts | 10 | 40 | Does the model track the named reference? Where do errors occur? |
| Intermediate images at 28, 42, 56 and 70 px | 32 | 128 | Are flips early, late or repeated? |
| Only the apple moves | 4 | 16 | Could typical reference positions alone explain the answers? |
| **Total** | **46** | **184** | 176 trials have binary labels. In eight, the named reference is level with the apple. |

**Record changes at the sampled positions.** Save the signed score curve against displacement and the sign changes between neighboring samples. Record the first flip interval, repeated flips, an absence of flips and every undecided point. If a descending cup produces below at 42 px and above at 70 px while the intervening sample is undecided, the data locate the flip only between 42 and 70 px.

Save the raw margin at 56 px. Only the question about the aligned object lacks a binary label. Score the other question as usual. Keep changes in score even when the displayed color or forced choice stays the same. A few samples cannot establish continuous monotonicity.

**Development sequence.** Return the first 40 raw scores, then collect the other 144 using the same image cache. Once technical checks pass, complete the development run regardless of performance. Keep even a 0/8 triplet. Its curves can distinguish a fixed word preference, a premature flip and tracking the wrong object.

**Offline review.** Provide a local gallery organized by layout and direction, with frames in sampling order. Under each frame, show both scores, predicted words and geometric labels. Mark the tokens selected in Experiment 3 on the endpoint images and show their measured effects. Use manifest IDs to select examples and make every error available for inspection.

---

# Experiment 3. Attribute the endpoint change to visual tokens

## How intermediate frames change the integration path

Extract the visual token array H immediately before injection into the language model. Keep preprocessing, the visual grid and position indices fixed. Cache H for the six frames, H₀ through H₅, on each crossing trajectory. Set T = 5. At position j, let D[j] = H[j,T] − H[j,0]. Straight-line endpoint integrated gradients (IG) advances all tokens together from 0% to 100%. The proposed path uses the observed progress of each position. Every intermediate feature interpolates only between that token's endpoints. The benefit of this path integral needs empirical testing.

**1. Estimate token progress.** Measure how far the current representation has moved in the endpoint direction.

r[j,t] = ⟨H[j,t] − H[j,0], D[j]⟩ / ‖D[j]‖²

Set a[j,0] = 0 and a[j,T] = 1. Fit the four internal values of r by equally weighted isotonic least squares, with 0 ≤ a[j,1] ≤ … ≤ a[j,T−1] ≤ 1. Compute projections in float64. When the squared norm is at most 10⁻¹², use the fraction of total displacement. Interpolate linearly between adjacent fitted values.

**2. Construct the path.** Set Z[j](t) = H[j,0] + a[j](t) D[j]. Both questions use the same visual array. Use the direction d from Experiment 1 and retain both raw margins. The objective measures how the score for the moving reference changes relative to the stationary distractor.

F(H) = d × [m_moving(H) − m_stationary(H)]

**3. Compute the attribution.** Use eight midpoint samples on each of the five segments. For each position j, sum the inner products of the gradient of F at Z with that position's feature increment at each step to obtain A[j]. Rank signed A[j] in descending order, breaking ties by token index. Select the first eight without taking absolute values. Use the same integrator for straight-line endpoint IG, with all tokens following the same displacement fraction.

**4. Verify the integral.** Under the usual piecewise differentiability assumptions, the exact integral satisfies Σ A[j] = F(H_T) − F(H₀). Positions with identical endpoints contribute zero. Synchronized progress recovers the straight line. Record residuals for each case. At 40 points use tolerance 0.01 + 0.02 × |F(H_T) − F(H₀)|. If any path fails, double the points for every gradient method to 80 and, if necessary, 160. Report unresolved cases and coverage. Never choose the resolution based on the winning method.

**Why a complete integral can still rank poorly.** For f(x,y) = x + 2y + 4xy from (0,0) to (1,1), straight-line contributions are (3,4). Moving y first gives (5,2). Both sums equal 7, yet replacing x or y alone at the start gives effects of 1 and 2. Ranking x first is wrong. Completeness cannot guarantee that the eight selected tokens will change the decision.

---

# Experiment 3. Compare the methods fairly

Use the four prespecified crossing trajectories per triplet, covering both layouts and both directions. Include incorrect endpoint answers. Fix the objective F, layer, grid, precision and initial above/below order across methods. Before scoring interventions, record hashes of the candidate positions and algorithm settings. Use no greedy search or reselection based on evaluation scores.

| Method | Information used | Purpose |
| --- | --- | --- |
| Straight-line endpoint IG | Features at the two endpoints and gradients. | Primary baseline to beat. |
| Visual progress | Endpoint and four intermediate feature arrays, with the same gradient budget. | Proposed method. |
| Geometric progress | For each grid cell, use area fractions of the target, two references and background. Translate masks with the render. Apply the same projection and monotone fit, falling back to displacement for unchanged areas. No intermediate image encoding is required. | Can rendering geometry alone explain any gain? |
| Endpoint change | Select the eight largest norms ‖D[j]‖. | Are large feature changes sufficient? |

**Measured interventions.** For each fixed set S, insert final features into the first array at S and restore first features in the last array at S. Larger effects are better in both directions.

Insertion = F(H₀[S ← T]) − F(H₀)  
Restoration = F(H_T) − F(H_T[S ← 0])

Score both questions through the language model at each endpoint. Replacing every position should reproduce the other endpoint score. Empty and self-replacements should preserve the original score. Keep S fixed and report transfer to reversed answer order separately.

**Connection to earlier work.** The contrast F partly cancels common shifts. To test which eight tokens change a single endpoint judgment, prespecify another objective, d × m_moving. On the same confirmation trajectories, recompute rankings and effects in both directions for each method. Never reuse the contrast ranking. With 40 points per integral, this adds 120 single-question gradients and eight primary intervention scores per trajectory. Report both objectives separately. Generalization to COCO left/right requires unused horizontal pairs, the old questions, k = 8 and the original signed_delta. Report vertical results separately.

**Reproducibility.** Ordinary image scoring and direct endpoint injection must agree within 0.001 logit in margin. Diagnose larger differences before comparing methods. Require the same endpoint scores. Report intermediate fit residuals, selection overlap, selected positions relative to visible areas at each endpoint and raw endpoint margins. Count image encodings, question forwards, gradients and time separately. Equal budgets cover integration and intervention. Intermediate encodings cost extra.

**Budget.** Three integrals use 120 scalar gradients per trajectory, about 240 single-question gradients for the contrast. Batch to fit memory. Endpoint change needs none. Four methods, two directions and two questions require 16 forwards plus 16 for transfer. Four trajectories per triplet across 12 triplets give 48 trajectories and about 11,520 initial single-question gradients before refinement. Time and document one trajectory before estimating GPU hours.

---

# Independent confirmation and reporting

**Sample and unit of analysis.** Use development examples to debug. Before scoring, lock 12 new triplets that share no cutouts. Separate source photo IDs where available. Each triplet must contain three recognizable objects with distinct names. The manifest fixes the target and both references. Select on geometry and asset quality without viewing model scores. Test both identity assignments. Repeated categories and a fixed template limit generalization. Report shared cutouts in connected groups separately and exclude them from the 12 independent units. If assets run short, report development conclusions and actual coverage.

**Behavior.** Publish k/8, all eight K values, question scores and errors for every triplet. Report how many of the 12 confirmation triplets pass all eight groups, with a binomial interval for the proportion. Average the eight K values per triplet before analyzing their signs. If K is positive but answers fail, claim only a score response. Word choice and relative scores are separate prespecified measures. New identities test replication under this fixed model, rendering template and pair of questions.

**Attribution.** Within each triplet, weight all four crossing trajectories equally, then subtract endpoint IG from the proposed method. Report insertion and reverse restoration separately. Require a mean advantage of at least 0.10 units of F and improvement for at least 10/12 independent triplets in each direction. Publish every raw triplet value. The 0.10 threshold is a design choice, independent of observed noise. With 12 fixed triplets and chance improvement probability at most one half, the one-sided binomial probability of at least 10 wins is about 0.019. Ties do not count as wins. Keep technical failures explicit and report bounds until missing cases are resolved. To claim gains beyond geometry, meet the same criteria against geometric progress. If endpoint change performs similarly to both IG methods, report that the simpler rule achieves comparable effects.

**Run order.** Fix the environment, model revision, assets and manifest. Render and check images on CPU. Return the first 40 scores, then complete all 184 development scores. Verify injection, integration error and intervention direction on one crossing before completing all four. Lock the analysis and confirmation set. Score 12 × 40 = 480 confirmation endpoint trials first. As resources permit, finish attribution and the full 12 × 184 = 2,208 ordinary scores, including those 480. Use separate split directories and pair repeats only within triplets. Prioritize the branch relevant to each claim and state which trials ran.

**Execution and deliverables.** Start from the development manifest with ten real images, 40 scores, raw answers, eight decisions and failure reasons. Document missing resources, version or permission errors. Repair and rerun technical failures. Keep negative results. Resume by scene_id and trial_id with atomic writes. Deliver configuration, model and asset hashes, Slurm IDs, raw rows, summaries, attribution and intervention tables and an offline gallery. Stay with the assigned study until it yields results or a documented blocker.

**Method references.** Sundararajan et al., *Axiomatic Attribution for Deep Networks* (ICML 2017) covers IG and path integrals. Kapishnikov et al., *Guided Integrated Gradients* (CVPR 2021) studies adaptive paths. Goyal et al., *Counterfactual Visual Explanations* (ICML 2019) tests feature replacement. Kamath et al., *What’s “up” with vision-language models?* (EMNLP 2023) compares layouts of identical objects. This project must test its own token progress rule and thresholds.
