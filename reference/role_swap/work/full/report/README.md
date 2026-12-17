# Reading the role swap report

Extract the results archive and open `report.html` in a browser. The report works offline. Begin with adjacent-frame IG, then compare cumulative path IG and direct endpoint IG on the same endpoint patch. Open `cases.html`, when available, to inspect examples that reuse the same positions.

## Reading the tables

1. Hold the spatial axis, target direction and method fixed. Check whether transfer beats random selection on both directional success and mean signed score change. Then compare transfer against the eight tokens selected by the target question itself.
2. Check how often both questions succeed. The denominator includes conditions where the source question failed. A target success alone cannot show that the same positions shifted both scores in the predicted opposite directions.
3. Expand the aligned, opposed and flat strata. Check whether transfer depends on the score change between intact frames. For the subset where both questions passed IG completeness checks, inspect coverage. For sparse strata, report results for individual object pairs.
4. Compare successful and unsuccessful adjacent-frame examples. Check whether both questions respond to the original spatial motion. Patching visual tokens changes internal model representations. The hybrid representation may have no real image counterpart.

## Tables and columns

| File | Unit of observation |
|---|---|
| `main.csv` | One row per spatial axis, method and target direction. A full run has 12 rows. |
| `summary.csv` | Each main comparison split by four alignment categories and two completeness subsets. A full run has 96 rows. |
| `by_pair.csv` | Means and observation counts for each object pair in each nonempty group. |

- `target_direction` gives the predicted direction after swapping roles. Multiply the change in the target score after patching by +1 for an increase or −1 for a decrease to obtain the signed effect. An effect greater than 0.001 counts as success.
- `cross` evaluates source-selected positions on the target question. `same` uses the target question's own positions. `random` averages the ten original random draws within each condition. `source` records how well the source question met its own directional goal.
- `*_success` is the directional success rate on a scale from 0 to 1. `*_signed` is the mean signed effect. `joint_success` is the rate at which both questions succeeded. `overlap` is the mean number of positions shared by the two top-eight sets for opposite goals.
- `cross_minus_random_*` and `cross_minus_same_*` subtract random selection and target selection, respectively, from transfer. The CSV expresses rate differences as fractions. A difference of 0.05 appears in the HTML as +5.0 percentage points.
- `alignment` uses the target score change between intact frames. `with` means the change follows the target direction. `against` means it opposes the target direction. `flat` means the absolute change is at most 0.001. `all` pools all three strata.
- `subset=all` retains every observation. `subset=both_valid` keeps only observations where both questions passed the relevant original IG completeness checks. `n_pairs` and `n_observations` count included pairs and observations. `eligible_pairs` and `eligible_observations` count them before filtering within the same stratum. Empty strata retain their counts and leave the metrics blank.
- Within each group, average the retained observations for each object pair first, then give all pairs equal weight. Compute paired differences within conditions before aggregating. Resample object pairs with replacement 1,000 times using seed 42. `_lo` and `_hi` give the 2.5th and 97.5th percentiles. Omit intervals when fewer than two pairs remain. Reused object images limit these intervals to a descriptive role. They cannot establish generalization to new objects.

The pooled and individual strata overlap, so summing their trial counts would double-count observations. Only the example selection requires source success. The main table includes every condition.
