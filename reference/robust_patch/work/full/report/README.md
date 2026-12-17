# Joint selection results

This folder contains the archived outputs for Experiment 5. Open [report.html](report.html) for the original analysis, [cases.html](cases.html) for examples or [diagnostics.html](diagnostics.html) for additional checks.

The final report evaluates the selected positions on four held-out prompts. To reproduce Table 5 at the final cutoff of **W > 0.1**, use the complete replication package. From the directory containing `rerun.py`, run the following commands.

```bash
python -m pip install -r requirements.txt
python rerun.py replay
```

Open `runs/replay/table5.csv`. The archived analysis includes other thresholds. The CSV files in this folder contain the underlying measurements.

| File | Contents |
| --- | --- |
| [candidates.csv](candidates.csv) | Candidate token sets |
| [patch_scores.csv](patch_scores.csv) | Scores after replacement |
| [curves.csv](curves.csv) | Original scores |
| [selections.csv](selections.csv) | Selections and evaluations |
| [thresholds.csv](thresholds.csv) | Threshold sensitivity |
