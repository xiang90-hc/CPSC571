# Spatial judgments across frames and endpoint attribution

This directory contains the original Bouchet study, including its [research plan](protocol/Spatial_Endpoint_Research_Plan.pdf). The plan numbers experiments within this earlier study. The three-object control is separate from the five experiments in the final report. For Tables 1–8, use the [package instructions](../../README.md) and [experiment map](../../EXPERIMENTS.md).

The frozen Qwen2.5-VL-3B-Instruct model sees a target and two reference objects. Behavioral trials measure whether its answers track the object named in the question. For attribution, four intermediate images estimate how far each visual token has progressed between the first and last images. Interventions replace the eight selected tokens directly between the two endpoints. The primary baseline is straight-line endpoint integrated gradients (IG) with the same integration budget. Two additional controls use geometric progress and the magnitude of the change in endpoint features.

## Inspect the archived run

Open [the offline gallery](reference/index.html) after extraction. It embeds the frames and shows the questions, model scores and predicted words. For crossing trajectories, the endpoint images show each method's eight selected positions and measured replacement effects. The PNGs are in `data/dev_images/` and the original measurements are in `reference/`.

Bouchet development job **35894521** covered one triplet, 46 images and 184 scores. Of the 176 trials with binary ground truth, the model answered 108 correctly. It passed 2 of the 8 strict endpoint groups. The four historical attribution trajectories used the difference between the two question scores. New GPU runs independently rank and intervene on tokens for a second objective that uses only the question about the moving reference. The report separates these objectives. The confirmation split runs separately.

The English gallery was regenerated from the archived measurements. The local evidence receipt records the source gallery and receipt hashes alongside the updated gallery hash. Historical run metadata retain the original research plan hash. Frozen cohorts can be checked against the exact English translation of that plan.

## Reproduce the supplementary control

From the package root, install the CPU dependencies in the [main README](../../README.md) and run the following command.

```bash
python tools/run_control.py --replay --output runs/extra
```

This reads 192 archived scores for 96 comparisons across 72 images. Inspect `runs/extra/control/comparisons.csv` and `runs/extra/control/summary.json`. The [archived comparison table](../../reference/control/comparisons.csv) is included for reference.

For new inference on those 72 images, use the Linux GPU environment described in the package README and run these commands from the same package root.

```bash
python rerun.py prepare --stage control
python rerun.py gpu --stage control --offline
```

## Earlier study

The development gallery above describes one triplet. The broader [research plan](protocol/Spatial_Endpoint_Research_Plan.md) describes a separate confirmation protocol. The archived control here evaluates the endpoint comparisons only. The legacy launcher in this directory uses its own settings, separate from the launcher at the package root. It can reuse an external project, Python executable and model snapshot through `ENDPOINT_PROJECT`, `ENDPOINT_PYTHON` and `ENDPOINT_MODEL`. The original environment, model weights and full COCO cache are external.
