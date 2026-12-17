# Evaluating Integrated Gradients for Visual Token Replacement in Spatial Reasoning

Hancheng Xiang · Yale University · CPSC 471/571

Use the CPU instructions below to reproduce all eight tables from saved model outputs. To run Qwen2.5-VL-3B-Instruct again, choose the [Linux GPU](#run-on-a-new-linux-gpu-machine) or [Slurm](#optional-slurm-jobs-on-bouchet) instructions. The paper uses **d > 0.1** for directional success and evaluates answer changes separately.

## Reproduce the paper on CPU

Extract the entire ZIP into a writable folder. On Windows, choose a short extraction path to avoid path length limits. Open a terminal in the extracted folder that contains `rerun.py` and `requirements.txt`. Run all commands in this guide from that folder. The scripts locate the bundled data automatically and write results under `runs/`.

Use Python 3.11 or 3.12. Once NumPy is installed, replay works offline without a GPU, model weights or a cluster account.

```bash
python -m pip install -r requirements.txt
python rerun.py replay
```

On Windows, use `py -3.12` in place of `python` for both commands if needed. The optional `reproduce_windows.cmd` uses the default Python 3 interpreter.

Expected output on the archived data is **64/64 main check groups** and **132/132 appendix checks**. See `runs/replay/validation.json` and `runs/replay/table1.csv` through `table8.csv`. A nonzero exit signals an integrity, analysis or comparison failure. The scripts use raw effects, original scores and candidate data. Expected values are used for verification only. The appendix check reads two greedy results from the saved search summary.

| Result at k = 8 | Endpoint IG | Other results |
| --- | --- | --- |
| Small, directional success | 1,160/1,280 (90.63%) | Gradient × ΔH 52.50%, Random 8.01% |
| Large, answer changes reproduced | 12/63 (19.05%) | Gradient × ΔH 3.17%, Random 0.63% |
| What'sUp, answer changes reproduced | 28/75 (37.33%) | Gradient × ΔH 6.67%, Random 1.47% |
| Small, role swap | Reuse 55.08% | Reselect 90.63% |
| Small, joint selection | Robust 401/640 (62.66%) | Endpoint weights only 331/640 (51.72%) |

See [EXPERIMENTS.md](EXPERIMENTS.md) for the mapping from raw records to Tables 1–8, units, figures and sensitivity checks. [verified/](verified/) contains ready-to-read full precision exports and [validation.json](verified/validation.json). Keep the supplied files intact so the checksum verification succeeds. Configure custom paths with command-line options or environment variables.

**Two thresholds have different roles.** The historical CSV fields named `success` and archived HTML summaries use a run-time cutoff of 0.001. The final analysis recomputes each decision from its continuous score at 0.1. Tables 3B and 6 count or describe prediction changes using the sign of the two-answer logit difference. The directional cutoff never determines a flip. The supplementary three-object control is outside the five experiments and is excluded from all eight tables and the default GPU run.

| Task | Command |
| --- | --- |
| Verify checksums, source images, frames and task manifests | `python rerun.py verify` |
| Replay without a full checksum inventory | `python rerun.py paper` |
| Run the offline tests | `python -m unittest discover -s tests` |
| Export the 460 input frames as a ZIP | `python rerun.py collect --offline` |
| Inspect the cluster plan without submitting jobs | `bash bouchet.sh plan` |

## Optional image reconstruction and detailed reports

The final report uses 8 COCO cutouts and 100 photographs from What'sUp. The 360 COCO frame instances include repeated midpoints, yielding 340 distinct images. Across the five experiments there are 460 input paths and 440 distinct images. The archive also retains 36 source photographs and 72 scenes for a separate three-object control. See [source hashes](datasets/sources.csv) and the [input index](datasets/model_inputs.csv).

To reconstruct all 532 archived inputs from 144 source JPEGs and compare the resulting PNG hashes, run the following commands.

```bash
python -m pip install -r requirements-data.txt
python rerun.py rebuild
```

Open `runs/rebuilt_inputs/validation.json`. Different PNG compression libraries may produce different bytes for identical pixels. The archived PNGs are already included for inference.

On Linux the following optional commands reconstruct the original detailed reports for Experiments 4 and 5 from checkpoints. Use a fresh output location each time. Their historical summaries use the original run-time settings. The paper-level analysis uses the continuous effects in those reports.

```bash
python tools/run_role_joint.py --experiment 4 --action replay --output runs/rebuilt
python tools/run_role_joint.py --experiment 5 --action replay --output runs/rebuilt
```

## Run on a new Linux GPU machine

Use Python 3.11 and a CUDA GPU with at least 24 GiB of memory. An archived FP32 task peaked at about 16.08 GiB. The model weights require about 7.51 GB of disk space and are available separately.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-gpu.txt
python -m pip check
python rerun.py prepare
python rerun.py gpu --offline
```

To start with one real nine-frame task covering both roles and every token budget, replace the last two commands with `python rerun.py prepare --stage smoke` and `python rerun.py gpu --stage smoke --offline`.

`prepare` runs on CPU and can download the pinned weights. You may instead pass `--model` with the local snapshot directory, including the tokenizer and all shards. The runner checks [the snapshot manifest](original/control/endpoint/qwen_snapshot.json) for revision `66285546d2b821cf421d4f5eb2576359d3770cd3` of `Qwen/Qwen2.5-VL-3B-Instruct`. It can reuse existing project and Hugging Face caches. On a new system the default cache is `runs/gpu/cache/`. Keep model and path options consistent across stages.

| Stage | Value of `--stage` | Inputs or dependencies |
| --- | --- | --- |
| Experiments 1 and 2 | `coco` | All 360 COCO frame paths |
| Experiment 3 | `photos` | All 100 What'sUp inputs |
| Experiments 1–3 | `core` | Optional `--index` from 0 to 89 in order of 20 horizontal, 20 vertical and 50 photographic tasks |
| Experiments 4 and 5 | `role`, `joint` | Completed `coco` in the same output tree |
| Appendix B | `greedy` | Completed `photos`. The default uses the bowl and flower. Add `--all-photos` for all 50 pairs. |
| Optional archived control | `control` | The 72 packaged scenes |
| Complete suite | `all` (default) | Runs the five experiments and Appendix B search, then summarizes the results |

After manual stages, run `python rerun.py summarize --output runs/gpu --strict`. Check `analysis/validation.json` in the output tree. Strict mode returns a failure if published values differ at the reported precision. Restore only trusted checkpoints.

## Optional Slurm jobs on Bouchet

Use this workflow only for a new model run on a cluster. Extract the package on shared storage and activate a Python environment with the GPU dependencies listed above. The launch script finds the package from its own location and uses the active `python3` interpreter. The default output is `runs/bouchet/`. Slurm uses your default allocation unless you set `ACCOUNT`.

Preview the eight jobs without submitting them or downloading anything.

```bash
bash bouchet.sh plan
```

Check the printed paths and resources against your allocation. The Bouchet defaults are `education` for CPU jobs, `education_gpu` for GPU jobs and one A40 per GPU job. If your cluster uses other names, set the corresponding variables in your shell and preview the plan again.

| Variable | When to set it |
| --- | --- |
| `ACCOUNT`, `CPU_PARTITION`, `GPU_PARTITION`, `GPUS` | Your cluster requires a specific allocation, partition or GPU request. |
| `PYTHON_BIN` | Workers should use a specific interpreter. For an activated environment, use `export PYTHON_BIN="$(command -v python)"`. |
| `MODEL` | You have a local copy of the pinned model. Set this to its snapshot directory. |
| `OUT` | You want a separate run, for example `export OUT="$PWD/runs/second_run"`. |
| `DATA`, `FRAMES`, `PROJECT` | You want to reuse an external data cache, extracted frames or an existing project with a `work/` directory. All three are optional. |

Use absolute paths visible to every worker for external resources. Cluster jobs run offline by default. If the weights are already in the cache or supplied through `MODEL`, submit with the following command.

```bash
bash bouchet.sh submit
```

If the weights are missing and the preparation node has internet access, use `DOWNLOAD=1 bash bouchet.sh submit` instead. Only preparation can download files. The GPU workers stay offline.

Preparation checks the inputs and weights. The two COCO jobs and the photograph job run next. Role swap and joint selection depend on both COCO jobs. The Appendix B search depends on the photograph job. The last job writes the analysis to `analysis/` under the output directory. Follow progress in `jobs.tsv` and `logs/` there. Use one job chain per output directory. Resume with the same configuration and choose a new output directory if you move the package or change the model or code.

## Scope and provenance

The report is distributed separately. The package includes the input data, experiment code, archived measurements and table exports. [Edition metadata](reference/english_edition.json) records the earlier English translation of the study.

Use the top-level commands in this guide. Some archived logs, task manifests and checksum-verified source files retain the original machine's paths and job IDs. Those entries document past runs. You do not need to create those directories, edit the files or access the original account. The launchers resolve paths on your machine. A new GPU run may differ numerically from the saved outputs.
