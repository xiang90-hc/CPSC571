# Running on Yale Bouchet

The original standalone scripts use Slurm and Conda on Bouchet. They submit installation, download, data preparation and reporting jobs to CPU nodes. Qwen attribution runs on GPU nodes with one A40 (48 GB) per task by default. Transformers computes gradients directly, without vLLM.

## 1. Choose a workflow

To reproduce the paper, follow the [main instructions](../../../README.md) from the package root. Use `python rerun.py replay` for the archived data or `bash bouchet.sh plan` to inspect the cluster jobs before submission.

The following steps document the original standalone pipeline. Work in a separate writable copy of `original/spatial_path_ig/` so that changing the configuration keeps the supplied files intact. On Bouchet, check your storage directories and Slurm allocations with `mydirectories` and `slurm_checkup.sh`. Confirm the partition names and resource limits for your account before submitting jobs.

The model cache, environment, datasets and results default to `work/` under the project code. If the code is in your home directory, set `DATA_ROOT` and `RUN_ROOT` in `configs/cluster.env` to absolute paths in project storage. Bouchet periodically purges scratch storage, so keep a permanent copy of final results elsewhere.

## 2. Configure the environment once

Set Slurm options, paths and environment details in `configs/cluster.env`. Set experiment parameters in `configs/smoke.yaml` and `configs/full.yaml`.

```bash
# Adjust these settings in configs/cluster.env if needed.
DATA_ROOT="/path/to/your/project/spatial_ig_data"
RUN_ROOT="/path/to/your/project/spatial_ig_runs"
ACCOUNT=""   # Leave blank for the default or use an account listed by slurm_checkup.sh.
```

Replace the example directories with actual paths. The default paths work when the package already resides in project storage. Quote values in the configuration so paths containing spaces work.

By default, `ENV_PREFIX` points to `$DATA_ROOT/envs/spatial-ig` and the model cache is in `$DATA_ROOT/huggingface`. This keeps the environment out of the default Conda directory in your home folder. On submission the scripts resolve and save absolute paths.

## 3. Install dependencies

```bash
bash scripts/submit.sh setup
```

The command prints the `Run directory` and setup job ID. Wait until setup succeeds before starting the GPU smoke test. Replace `RUN_DIR` below with the directory printed by the command.

```bash
bash scripts/status.sh RUN_DIR
```

The setup job runs on the CPU `day` partition. It installs Python 3.11, CUDA builds of PyTorch 2.8.0 and torchvision 0.23.0, the pinned dependencies and this project. It then runs `pip check`. Later preparation jobs download the model and datasets.

## 4. Smoke tests

### Optional local CPU test

Run this in an existing CPU Python environment with the dependencies installed.

```bash
bash scripts/local_smoke.sh
```

This test uses a differentiable **mock scorer** and generated images to check data preparation, attribution, replacement, statistics and reporting. It skips the Qwen download. Its outputs have no bearing on the pretrained model's behavior. Keep computationally intensive tests off the Bouchet login node.

### Bouchet GPU test with pretrained Qwen

```bash
bash scripts/submit.sh smoke
```

A CPU preparation job downloads the model weights and prepares a small set of images. It then submits a single-GPU smoke job on `gpu_devel`, followed by automatic reporting. This keeps resource use below that of a full run.

```bash
bash scripts/status.sh RUN_DIR
```

Check model loading, injection consistency, endpoint replacement, IG completeness diagnostics and the report. **A successful run alone establishes neither answer accuracy nor the attribution hypothesis.** Review the diagnostic values.

## 5. Development, full test and real photographs

```bash
# Tune parameters and inspect the development data.
bash scripts/submit.sh dev

# Run the COCO test set and the 50 What'sUp pairs enabled by the default configuration.
bash scripts/submit.sh full

# Run only What'sUp.
bash scripts/submit.sh whatsup
```

Pass another YAML file to change settings without editing Python.

```bash
bash scripts/submit.sh full configs/my_experiment.yaml
```

By default, `full` assigns one array task to each sequence. Each task evaluates the roles enabled in the configuration. `ARRAY_CONCURRENCY=4` limits simultaneous use to four GPUs. Set it to 1 if a longer wait is acceptable. `FULL_TIME` is the time limit **per array task**.

For a fresh installation followed immediately by a full experiment, run the following command.

```bash
bash scripts/submit.sh all
```

This schedules the dependency chain `setup → preparation → GPU array → report`. It is usually better to complete the real GPU smoke test first. The `all` command skips that test.

Each submission creates a run directory and snapshots the code, configuration and cluster settings. Editing the original files later leaves submitted tasks unchanged. Submit a new run to use new settings.

## 6. Monitor, regenerate reports and resume

The submission command immediately displays the preparation job ID. After preparation finishes, the GPU and report job IDs appear in `RUN_DIR/jobs.tsv`.

```bash
bash scripts/status.sh RUN_DIR
squeue -u "$USER"
```

Look in `RUN_DIR/logs/` for each stage's logs.

- `setup-*.out/.err` covers environment setup.
- `prepare-*.out/.err` covers downloads and data preparation.
- `worker-*.out/.err` covers GPU experiments.
- `report-*.out/.err` covers CSV files, plots and summaries.

The report job runs automatically at the end and tries to summarize available results even if some GPU jobs fail. Check the report for completeness. To regenerate it, run the following command.

```bash
bash scripts/submit.sh report RUN_DIR
```

Resubmit incomplete tasks for the same run with the following command.

```bash
bash scripts/submit.sh resume RUN_DIR
```

Resuming reuses the original snapshot. Workers check completion markers and fingerprints to skip verified tasks. Leave the snapshot's code and configuration intact. Start a new run to change the experiment settings.

## 7. Check and adjust resources

```bash
# Print sbatch commands without submitting, downloading or creating a run.
bash scripts/submit.sh --dry-run smoke
bash scripts/submit.sh --dry-run full
```

Set resource defaults in `cluster.env`. Experiment parameters belong in the YAML files.

| Goal | Configuration |
|---|---|
| Reduce concurrency | `ARRAY_CONCURRENCY=1` |
| Allow more time for one task | Increase `FULL_TIME` within the partition limit |
| Switch to H100 for more memory | `FULL_PARTITION="gpu_h100"` and `FULL_GPUS="h100:1"` |
| Use an authorized account | `ACCOUNT="YOUR_ACCOUNT"` |
| Change model, IG steps or sample count | Edit the experiment YAML and submit a new run |

Let Slurm assign the visible GPU. Avoid setting `CUDA_VISIBLE_DEVICES=0` manually. Each worker uses one GPU. Requesting two does not automatically distribute the computation. The PyTorch wheel supplies the required CUDA libraries, so the default setup loads no additional CUDA module.

The `gpu_devel` partition limits the number of submitted and running jobs per user. The smoke test runs tasks sequentially in one job. If another `gpu_devel` job is active, wait for it to finish or choose another authorized partition.

## Official references

- [Bouchet partitions and limits](https://docs.ycrc.yale.edu/clusters/bouchet/)
- [Bouchet storage paths and account lookup](https://docs.ycrc.yale.edu/clusters/bouchet_getting_started/)
- [Conda](https://docs.ycrc.yale.edu/clusters-at-yale/guides/conda/)
- [File transfer](https://docs.ycrc.yale.edu/data/transfer/)
- [Storage and scratch cleanup](https://docs.ycrc.yale.edu/data/hpc-storage/)
