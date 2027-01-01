# cmaq-jax runs on one H200

This package is for **cmaq-jax v1.1.1**. It runs every simulation needed for the cmaq-jax papers on **one** NVIDIA H200 (any GPU with 80 GB or more works), with a single command. You only edit one file of paths.

## What you need

- One H200 GPU node with an NVIDIA driver, plus Python 3.11 or newer. `setup.sh` installs `jax[cuda12]==0.12.1` by default (override with `JAX_VERSION` in `paths.env`), which ships its own CUDA, so no CUDA module is needed.
- About **300 GB of free disk** for outputs. The adjoint and HVP runs write a 3.4 GB state checkpoint for every model hour (about 80 GB for the 23-h adjoint alone), so use scratch if you have it.
- About **128 GB of RAM** on the node.
- The preprocessed **12SE1 bundle** (about 12 GB): `bundle_12se1_48h_v3` with the updated `grid.npz` (from the v1.1.1 preprocessor or `tools/add_phot_albedo_to_bundle.py`). Check that `phot_alb_ref` and `phot_omi_maps` are in `grid.npz`, and that the run header does not list them under `"Defaults in use"`.
- The **EPA CMAQ v6.0 12SE1 reference output**: the folder with `CCTM_ACONC_*.nc`, `CCTM_DRYDEP_*.nc`, `CCTM_WETDEP1_*.nc`, `CCTM_CGRID_*.nc` and the ELMO files. It is public on the CMAS AWS bucket and needs no account:

  ```bash
  aws s3 sync --no-sign-request \
    s3://cmas-cmaq/CMAQv6.0_2022_12SE1_Benchmark_2day/benchmark_outputs/output_CCTM_v6_gcc_Bench_2022_12SE1_cb6r5_ae7_aq/ \
    "$REF_DIR" --exclude '*' --include '*CCTM_ACONC*' --include '*CCTM_ELMO*' --include '*CCTM_AELMO*' \
    --include '*CCTM_DRYDEP*' --include '*CCTM_WETDEP1*' --include '*CCTM_CGRID*'
  ```

## Quick start

```bash
git clone https://github.com/fnrliu/cmaq-jax.git
cd cmaq-jax
cp runs/h200/paths.env.example runs/h200/paths.env
nano runs/h200/paths.env                 # set BUNDLE_DIR, REF_DIR, OUT_ROOT

bash runs/h200/setup.sh                  # on a GPU node: installs, checks GPU and inputs
```

The runs go in two rounds, so that the forward results can be checked before the long sensitivity runs:

**Round 1: steps 0, 1 and 2** (about 2 hours on an A100). Submit step 0 first (the smoke test, about 40 minutes, most of it compiling the adjoint), then steps 1 and 2 if it finishes cleanly. Use whichever scheduler your cluster has:

```bash
sbatch runs/h200/submit_slurm.sh 0       # Slurm
qsub -v STEPS="0" runs/h200/submit_pbs.sh    # PBS / Torque

sbatch runs/h200/submit_slurm.sh 1 2     # then steps 1 and 2 (step 0 is skipped, already done)
qsub -v STEPS="1 2" runs/h200/submit_pbs.sh
```

Then pack the results and send the tarball to Jiachen:

```bash
bash runs/h200/collect.sh                # -> $OUT_ROOT/cmaq_jax_h200_results_<date>.tar.gz
```

**Round 2: steps 3, 4, 5 and 7**, once Jiachen has checked round 1 and says go:

```bash
sbatch runs/h200/submit_slurm.sh 3 4 5 7     # Slurm
qsub -v STEPS="3 4 5 7" runs/h200/submit_pbs.sh
bash runs/h200/collect.sh                    # then send this tarball too
```

Before the first submission, open `submit_slurm.sh` or `submit_pbs.sh` and fill in your partition/queue and account lines (marked `CHANGE_ME`). Submit from the repository root.

## The steps

| Step | What it runs | What it shows |
| :--- | :--- | :--- |
| **0** | Quick pytest. Then a 2-h forward that saves checkpoints, and a 2-h adjoint that reuses them | The install and GPU work. Checkpoint reuse works on a large GPU (it ran out of memory on a 24 GB L4) |
| **1** | 48-h forward with CMAQ's **EBI** chemistry solver, then evaluation against the EPA reference and the 3D audits against EPA's `CCTM_CGRID` at hours 24 and 48 (every species, particle-number profiles, sulfur and NOy budgets; `01_ebi_eval_48h/parity_audits.txt`) | **Main parity result**: cmaq-jax vs CMAQ v6.0 with the same solver, at the surface and aloft |
| **2** | The same 48-h forward with **ROS3**, the solver used for all sensitivities. Evaluation and 3D audits vs EPA, and comparison with step 1 | How much the solver choice matters. Also writes the hour-15/16 restarts used by steps 4 and 5 |
| **3** | 23-h adjoint: Atlanta afternoon surface O3, emission footprints for 10 species. Then five 23-h forward runs with NOx scaled by 0.95/1.00/1.05 and isoprene by 0.90/1.10 | First-order sensitivity maps, checked against brute-force differences of the full model |
| **4** | 8-h Hessian-vector product along domain-wide NOx, then a brute-force NOx/ISOP forward sweep | Second-order sensitivities, checked against real perturbed runs |
| **5** | 8-h DDM and HDDM along the same NOx direction, cross-checked against step 4. Then a 2-h finite-difference and Taylor check, which also runs the adjoint once without the stop-gradient through coarse-mode reverse ISORROPIA and compares both with finite differences | Independent AD paths agree; evidence for the stop-gradient |
| **7** | Three daytime hours from the step-2 restart with EBI and with ROS3, the middle hour traced with the JAX profiler (about 15 min) | Where the GPU time goes, by model operator (chemistry, aerosol, clouds, transport...), for the performance section. Needs the GPU to itself |
| 6 (optional) | Step 2 again with a 4× larger ROS3 step budget (`ros3_max_steps: 512`), compared with step 2 | Results don't depend on the ROS3 budget |

Steps 4, 5, 6 and 7 need step 2 to have finished. Step 6 isn't part of the default run; ask for it with `run_all.sh 6`. Step 7 must not share the GPU with another job, or its timings are meaningless.

Run times measured with v1.1.1 (commit `f49d2be`) on one NVIDIA GH200 across the full package, alongside measured A100 runs (step 1 with v1.1.1 on a 40 GB A100 on Colab; step 2 with v1.1.0 on a 40 GB A100; and a 2-h daytime `ROS3` adjoint check with v1.1.1 on an 80 GB A100). An H200 itself has not been timed with v1.1.1:

| Part | One NVIDIA GH200 (v1.1.1, measured) | One NVIDIA A100 (measured) | Notes |
| :--- | :--- | :--- | :--- |
| Step 0 (smoke test) | 22 min (352 s pytest, 154 s fwd, 829 s adj) | — | pytest, 2-h forward with checkpoints, 2-h smoke adjoint reuse |
| Step 1, 48-h EBI forward | 9.5 min (569 s), with compile | 17 min, with compile (v1.1.1, 40 GB) | GH200: 9.56 s/hr warm (6.62–12.52 s), 13.96 GB peak, chunk 9344 (auto). A100: 16.2 s/hr (11.4–22.2 s), 13.0 GB peak. Eval + audits add ~2 min. |
| Step 2, 48-h ROS3 forward | 16.1 min (963 s), with compile | 27 min, with compile (v1.1.0, 40 GB) | GH200: 17.85 s/hr warm (14.95–20.75 s), 14.13 GB peak, chunk 9344 (auto), 0 unfinished cells (max 15/128 steps). A100 (v1.1.0): 29.6 s/hr (24.9–34.9 s), 13.4 GB peak. Eval + audits add ~2 min. |
| Step 3, 23-h adjoint | 109.5 min (6567 s) | — | GH200: 681 s fwd + 5886 s bwd, 43.8 GB peak; brute-force check (5 × 23-h fwd) took 43.4 min (2601 s). A100 80 GB 2-h v1.1.1 check: 465 s/warm bwd hr, 42.4 GB peak. |
| Step 4, 8-h HVP | 95.5 min (5732 s) | — | GH200: 68.4 GB peak with `guardrails.max_vram_gb: 72`; brute-force sweep (10 × 8-h fwd) took 31.2 min (1875 s). |
| Step 5, 8-h DDM / HDDM + 2-h AD check | 8.2 min (494 s) / 16.2 min (972 s) / 102.9 min (6172 s) | — | GH200 peaks: 18.2 GB (`DDM`), 26.9 GB (`HDDM`), 76.2 GB (`05c_verify_ad`). |

The brute-force runs of steps 3 and 4 cost about as much as the forward runs of the same length. Each hour of model time prints a line like `[Hour 0012] wall= 95.31s | ...` (or `[adjoint bwd 05/23] ...` in the reverse sweep), so the step 0 log gives a first estimate on your GPU. The compile times run on the CPU and don't get faster with a bigger GPU.

### Step 7 profiling environment (JAX 0.12.2)

With the pinned `jax[cuda12]==0.12.1`, step 7 (`07_operator_profile`) hung three times on a GH200 at the start of the profiler trace (0% GPU, no CPU progress). With `jax[cuda12]==0.12.2`, the unmodified step 7 tool finished in under 8 minutes.

To keep steps 0–6 on the pinned `0.12.1` while running step 7 with `0.12.2`, create a second environment **outside `OUT_ROOT`** (so `collect.sh` does not scan or pack files from it) and point `PROFILE_VENV_DIR` to it in `runs/h200/paths.env`:

```bash
PROFILE_VENV=/path/to/venv_profile   # must be outside OUT_ROOT

# With uv:
uv venv --python 3.12 "$PROFILE_VENV"
uv pip install --python "$PROFILE_VENV/bin/python" -e ".[dev]" "jax[cuda12]==0.12.2"

# Or with standard venv/pip:
python3 -m venv "$PROFILE_VENV"
"$PROFILE_VENV/bin/pip" install --upgrade pip
"$PROFILE_VENV/bin/pip" install -e ".[dev]" "jax[cuda12]==0.12.2"
```

Then set in `runs/h200/paths.env`:

```bash
PROFILE_VENV_DIR=/path/to/venv_profile
# PROFILE_TIMEOUT=45m    # optional; default is 45m
```

`run_all.sh` uses `PROFILE_VENV_DIR` for step 7 only and runs it under `timeout` (`PROFILE_TIMEOUT`, default `45m`). If step 7 times out, `run_all.sh` exits non-zero without marking the step done and prints a note naming JAX `0.12.1` as the known cause.

## If something stops

- **Job hit its time limit, or the node crashed:** submit the same command again. Finished parts are skipped (markers in `$OUT_ROOT/.done/`), and the adjoint/HVP runs continue from their on-disk checkpoints.
- **A step failed:** the job stops and prints the last 25 lines of that step's log. All logs are in `$OUT_ROOT/logs/`. Please send the log, or just run `collect.sh` and send the tarball.
- **"ROS3 exhausted max_steps … aborting"** in steps 3–5: this is a deliberate stop that prevents a wasted reverse sweep. Report it; don't rerun.
- **Out of GPU memory:** close other programs on the GPU, then check that `XLA_PYTHON_CLIENT_PREALLOCATE` is `true`. If it still runs out of memory, report it with the log.
- **Step 7 timed out or hung:** JAX `0.12.1` is known to hang at the start of the profiler trace. Create the JAX `0.12.2` profiling environment and set `PROFILE_VENV_DIR` in `paths.env` (see [Step 7 profiling environment (JAX 0.12.2)](#step-7-profiling-environment-jax-0122)).
- **To redo one part:** delete its marker, e.g. `rm $OUT_ROOT/.done/02_ros3_forward`, and resubmit that step.

## Using more than one GPU (optional)

Everything is planned for one GPU. If you have spare GPUs, you can run independent steps at the same time as separate jobs, all with the same `paths.env`:

- Steps 1, 2 and 3 are independent of each other.
- Once step 2 has finished, steps 4 and 5 can run in parallel.

For example, `sbatch runs/h200/submit_slurm.sh 1`, `… 2` and `… 3` together, then `… 4` and `… 5` after step 2. Don't submit the same step twice at once.

## What is in this folder

| File | Purpose |
| :--- | :--- |
| `paths.env.example` | Copy to `paths.env` and set your paths (the only file you edit) |
| `setup.sh` | Creates the Python environment (installing `jax[cuda12]==0.12.1` by default; override via `JAX_VERSION` in `paths.env`), checks the GPU, the bundle (including updated `grid.npz`) and the reference files |
| `run_all.sh` | Runs the steps in order with logging and restart markers |
| `submit_slurm.sh`, `submit_pbs.sh` | Batch wrappers around `run_all.sh` |
| `collect.sh` | Packs summaries, evaluation tables and plots, sensitivity arrays and logs (no hourly fields or checkpoints) |
| `configs/*.yaml` | One config per run. `run_all.sh` fills in your paths and checks every key before anything starts |
| `tools/` | Config rendering, the CMAQ sync-step check, the small cross-check and comparison scripts, and `compare_bundles.py` (optional bundle rebuild check, below) |

`setup.sh` checks that the bundle is the v3 one (its `BUNDLE_MANIFEST.txt` must say `Marine DMS (MGEMIS) : True` and `Per-step BEIS4/STAGE : beis4_per_step=True, stage_gas_per_step=True`) and that the EPA folder has the `CCTM_CGRID` files the 3D audits need. It records the CPU, memory and job id in `logs/setup_report.txt`, and the exact package versions (`pip freeze`), `nvidia-smi` and JAX's environment in `logs/env_freeze.txt`.

`setup.sh` also prints the synchronization step CMAQ would have chosen for each hour, recomputed from the bundle's winds with CMAQ's own rule (the EPA reference has no CMAQ logs). It should say 300 s for all hours, which is the fixed step cmaq-jax uses.

Each run directory also gets `resolved_config.json` and `run_summary.json`. These record the git commit, the GPU, the chunk sizes picked, solver diagnostics and peak memory, so the results can be reproduced. The brute-force sweeps (steps 3 and 4) size their chunks from the GPU's memory like the forward runs and record any ROS3 cells that ran out of steps in `sweep_results.json`.

## Optional: rebuild the bundle yourself

Not needed for the runs above. If you have time after round 1, rebuilding the bundle from the public EPA inputs and comparing it with the shared one is an independent check that the preprocessing is reproducible. It needs about 25 GB for the raw inputs and 12 GB for the bundle, and takes about 15 minutes after the download.

```bash
RAW=/path/to/scratch/raw       # any scratch folder
for p in met/mcipv5.3.3 emis/cb6r5_ae7_aq icbc/cb6r5_ae7_aq surface lightning epic; do
  aws s3 sync --no-sign-request s3://cmas-cmaq/CMAQv6.0_2022_12SE1_Benchmark_2day/$p \
    "$RAW/CMAQv6.0_2022_12SE1_Benchmark_2day/$p"
done
cp configs/preprocess_12se1.yaml /path/to/scratch/preprocess_rebuild.yaml
#   edit it: input_dir: $RAW/CMAQv6.0_2022_12SE1_Benchmark_2day   output_dir: /path/to/scratch/bundle_rebuild
python scripts/preprocess_cmaq.py /path/to/scratch/preprocess_rebuild.yaml
python runs/h200/tools/compare_bundles.py /path/to/scratch/bundle_rebuild "$BUNDLE_DIR"
```

`compare_bundles.py` compares every array and ends with `VERDICT: bundles match` (agreement to float32 precision) or a list of what differs; send its output either way.
