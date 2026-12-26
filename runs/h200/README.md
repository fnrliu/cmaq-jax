# cmaq-jax runs on one H200

This folder runs every simulation needed for the cmaq-jax papers on **one** NVIDIA H200 (any GPU with 80 GB or more works), with a single command. You only edit one file of paths.

## What you need

- One H200 GPU node with an NVIDIA driver, plus Python 3.11 or newer. The pip-installed JAX ships its own CUDA, so no CUDA module is needed.
- About **300 GB of free disk** for outputs. The adjoint and HVP runs write a 3.4 GB state checkpoint for every model hour (about 80 GB for the 23-h adjoint alone), so use scratch if you have it.
- About **128 GB of RAM** on the node.
- The preprocessed **12SE1 bundle** (about 12 GB): the folder `bundle_12se1_48h_v3` with `grid.npz`, `init_state.npz`, `beis_soilout.npz` and `hourly/`. Jiachen shares it as a Google Drive folder. Use this v3 bundle, not an older one: besides the marine DMS emissions and the formaldehyde surface exchange, it lets the model compute biogenic emissions, gas dry-deposition velocities, vertical mixing (`Kz`), and solar zenith angle every 5-minute step, as CMAQ does. For `v1.1.1` photolysis parity (per-step spectral surface albedo and CMAQ `o3totcol.f` daily-map ozone column timing), `grid.npz` must also include `phot_alb_ref`/`phot_alb_scheme` and `phot_omi_*` daily maps: new preprocessing writes them automatically, or `tools/add_phot_albedo_to_bundle.py` writes an updated `grid_with_albedo.npz` (and `BUNDLE_MANIFEST_with_albedo.txt`) beside the untouched v3 originals so you can point a local bundle copy/symlink at it without redoing `hourly/`. If either field is missing from `grid.npz`, `v1.1.1` prints a `WARNING` and lists the fallback in the `"Defaults in use"` header block and `run_summary.json` (`defaults_in_use`). `BUNDLE_MANIFEST.txt` inside the bundle records how it was made.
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

Run times measured on one A100 (Colab). Steps 1 and 2 were measured with the v1.1 speed changes on a 40 GB A100. Steps 0 and 3 are older, from an 80 GB A100 before the latest physics updates, so treat them as rough guides. An H200 should be faster, but v1.1 hasn't been timed on one:

| Part | A100 80 GB, measured | Notes |
| :--- | :--- | :--- |
| Step 0 | ~40 min | pytest ~10 min; the 2-h smoke adjoint spends ~17 min compiling its reverse pass |
| Step 1, 48-h EBI forward | 17 min, with compile | 17.0 s per model hour on average (12 to 22 s) |
| Step 2, 48-h ROS3 forward | 27 min, with compile | 29.6 s per model hour on average (25 to 35 s) |
| Step 3, 23-h adjoint | ~3.5 h | forward sweep ~63 s per hour (includes writing the hourly checkpoint), reverse ~8.4 min per hour after a ~15-min compile; peak GPU memory 43 GB |

The brute-force runs of steps 3 and 4 cost about as much as the forward runs of the same length. Each hour of model time prints a line like `[Hour 0012] wall= 95.31s | ...` (or `[adjoint bwd 05/23] ...` in the reverse sweep), so the step 0 log gives a first estimate on your GPU. The compile times run on the CPU and don't get faster with a bigger GPU.

## If something stops

- **Job hit its time limit, or the node crashed:** submit the same command again. Finished parts are skipped (markers in `$OUT_ROOT/.done/`), and the adjoint/HVP runs continue from their on-disk checkpoints.
- **A step failed:** the job stops and prints the last 25 lines of that step's log. All logs are in `$OUT_ROOT/logs/`. Please send the log, or just run `collect.sh` and send the tarball.
- **"ROS3 exhausted max_steps … aborting"** in steps 3–5: this is a deliberate stop that prevents a wasted reverse sweep. Report it; don't rerun.
- **Out of GPU memory:** report it with the log. If the GPU is shared with other jobs, set `max_vram_gb:` under `guardrails:` in the YAML, or ask Jiachen.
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
| `setup.sh` | Creates the Python environment, checks the GPU, the bundle and the reference files |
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
