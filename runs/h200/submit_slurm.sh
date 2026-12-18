#!/usr/bin/env bash
# Slurm batch wrapper. Edit the #SBATCH lines for your cluster (partition/account), then:
#   sbatch runs/h200/submit_slurm.sh          # steps 0-5 and 7
#   sbatch runs/h200/submit_slurm.sh 0        # smoke test only
#   sbatch runs/h200/submit_slurm.sh 1 2      # chosen steps
# Submit from the repository root. If the job hits its time limit, submit it again:
# finished parts are skipped and the adjoint/HVP continue from their checkpoints.
#SBATCH --job-name=cmaq-jax-h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=48:00:00
#SBATCH --output=cmaq-jax-h200-%j.out
##SBATCH --partition=CHANGE_ME
##SBATCH --account=CHANGE_ME
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
bash runs/h200/run_all.sh "$@"
