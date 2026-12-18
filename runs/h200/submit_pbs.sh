#!/usr/bin/env bash
# PBS / Torque batch wrapper. Edit the #PBS lines for your cluster (queue/project), then:
#   qsub runs/h200/submit_pbs.sh                       # steps 0-5 and 7
#   qsub -v STEPS="0" runs/h200/submit_pbs.sh          # smoke test only
#   qsub -v STEPS="1 2" runs/h200/submit_pbs.sh        # chosen steps
# Submit from the repository root. If the job hits its wall time, submit it again:
# finished parts are skipped and the adjoint/HVP continue from their checkpoints.
#PBS -N cmaq-jax-h200
#PBS -l select=1:ncpus=16:ngpus=1:mem=128gb
#PBS -l walltime=48:00:00
#PBS -j oe
##PBS -q CHANGE_ME
##PBS -A CHANGE_ME
# (Older Torque systems use instead:  #PBS -l nodes=1:ppn=16:gpus=1,mem=128gb)
set -euo pipefail
cd "${PBS_O_WORKDIR:-.}"
# shellcheck disable=SC2086
bash runs/h200/run_all.sh ${STEPS:-}
