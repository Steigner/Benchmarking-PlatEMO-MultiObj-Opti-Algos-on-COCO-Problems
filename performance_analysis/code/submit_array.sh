#!/bin/bash
# This is how we ran the experiments on the MetaCentrum grid (OpenPBS).
#
# One algorithm = one PBS job array with 92 functions x 6 dimensions x 15 instances
# = 8280 sub-jobs of the bbob-biobj-ext suite. Each sub-job (run_array_job.sh) runs one
# (function, dimension, instance) in MATLAB with a budget of 1e5 * D evaluations.
#
# Usage, on a MetaCentrum frontend in the folder that contains PLATEMO_BBOB/:
#   ./submit_array.sh <ALGORITHM>          e.g. ./submit_array.sh NSGAII
#
# Results: data_results/<ALGORITHM>/<ALGORITHM>_FID<f>_DIM<d>_INST<i>/  (COCO output)
# Logs:    logs/<ALGORITHM>/<index>.log
# Sub-jobs whose result already exists exit at once, so running the same command again
# resubmits only the missing or failed experiments.

set -e
ALG="$1"
if [ -z "$ALG" ]; then
    echo "Usage: $0 <ALGORITHM>"
    exit 1
fi

cd "$(dirname "${BASH_SOURCE[0]}")"
mkdir -p "logs/$ALG"

# Resources of one sub-job: 1 CPU (MATLAB runs with -singleCompThread), 24 GB RAM
# (memory-hungry algorithms such as SSCEA failed with less), 96 h walltime, 10 GB local scratch.
WALLTIME=96:00:00

qsub -N "$ALG" \
     -J 1-8280 \
     -l select=1:ncpus=1:mem=24gb:scratch_local=10gb \
     -l walltime=$WALLTIME \
     -j oe -o "$PWD/logs/$ALG/^array_index^.log" \
     -v ALG="$ALG",MAX_EVALS_MULT=1e5,WALLTIME=$WALLTIME \
     run_array_job.sh
