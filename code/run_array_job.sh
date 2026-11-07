#!/bin/bash
#PBS -l matlab=1
# One sub-job of the PBS job array submitted by submit_array.sh.
# This is how we ran the experiments on the MetaCentrum grid (OpenPBS).
#
# PBS_ARRAY_INDEX (1..8280) is decoded into (FID, DIM, INSTANCE). The sub-job copies
# PLATEMO_BBOB to the local scratch of the node, runs one experiment in MATLAB and copies
# the COCO output (exdata/) to data_results/<ALG>/<ALG>_FID<FID>_DIM<DIM>_INST<INSTANCE>/.
# Variables from qsub -v: ALG, MAX_EVALS_MULT (budget = MAX_EVALS_MULT * D), WALLTIME.

# --- 1. index -> experiment: INSTANCE changes fastest, then DIM, then FID ---
DIMS=(2 3 5 10 20 40)
IDX0=$(( PBS_ARRAY_INDEX - 1 ))
INSTANCE=$(( IDX0 % 15 + 1 ))
DIM=${DIMS[$(( IDX0 / 15 % 6 ))]}
FID=$(( IDX0 / 15 / 6 + 1 ))

TARGET="$PBS_O_WORKDIR/data_results/$ALG/${ALG}_FID${FID}_DIM${DIM}_INST${INSTANCE}"
echo "ALG=$ALG FID=$FID DIM=$DIM INSTANCE=$INSTANCE node=$(hostname) start=$(date)"

# already done in an earlier submission
if [ -f "$TARGET/.SUCCESS" ]; then
    echo "SKIP: $TARGET exists"
    exit 0
fi

# --- 2. run MATLAB on the local scratch ---
trap clean_scratch EXIT   # MetaCentrum utility, cleans $SCRATCHDIR

# On MetaCentrum we used a copy of PLATEMO_BBOB in which the COCO MATLAB interface
# was already built by setup_BBOB.m (coco-experiment/build/matlab).
cp -r "$PBS_O_WORKDIR/PLATEMO_BBOB" "$SCRATCHDIR/" || exit 1
cd "$SCRATCHDIR/PLATEMO_BBOB" || exit 1
module add matlab || exit 1
export TMPDIR="$SCRATCHDIR"   # MATLAB temp files on the scratch, not in /tmp

# Stop MATLAB at 90 % of the walltime, so that the COCO output written so far is still copied.
TIMEOUT_SEC=$(( $(echo "$WALLTIME" | awk -F: '{print $1*3600 + $2*60 + $3}') * 9 / 10 ))
timeout "$TIMEOUT_SEC" matlab -nodisplay -nodesktop -nosplash -singleCompThread -batch \
    "script_run_experiment_extended('${ALG}',${FID},${INSTANCE},${DIM},${MAX_EVALS_MULT});" \
    > matlab.log 2>&1
echo "MATLAB exit code: $? (124 = timeout)"
tail -30 matlab.log

# --- 3. copy the COCO output; .SUCCESS lets a resubmitted sub-job skip this experiment ---
if ! ls exdata/*/*.info > /dev/null 2>&1; then
    echo "ERROR: no COCO output in exdata/"
    exit 1
fi
mkdir -p "$TARGET"
cp -r exdata/* "$TARGET/" || exit 1
touch "$TARGET/.SUCCESS"
echo "done: $(date)"
