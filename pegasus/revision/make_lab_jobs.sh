#!/usr/bin/env bash
# Generate (and with --submit, submit) the NQSV jobs of the five-participant laboratory experiment
# (leave-one-participant-out training; dual model, matched single-view refiners, trivial corrections).
#
#   bash pegasus/revision/make_lab_jobs.sh             # write job scripts only
#   bash pegasus/revision/make_lab_jobs.sh --submit    # write and qsub all of them
#   bash pegasus/revision/make_lab_jobs.sh --submit lab_mhr_random_dual   # selected jobs only
#
# One job per neck convention x initialization x variant: 5 folds x 5 seeds = 25 runs, about
# 2 minutes each on a GPU. Finished runs (same configuration) are skipped, so a job can be
# resubmitted. The frozen-model evaluation (evaluate_lab_frozen) runs on the login node in
# under a minute and is not a job. Outputs: runtime/runs/revision_20261201/lab1204/loso.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../runtime/env.sh"
RUN="${REVISION_RUN_DIR:-$DUAL2POSE_RUNTIME/runs/revision_20261201}"
OUT="$RUN/lab1204/loso"
PY='"$DUAL2POSE_PYTHON" -m dual2pose.experiments.revision.run_lab_variants'
mkdir -p "$RUN/pbs" "$RUN/logs"

SUBMIT=0; SELECTED=()
for arg in "$@"; do if [ "$arg" = "--submit" ]; then SUBMIT=1; else SELECTED+=("$arg"); fi; done

job() {  # job <name> <hh:mm:ss> <command lines...>
  local name="$1" limit="$2"; shift 2
  local file="$RUN/pbs/$name.pbs"
  {
    echo '#!/usr/bin/env bash'
    echo '#PBS -A HP260146'
    echo '#PBS -q gen_S'
    echo "#PBS -l elapstim_req=$limit"
    echo "#PBS -N rev_$name"
    echo 'set -euo pipefail'
    echo "source \"$DUAL2POSE_REPO/pegasus/runtime/env.sh\""
    echo "cd \"$DUAL2POSE_REPO\""
    echo 'nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true'
    echo "git -C \"$DUAL2POSE_REPO\" rev-parse HEAD"
    for line in "$@"; do echo "$line"; done
    echo 'echo JOB_COMPLETE'
  } > "$file"
  if [ ${#SELECTED[@]} -gt 0 ] && [[ ! " ${SELECTED[*]} " =~ " $name " ]]; then return; fi
  if [ "$SUBMIT" = 1 ]; then
    qsub -o "$RUN/logs/$name.%s.out" -e "$RUN/logs/$name.%s.err" "$file" | tee -a "$RUN/logs/submissions.txt"
  else
    echo "wrote $file"
  fi
}

for neck in mhr shoulder_midpoint; do
  short=${neck%%_*}   # mhr / shoulder
  for init in random unity; do
    for variant in dual left_only right_only; do
      job "lab_${short}_${init}_${variant%%_*}" 04:00:00 \
        "$PY --output \"$OUT\" --neck $neck --init $init --variants $variant --seeds 0 1 2 3 4"
    done
  done
  job "lab_${short}_trivial" 00:30:00 \
    "$PY --output \"$OUT\" --neck $neck --trivial --device cpu"
done
