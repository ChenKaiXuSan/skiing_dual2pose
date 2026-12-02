#!/usr/bin/env bash
# Generate (and with --submit, submit) the NQSV jobs of the journal-revision control experiments.
#
#   bash pegasus/revision/make_control_jobs.sh            # write job scripts only
#   bash pegasus/revision/make_control_jobs.sh --submit   # write and qsub them
#   bash pegasus/revision/make_control_jobs.sh --submit quick unity_dual   # selected jobs only
#
# A run directory is skipped only when its metrics.json records a finished run with the same
# configuration; an interrupted run starts again, and anything else in its place (a smoke run,
# other settings) stops the job. A job that hits its time limit can therefore be resubmitted.
# Outputs go to a new directory under runtime/runs; nothing from earlier experiments is overwritten.
#
# Without job names, --submit submits the current jobs only. Jobs listed in EXPLICIT_ONLY are
# written but submitted only when named: the stream-loss evaluation of Unity, which needs the
# finished unity_dual, unity_left and unity_right runs, and the Ski-PTZ-Pose jobs from before the
# frame-pairing fix (their caches pair every label with an image 12-22 frames later; they are
# kept to reproduce the earlier results).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../runtime/env.sh"
RUN="${REVISION_RUN_DIR:-$DUAL2POSE_RUNTIME/runs/revision_20261201}"
UNITY_CACHE="$DUAL2POSE_REPO/logs/ivc_mmsports_extension/main_baselines/20260906/cache"
SKI_OLD_CACHE="$UNITY_CACHE"                       # original Ski cache: median-constructed reference
SKI_CACHE="$RUN/cache_native"                      # Ski cache with the dataset's native annotations
UNITY_CKPT="$DUAL2POSE_RUNTIME/plans/recovery_20261031_v2/main/unity/checkpoints/66-0.0287-0.0639.ckpt"
SKI_CKPT="$DUAL2POSE_RUNTIME/plans/full_chain_20261030_final_v2/main/ski/checkpoints/last.ckpt"
PY='"$DUAL2POSE_PYTHON" -m dual2pose.experiments.revision'
mkdir -p "$RUN/pbs" "$RUN/logs"

EXPLICIT_ONLY=" loss_unity quick_ski_before_fix base_ski loss_ski dlt_ski_before_fix trivial_ski_before_fix external_ski "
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
  if [ ${#SELECTED[@]} -eq 0 ] && [[ "$EXPLICIT_ONLY" =~ " $name " ]]; then
    echo "wrote $file (submitted only when named)"; return
  fi
  if [ "$SUBMIT" = 1 ]; then
    qsub -o "$RUN/logs/$name.%s.out" -e "$RUN/logs/$name.%s.err" "$file" | tee -a "$RUN/logs/submissions.txt"
  else
    echo "wrote $file"
  fi
}

FUSION="$PY.run_fusion_variants"
TRIVIAL="$PY.trivial_baselines"

# Quick job: evaluation-path check against the submitted Unity checkpoint and the trivial
# baselines on every Unity split.
job quick 04:00:00 \
  "$TRIVIAL --dataset unity --split fold0 --cache-root \"$UNITY_CACHE\" --output \"$RUN/trivial/unity_fold0\" --verify-checkpoint \"$UNITY_CKPT\"" \
  "$TRIVIAL --dataset unity --split avatar:female --cache-root \"$UNITY_CACHE\" --output \"$RUN/trivial/unity_avatar_female\"" \
  "$TRIVIAL --dataset unity --split avatar:male --cache-root \"$UNITY_CACHE\" --output \"$RUN/trivial/unity_avatar_male\""

# Unity, manuscript split (fold 0), five seeds per variant.
job unity_dual 10:00:00 \
  "$FUSION --dataset unity --split fold0 --cache-root \"$UNITY_CACHE\" --output \"$RUN/unity_fold0\" --variants dual --seeds 0 1 2 3 4"
job unity_left 10:00:00 \
  "$FUSION --dataset unity --split fold0 --cache-root \"$UNITY_CACHE\" --output \"$RUN/unity_fold0\" --variants left_only --seeds 0 1 2 3 4"
job unity_right 10:00:00 \
  "$FUSION --dataset unity --split fold0 --cache-root \"$UNITY_CACHE\" --output \"$RUN/unity_fold0\" --variants right_only --seeds 0 1 2 3 4"
job unity_fixed_gate 10:00:00 \
  "$FUSION --dataset unity --split fold0 --cache-root \"$UNITY_CACHE\" --output \"$RUN/unity_fold0\" --variants dual_fixed_gate --seeds 0 1 2 3 4"
job unity_no_residual 10:00:00 \
  "$FUSION --dataset unity --split fold0 --cache-root \"$UNITY_CACHE\" --output \"$RUN/unity_fold0\" --variants dual_no_residual --seeds 0 1 2 3 4"

# Unity, avatar-disjoint splits, three seeds per variant.
job unity_avatar_female 10:00:00 \
  "$FUSION --dataset unity --split avatar:female --cache-root \"$UNITY_CACHE\" --output \"$RUN/unity_avatar_female\" --variants dual left_only right_only --seeds 0 1 2"
job unity_avatar_male 10:00:00 \
  "$FUSION --dataset unity --split avatar:male --cache-root \"$UNITY_CACHE\" --output \"$RUN/unity_avatar_male\" --variants dual left_only right_only --seeds 0 1 2"

# Learned pose-only baselines over seeds (original baseline recipe; revision metrics and splits).
BASELINE="$PY.run_baseline_variants"
job base_unity_tcn 10:00:00 \
  "$BASELINE --dataset unity --split fold0 --cache-root \"$UNITY_CACHE\" --output \"$RUN/unity_fold0_baselines\" --methods tcn --inputs dual left_only right_only --seeds 0 1 2 3 4"
job base_unity_smoothnet 10:00:00 \
  "$BASELINE --dataset unity --split fold0 --cache-root \"$UNITY_CACHE\" --output \"$RUN/unity_fold0_baselines\" --methods smoothnet --inputs dual --seeds 0 1 2 3 4"

# Complete-stream loss with the validity check and single-view fallback. It refuses to start
# unless the dual/left_only/right_only runs of the same data have finished; submit it by name.
LOSS="$PY.evaluate_stream_loss"
job loss_unity 03:00:00 \
  "$LOSS --dataset unity --cache-root \"$UNITY_CACHE\" --runs \"$RUN/unity_fold0\" --output \"$RUN/stream_loss/unity_fold0\""

# Calibrated DLT, filtered DLT and the DLT-residual MLP over seeds.
UNITY_GEOMETRY="$DUAL2POSE_RUNTIME/plans/unity_geometry_v2_20261101T062040Z/results/main_baselines/geometry"
DLT="$PY.run_dlt_variants"
job dlt 04:00:00 \
  "$DLT --dataset unity --cache-root \"$UNITY_CACHE\" --geometry-root \"$UNITY_GEOMETRY\" --output \"$RUN/unity_fold0_dlt\""

# Non-learned references again, now including the sequence-aligned and quality-weighted averages.
job trivial_rules 02:00:00 \
  "$TRIVIAL --dataset unity --split fold0 --cache-root \"$UNITY_CACHE\" --output \"$RUN/trivial/unity_fold0\" --verify-checkpoint \"$UNITY_CKPT\"" \
  "$TRIVIAL --dataset unity --split avatar:female --cache-root \"$UNITY_CACHE\" --output \"$RUN/trivial/unity_avatar_female\"" \
  "$TRIVIAL --dataset unity --split avatar:male --cache-root \"$UNITY_CACHE\" --output \"$RUN/trivial/unity_avatar_male\""

# ---------------------------------------------------------------------------------------------
# Ski-PTZ-Pose with detector outputs paired by dataset frame id.
# The original Ski loaders paired label frame f with the detector file named f, but detector
# files are numbered by position from 0 while frame ids start at 12-22, so both input streams
# were 12-22 frames ahead of the reference. See dual2pose/experiments/revision/build_ski_aligned_root.py.
# Prepared once on the login node (CPU):
#   python -m dual2pose.experiments.revision.build_ski_aligned_root --source "$DUAL2POSE_SKI_ROOT" --output "$SKI_ALIGNED_ROOT"
#   DUAL2POSE_SKI_ROOT="$SKI_ALIGNED_ROOT" python -m dual2pose.experiments.revision.export_ski_native_cache --output "$SKI_AL_CACHE"
#   python -m dual2pose.eval.main_baseline_geometry --dataset ski --cache-root "$SKI_AL_CACHE" --output "$SKI_AL_GEOMETRY" --splits train test --dataset-root "$SKI_ALIGNED_ROOT"
SKI_ALIGNED_ROOT="$RUN/ski_aligned/Ski-PosePTZ-CameraDataset-png"
SKI_AL_CACHE="$RUN/cache_aligned"
SKI_AL_GEOMETRY="$RUN/geometry_aligned"
job ski_al_main 04:00:00 \
  "$TRIVIAL --dataset ski --cache-root \"$SKI_AL_CACHE\" --output \"$RUN/trivial/ski_aligned\"" \
  "$FUSION --dataset ski --cache-root \"$SKI_AL_CACHE\" --output \"$RUN/ski_aligned\" --variants dual left_only right_only dual_fixed_gate dual_no_residual --seeds 0 1 2 3 4" \
  "$LOSS --dataset ski --cache-root \"$SKI_AL_CACHE\" --runs \"$RUN/ski_aligned\" --output \"$RUN/stream_loss/ski_aligned\"" \
  "$FUSION --dataset ski --cache-root \"$SKI_AL_CACHE\" --output \"$RUN/ski_aligned_val_subject4\" --ski-val-subject 4 --variants dual left_only right_only --seeds 0 1 2 3 4"
job ski_al_base 04:00:00 \
  "$BASELINE --dataset ski --cache-root \"$SKI_AL_CACHE\" --output \"$RUN/ski_aligned_baselines\" --methods tcn smoothnet --inputs dual left_only right_only --seeds 0 1 2 3 4" \
  "$DLT --dataset ski --cache-root \"$SKI_AL_CACHE\" --geometry-root \"$SKI_AL_GEOMETRY\" --output \"$RUN/ski_aligned_dlt\""
EXTA="$RUN/ski_aligned_external"
job ski_al_ext 06:00:00 \
  "export DUAL2POSE_SKI_ROOT=\"$SKI_ALIGNED_ROOT\"" \
  "\"\$DUAL2POSE_PYTHON\" -m dual2pose.experiments.run_deciwatch --deciwatch-repo \"\$DECIWATCH_REPO\" --train-cache \"$SKI_AL_CACHE/ski/train\" --test-cache \"$SKI_AL_CACHE/ski/test\" --output-dir \"$EXTA/deciwatch\" --device cuda:0 --epochs 70 --seed 4321 || echo STEP_FAILED deciwatch" \
  "\"\$DUAL2POSE_PYTHON\" -m dual2pose.experiments.run_stride_external --cache-dir \"$SKI_AL_CACHE/ski/test\" --dataset-root \"$SKI_ALIGNED_ROOT\" --output-dir \"$EXTA/stride\" --stride-repo \"\$STRIDE_REPO\" --checkpoint \"$DUAL2POSE_REPO/ckpt/external/stride_latest_epoch.bin\" --device cuda:0 --limit 0 --max-seconds 2592000 || echo STEP_FAILED stride" \
  "(\"\$DUAL2POSE_PYTHON\" -m dual2pose.experiments.prepare_metapose --cache-dir \"$SKI_AL_CACHE/ski/train\" --dataset-root \"$SKI_ALIGNED_ROOT\" --output-dir \"$EXTA/metapose_data/train\" --supervision && \"\$DUAL2POSE_PYTHON\" -m dual2pose.experiments.prepare_metapose --cache-dir \"$SKI_AL_CACHE/ski/test\" --dataset-root \"$SKI_ALIGNED_ROOT\" --output-dir \"$EXTA/metapose_data/test\" && \"\$DUAL2POSE_TF_PYTHON\" -m dual2pose.experiments.run_metapose_stable train --train-dir \"$EXTA/metapose_data/train\" --output-dir \"$EXTA/metapose_train\" --metapose-repo \"\$METAPOSE_REPO\" --require-gpu && \"\$DUAL2POSE_TF_PYTHON\" -m dual2pose.experiments.run_metapose_stable export --train-run \"$EXTA/metapose_train\" --test-dir \"$EXTA/metapose_data/test\" --output-dir \"$EXTA/metapose_predictions\" && \"\$DUAL2POSE_PYTHON\" -m dual2pose.eval.evaluate_metapose --run-dir \"$EXTA/metapose_predictions\" --output-dir \"$EXTA/metapose_eval\" --prediction-origin fresh_training --gauge own) || echo STEP_FAILED metapose"

# TCN baseline on the remaining splits, so that every split on which the proposed model is
# reported also has it: the avatar-disjoint splits and the held-out validation skier.
job base_extra 06:00:00 \
  "$BASELINE --dataset ski --cache-root \"$SKI_AL_CACHE\" --output \"$RUN/ski_aligned_val_subject4_baselines\" --ski-val-subject 4 --methods tcn --inputs dual --seeds 0 1 2 3 4" \
  "$BASELINE --dataset unity --split avatar:female --cache-root \"$UNITY_CACHE\" --output \"$RUN/unity_avatar_female_baselines\" --methods tcn --inputs dual --seeds 0 1 2" \
  "$BASELINE --dataset unity --split avatar:male --cache-root \"$UNITY_CACHE\" --output \"$RUN/unity_avatar_male_baselines\" --methods tcn --inputs dual --seeds 0 1 2"

# ---------------------------------------------------------------------------------------------
# Ski-PTZ-Pose before the frame-pairing fix (submitted only when named; see EXPLICIT_ONLY).
# SKI_OLD_CACHE uses the median-constructed reference and SKI_CACHE the dataset annotations; in
# both, every label is paired with the estimate of an image 12-22 frames later. These jobs
# reproduce the earlier results reported for comparison in the supplement.
job quick_ski_before_fix 04:00:00 \
  "$TRIVIAL --dataset ski --cache-root \"$SKI_OLD_CACHE\" --output \"$RUN/trivial/ski_constructed_reference\" --verify-checkpoint \"$SKI_CKPT\"" \
  "$TRIVIAL --dataset ski --cache-root \"$SKI_CACHE\" --output \"$RUN/trivial/ski_native\"" \
  "$FUSION --dataset ski --cache-root \"$SKI_CACHE\" --output \"$RUN/ski_native\" --variants dual left_only right_only dual_fixed_gate dual_no_residual --seeds 0 1 2 3 4" \
  "$FUSION --dataset ski --cache-root \"$SKI_CACHE\" --output \"$RUN/ski_native_val_subject4\" --ski-val-subject 4 --variants dual left_only right_only --seeds 0 1 2 3 4" \
  "$FUSION --dataset ski --cache-root \"$SKI_OLD_CACHE\" --output \"$RUN/ski_constructed_reference\" --variants dual left_only right_only --seeds 0 1 2 3 4"
job base_ski 04:00:00 \
  "$BASELINE --dataset ski --cache-root \"$SKI_CACHE\" --output \"$RUN/ski_native_baselines\" --methods tcn smoothnet --inputs dual left_only right_only --seeds 0 1 2 3 4"
job loss_ski 01:00:00 \
  "$LOSS --dataset ski --cache-root \"$SKI_CACHE\" --runs \"$RUN/ski_native\" --output \"$RUN/stream_loss/ski_native\""
SKI_GEOMETRY="$RUN/geometry_native"   # python -m dual2pose.eval.main_baseline_geometry --dataset ski --cache-root $SKI_CACHE --output $SKI_GEOMETRY --splits train test
job dlt_ski_before_fix 04:00:00 \
  "$DLT --dataset ski --cache-root \"$SKI_CACHE\" --geometry-root \"$SKI_GEOMETRY\" --output \"$RUN/ski_native_dlt\""
job trivial_ski_before_fix 02:00:00 \
  "$TRIVIAL --dataset ski --cache-root \"$SKI_OLD_CACHE\" --output \"$RUN/trivial/ski_constructed_reference\" --verify-checkpoint \"$SKI_CKPT\"" \
  "$TRIVIAL --dataset ski --cache-root \"$SKI_CACHE\" --output \"$RUN/trivial/ski_native\""
# Published-method adaptations with the recorded commands of the original experiments (same
# seeds and budgets) on SKI_CACHE. STRIDE and MetaPose read detector files from the original
# root, which the readers refuse unless the earlier pairing is requested explicitly.
EXT="$RUN/ski_native_external"
SKI_DATA="$DUAL2POSE_SKI_ROOT"
job external_ski 06:00:00 \
  "export DUAL2POSE_SKI_LEGACY_POSITION_PAIRING=1" \
  "\"\$DUAL2POSE_PYTHON\" -m dual2pose.experiments.run_deciwatch --deciwatch-repo \"\$DECIWATCH_REPO\" --train-cache \"$SKI_CACHE/ski/train\" --test-cache \"$SKI_CACHE/ski/test\" --output-dir \"$EXT/deciwatch\" --device cuda:0 --epochs 70 --seed 4321 || echo STEP_FAILED deciwatch" \
  "\"\$DUAL2POSE_PYTHON\" -m dual2pose.experiments.run_stride_external --cache-dir \"$SKI_CACHE/ski/test\" --dataset-root \"$SKI_DATA\" --output-dir \"$EXT/stride\" --stride-repo \"\$STRIDE_REPO\" --checkpoint \"$DUAL2POSE_REPO/ckpt/external/stride_latest_epoch.bin\" --device cuda:0 --limit 0 --max-seconds 2592000 || echo STEP_FAILED stride" \
  "(\"\$DUAL2POSE_PYTHON\" -m dual2pose.experiments.prepare_metapose --cache-dir \"$SKI_CACHE/ski/train\" --dataset-root \"$SKI_DATA\" --output-dir \"$EXT/metapose_data/train\" --supervision && \"\$DUAL2POSE_PYTHON\" -m dual2pose.experiments.prepare_metapose --cache-dir \"$SKI_CACHE/ski/test\" --dataset-root \"$SKI_DATA\" --output-dir \"$EXT/metapose_data/test\" && \"\$DUAL2POSE_TF_PYTHON\" -m dual2pose.experiments.run_metapose_stable train --train-dir \"$EXT/metapose_data/train\" --output-dir \"$EXT/metapose_train\" --metapose-repo \"\$METAPOSE_REPO\" --require-gpu && \"\$DUAL2POSE_TF_PYTHON\" -m dual2pose.experiments.run_metapose_stable export --train-run \"$EXT/metapose_train\" --test-dir \"$EXT/metapose_data/test\" --output-dir \"$EXT/metapose_predictions\" && \"\$DUAL2POSE_PYTHON\" -m dual2pose.eval.evaluate_metapose --run-dir \"$EXT/metapose_predictions\" --output-dir \"$EXT/metapose_eval\" --prediction-origin fresh_training --gauge own) || echo STEP_FAILED metapose"
