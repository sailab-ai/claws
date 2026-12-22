#!/usr/bin/env bash
# Full study on one machine. Run inside tmux; every stage is resumable/idempotent.
#   scripts/run_study.sh STUDY [PHASE]
# PHASE: data (bank -> closure -> datasets -> catalog), teacher, acquire (score -> expansion), screen,
#        all (default: data..screen), final (needs ARMS="<arm> d0")
# Env: PY (python, default python),
#      WORKERS (CPU workers, default 32), GPUS (default 0,1,2,3; pass 0,1,2,3,4,5,6,7 for two parallel lanes),
#      NPROC (GPUs per training run, default 4; must match protocol world_size).
#      CLOSURE (default 0: use the model interface in claws/ale/specs/<game>.json, that of the paper's models;
#      1: search the predicted bytes again on this study's rollouts, with every live hardware byte given to the model, and
#      overwrite the interface in that file; needs a full-size study),
#      SELECT_ARMS (acquire: arms to select and expand, default every arm of the protocol).
set -euo pipefail
STUDY=$1
PHASE=${2:-all}
PY=${PY:-python}
WORKERS=${WORKERS:-32}
GPUS=${GPUS:-0,1,2,3}
NPROC=${NPROC:-4}
CLOSURE=${CLOSURE:-0}
export PYTHONPATH=.${PYTHONPATH:+:$PYTHONPATH} OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1 WANDB_MODE=${WANDB_MODE:-disabled}
M="$PY -u -m claws.pipeline"
IFS=, read -ra GPU <<< "$GPUS"
if (( NPROC < 1 || NPROC > ${#GPU[@]} )); then
  echo "Set GPUS and NPROC to a compatible GPU list and process count" >&2
  exit 2
fi
mkdir -p "$STUDY/logs"

train() {  # train GPU_LIST PROFILE ARM SEED
  local log="$STUDY/logs/train_$2_$3_$4.log"
  CUDA_VISIBLE_DEVICES=$1 $PY -u -m torch.distributed.run --standalone --nproc-per-node="$NPROC" \
    -m claws.pipeline.train --study "$STUDY" --profile "$2" --arm "$3" --data-seed "$4" > "$log" 2>&1
}

lanes() {  # run "profile arm seed" jobs, LANES at a time, each on NPROC GPUs
  local -a jobs=("$@") pids=()
  local lanes=$(( ${#GPU[@]} / NPROC )) i=0 failed=0
  while [ $i -lt ${#jobs[@]} ]; do
    pids=()
    for ((l = 0; l < lanes && i < ${#jobs[@]}; l++, i++)); do
      local list; list=$(IFS=,; echo "${GPU[*]:$((l * NPROC)):$NPROC}")
      train "$list" ${jobs[$i]} & pids+=($!)
    done
    for p in "${pids[@]}"; do wait "$p" || failed=1; done
    [ $failed -eq 0 ] || { echo TRAINING_FAILED; exit 1; }
  done
}

if [[ $PHASE == data || $PHASE == all ]]; then
  $M bank --study "$STUDY" --workers "$WORKERS"
  $M roots --study "$STUDY"
  for s in d0 dev final pool; do $M rollouts --study "$STUDY" --set $s --workers "$WORKERS"; done
  if [[ $CLOSURE == 1 ]] && ! grep -qs '"accepted": true' "$STUDY/closure/audit.json"; then
    $M closure --study "$STUDY" --eliminate --samples 1000000 --windows 256 --workers "$WORKERS" --write-spec
  fi
  $M dataset --study "$STUDY"
  $M catalog --study "$STUDY"
fi
if [[ $PHASE == teacher || $PHASE == all ]]; then
  [ -f "$STUDY/runs/teacher/complete.json" ] || train "$(IFS=,; echo "${GPU[*]:0:$NPROC}")" teacher d0 0
fi
if [[ $PHASE == acquire || $PHASE == all ]]; then
  if [ ! -f "$STUDY/confidence/complete.json" ]; then
    pids=()
    for r in "${!GPU[@]}"; do
      CUDA_VISIBLE_DEVICES=${GPU[$r]} $M score --study "$STUDY" --rank "$r" --world "${#GPU[@]}" \
        > "$STUDY/logs/score_$r.log" 2>&1 & pids+=($!)
    done
    for p in "${pids[@]}"; do wait "$p" || { echo SCORING_FAILED; exit 1; }; done
    $M merge --study "$STUDY" --world "${#GPU[@]}"
  fi
  for arm in ${SELECT_ARMS:-$($PY -c "import json,sys;print(' '.join(json.load(open(sys.argv[1]))['selection']['arms']))" "$STUDY/protocol.json")}; do
    $M choose --study "$STUDY" --arm "$arm"
    $M expand --study "$STUDY" --arm "$arm" --workers "$WORKERS"
  done
fi
if [[ $PHASE == screen || $PHASE == all ]]; then
  jobs=()
  read -ra seeds <<< "$($PY -c "import json,sys;print(' '.join(map(str,json.load(open(sys.argv[1]))['training']['screen']['data_seeds'])))" "$STUDY/protocol.json")"
  read -ra arms <<< "d0 $($PY -c "import json,sys;print(' '.join(json.load(open(sys.argv[1]))['selection']['arms']))" "$STUDY/protocol.json")"
  for arm in "${arms[@]}"; do for s in "${seeds[@]}"; do
    [ -f "$STUDY/runs/screen-$arm-order$s/evaluation/summary.json" ] || jobs+=("screen $arm $s")
  done; done
  [ ${#jobs[@]} -eq 0 ] || lanes "${jobs[@]}"
  $M report --study "$STUDY"
fi
if [[ $PHASE == final ]]; then
  # ARMS: space-separated arms for the final model, e.g. ARMS="selected d0" (one lane each).
  jobs=()
  for arm in ${ARMS:?set ARMS=\"<arm> d0\"}; do
    [ -f "$STUDY/runs/final-$arm-order0/evaluation/summary.json" ] || jobs+=("final $arm 0")
  done
  [ ${#jobs[@]} -eq 0 ] || lanes "${jobs[@]}"
  $M report --study "$STUDY"
fi
echo "PHASE_${PHASE}_DONE"
