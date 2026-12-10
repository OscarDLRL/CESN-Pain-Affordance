#!/usr/bin/env bash
# Continuous-action visuomotor CESN: full pipeline (dataset -> autoencoder -> CESN experiments).
# See CLEAVER_OPTIMIZED/continuous/README.md for the setup and what every stage does.
#
#   ./run_continuous.sh                 # every stage not finished yet (finished stages are skipped)
#   ./run_continuous.sh tune_rnn baseline crossmodal efficiency speed    # only these stages, in this order
#   FORCE=1 ./run_continuous.sh main    # rerun a stage even if it is finished
#
# Environment (override if your paths differ):
#   PY      python of the training env (torch + h5py + scipy + PIL)           default: python
#   PY_SIM  python of the ManiSkill env, only for the 'dataset' stage        default: $PY
#   DISPLAY X display for ManiSkill rendering (Vulkan)                        default: :0 if unset
set -euo pipefail
cd "$(dirname "$0")"

PY=${PY:-python}
PY_SIM=${PY_SIM:-$PY}
export CESN_DATASET=continuous CESN_AE_RUN=${CESN_AE_RUN:-cont_128_l100} CESN_LATENT=${CESN_LATENT:-100}
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
DATA=datasets/cleaver_continuous/cleaver_continuous.h5
AE=CLEAVER_OPTIMIZED/outputs/autoencoder/$CESN_AE_RUN
OUT=CLEAVER_OPTIMIZED/outputs/final/continuous_${CESN_AE_RUN}_s5
LOGS=$OUT/logs
mkdir -p "$LOGS"

ALL=(dataset ae_train ae_export select optimizers main crossmodal tune_rnn baseline speed efficiency)
STAGES=("$@")
[ ${#STAGES[@]} -eq 0 ] && STAGES=("${ALL[@]}")

# a stage is finished when its main output exists
done_marker() {
  case $1 in
    dataset)    echo "$DATA" ;;
    ae_train)   echo "$AE/training_summary.json" ;;
    ae_export)  echo "$AE/latents.h5" ;;
    select)     echo "$OUT/select/selected.json" ;;
    optimizers) echo "$OUT/optimizers/selected.json" ;;
    tune_rnn)   echo "$OUT/tune_rnn/selected.json" ;;
    *)          echo "$OUT/$1/summary.json" ;;
  esac
}

run() {
  local s=$1 m; m=$(done_marker "$s")
  if [ -z "${FORCE:-}" ] && [ -e "$m" ]; then echo "== $s: already done ($m), skipping"; return; fi
  echo "== $s  (log: $LOGS/$s.log)"
  case $s in
    dataset)
      DISPLAY=${DISPLAY:-:0} $PY_SIM -m Data_makers.cleaver_continuous --build ;;
    ae_train)
      if [ -e "$AE/latest.pt" ]; then RES=--resume; else RES=; fi
      $PY -m CLEAVER_OPTIMIZED.autoencoder.train --run "$CESN_AE_RUN" --image-size 128 --slim 32 \
          --detail-size 0 --stride 2 $RES ;;
    ae_export)
      $PY -m CLEAVER_OPTIMIZED.autoencoder.extract_latents --run "$CESN_AE_RUN" ;;
    *)
      $PY -m CLEAVER_OPTIMIZED.continuous.experiments "$s" ;;
  esac 2>&1 | tee "$LOGS/$s.log"
}

for s in "${STAGES[@]}"; do run "$s"; done
echo "== finished: ${STAGES[*]}"
