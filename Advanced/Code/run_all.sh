#!/usr/bin/env bash
# Runs every advanced experiment of the report, one model at a time (resumable: a finished model is skipped).
# Usage:  bash run_all.sh            (CPU works at 112 x 112; ~10 h on 4 cores, far less on a GPU)
set -u
S=${SIZE:-112}; EP=${EPOCHS:-12}
COMMON="--cache cache/ --data data/ --size $S --epochs $EP --bs 32 --workers 0"
run () {   # $1 = out dir, $2 = model, rest = extra args
  local out=$1 m=$2; shift 2
  [ -f "$out/$m/summary.md" ] && { echo "skip $out/$m"; return; }
  echo "=== $(date +%T) $out/$m $*"
  python train_cs_attnnet.py $COMMON --out "$out/$m" --models "$m" "$@" > "$out/$m.log" 2>&1 || echo "FAILED $out/$m"
}
mkdir -p runs/cv runs/theme runs/lowdata10
for m in cs_attnnet cs_attnnet_noA cs_attnnet_noB resnet50 vit_b16; do run runs/cv $m --robust-n 100; done
for m in cs_attnnet resnet50 vit_b16 cs_attnnet_noB cs_attnnet_noA; do run runs/theme $m --protocol theme --folds 0 1 2 3 --skip-robustness; done
for m in cs_attnnet resnet50 vit_b16; do run runs/lowdata10 $m --train-frac 0.1 --folds 0 1 2 --skip-robustness; done
# MM-Hallu ColorBlindnessEval (two-digit numbers); needs: python mmhallu_data.py download/build (see README)
mmrun () {   # $1 = protocol, $2 = model
  local out=runs/mm_$1/$2
  [ -f "$out/results.csv" ] && [ "$(wc -l < "$out/results.csv")" -ge 6 ] && { echo "skip $out"; return; }
  echo "=== $(date +%T) $out"
  mkdir -p runs/mm_$1
  python train_mmhallu.py --protocol "$1" --models "$2" --size $S --epochs $EP --out "$out" > "$out.log" 2>&1 || echo "FAILED $out"
}
for m in cs_attnnet resnet50 vit_b16; do mmrun color $m; done
for m in cs_attnnet resnet50 vit_b16; do mmrun number $m; done
echo "ALL DONE $(date +%T)"
