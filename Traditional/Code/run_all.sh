#!/usr/bin/env bash
# Every traditional-method evaluation of the report, on all 1,400 Kaggle plates (each step is resumable).
#   ADV_WAIT=1 bash run_all.sh   waits for the advanced experiments to finish before the slow Tesseract run
set -u
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python simple_pipeline.py data/ --out results/full/simple_easyocr --mode pipeline > results/full/simple_easyocr.log 2>&1
python simple_pipeline.py data/ --out results/full/raw_hue_easyocr --mode raw_hue > results/full/raw_hue_easyocr.log 2>&1
python evaluate_kaggle.py data/ --all --ocr easyocr --no-baseline --out results/full/ours_easyocr > results/full/ours_easyocr.log 2>&1
# MM-Hallu ColorBlindnessEval (numbers 0-99), never used for tuning
mkdir -p results/mmhallu
python evaluate_mmhallu.py data_mmhallu/ --method simple --out results/mmhallu/simple_easyocr > results/mmhallu/simple_easyocr.log 2>&1
python evaluate_mmhallu.py data_mmhallu/ --method ours --ocr easyocr --out results/mmhallu/ours_easyocr > results/mmhallu/ours_easyocr.log 2>&1
if [ "${ADV_WAIT:-0}" = 1 ]; then
  until grep -q "ALL DONE" ../../Advanced/Code/runs/run_all.log 2>/dev/null; do sleep 60; done
fi
python evaluate_kaggle.py data/ --all --ocr tesseract --out results/full/ours_tesseract > results/full/ours_tesseract.log 2>&1
python evaluate_mmhallu.py data_mmhallu/ --method ours --ocr tesseract --baseline --out results/mmhallu/ours_tesseract > results/mmhallu/ours_tesseract.log 2>&1
echo "TRAD ALL DONE $(date +%T)"
