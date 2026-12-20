# Traditional method: reading pseudoisochromatic plates without learning

This folder contains the code for the traditional-method report (`../Report.pdf`). The pipeline reads the hidden digit on
Ishihara-style plates with classical image processing followed by an off-the-shelf OCR engine. It involves **no
training and no pre-trained vision model.** The only learned component is the OCR engine itself (Tesseract or EasyOCR).

Pipeline (`pip_traditional.py`, Section 3 of the report):

1. **Dot detection**: background estimate and distance transform give one entry per dot (centre, radius, mean colour).
2. **Chromatic hypotheses**: each dot is described in CIELAB with L\* dropped (a\*, b\*, hue). Candidate figure/background
   splits come from k-means (k = 2, 3, 4, plus unions of clusters) and from Otsu thresholds along PC1 and 12 hue
   axes at 15° steps.
3. **Prefilter**: candidates are ranked by Fisher separation × chance-corrected spatial coherence.
4. **Reconstruction**: despeckle, then an alpha-shape Delaunay fill (edges ≤ 2.2 × dot spacing), a closing at
   1.3 × spacing and a dilation at 0.35 × spacing.
5. **Skeleton**: skeletonise, prune spurs, re-thicken. This gives a clean stroke image for OCR.
6. **OCR and scoring**: each candidate is read by Tesseract (`--psm 7/8/10`) or EasyOCR, then scored as
   OCR confidence × separation × coherence × glyph prior. The plate is answered `NULL` if the best score is below 0.10.

## Files

| File | What it does |
|---|---|
| `pip_traditional.py` | The full pipeline (`PIPRecognizer`) and a CLI for one image or a folder, with an optional diagnostic figure |
| `evaluate_kaggle.py` | Evaluates on the Kaggle plates: stratified dev/test subsets or all 1,400 plates; adds a raw-Tesseract baseline |
| `simple_pipeline.py` | Our first, simpler pipeline (single k-means hypothesis + EasyOCR), and the *raw-hue* ablation (`--mode raw_hue`) |
| `traditional_pipeline.ipynb` | Notebook version of the simple pipeline, with step-by-step figures |
| `traditional_hybrid.ipynb` | *Hybrid* variant of the full pipeline (watershed dot separation, ±12° deskew sweep, Tesseract + EasyOCR together), with a figure for every stage and the evaluation on all 1,400 plates (92.9 %, 6.2 s per plate). Run it from this folder, with the plates in `data/` |
| `evaluate_mmhallu.py` | Evaluates on MM-Hallu ColorBlindnessEval (638 plates, numbers 0–99), with no tuning on this data |
| `mmhallu_data.py` | Downloads MM-Hallu from Hugging Face and unpacks it to `img/NNN.png` + `meta.csv` |
| `benchmark_synthetic.py` | Generates synthetic isoluminant plates (digits, two-digit numbers, null plates, perturbations) and benchmarks on them |
| `run_all.sh` | Runs every evaluation in the report, in order |
| `results/` | Outputs: `kaggle/` (dev and held-out test), `synthetic/`, `full/` (all 1,400 plates), `mmhallu/`, plus the debug figure |

Every evaluation script writes `rows.csv` (one line per plate, appended as it goes, so an interrupted run **resumes** where it
stopped) and a `summary.md` with overall, per-digit and per-theme accuracy.

## Environment

- Python ≥ 3.10, CPU only (no GPU needed). Tested on Linux; the same commands work on macOS and on Windows (Git Bash).
- Python packages:
  ```bash
  python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
  pip install -r requirements.txt
  ```
  `torch`/`torchvision` in `requirements.txt` are needed only by EasyOCR here, and the CPU build is enough.
  EasyOCR downloads its own recogniser weights (~100 MB) on first use.
- **Tesseract 5** binary (for the default OCR):
  - Ubuntu/Debian: `sudo apt install tesseract-ocr`
  - macOS: `brew install tesseract`
  - Windows: the UB Mannheim installer. Then add `C:\Program Files\Tesseract-OCR` to `PATH`.

## Data (not included)

- **Kaggle "Ishihara blind-test cards"**: https://www.kaggle.com/datasets/dupeljan/ishihara-blind-test-cards
  Put the 1,400 PNGs directly in `data/`. File names look like `<digit>_<Font>theme_<1-4> type_<1-3>.png`, and the label is
  the first character.
- **MM-Hallu ColorBlindnessEval**: downloaded by the script:
  ```bash
  python mmhallu_data.py download --out data_mmhallu/
  ```

## How to run

One plate, with the diagnostic figure (detected dots, chosen hypothesis, reconstructed mask, skeleton, OCR reading):
```bash
python pip_traditional.py "data/0_Asap-MediumItalictheme_1 type_1.png" --debug debug.png -v
```

Experiments of the report:
```bash
# development subset (n = 40, one plate per digit x theme/type cell), used to set the parameters
python evaluate_kaggle.py data/ --per-cell 1 --seed 0 --out results/kaggle/dev
# held-out test subset (n = 240), disjoint from the dev plates
python evaluate_kaggle.py data/ --per-cell 6 --seed 1 --exclude results/kaggle/dev/rows.csv --out results/kaggle/test

# all 1,400 plates: simple pipeline, raw-hue ablation, our pipeline with EasyOCR and with Tesseract
python simple_pipeline.py data/ --out results/full/simple_easyocr
python simple_pipeline.py data/ --out results/full/raw_hue_easyocr --mode raw_hue
python evaluate_kaggle.py data/ --all --ocr easyocr --no-baseline --out results/full/ours_easyocr
python evaluate_kaggle.py data/ --all --ocr tesseract --out results/full/ours_tesseract

# MM-Hallu (cross-dataset, two-digit numbers)
python evaluate_mmhallu.py data_mmhallu/ --method ours --ocr tesseract --baseline --out results/mmhallu/ours_tesseract

# synthetic stress tests (needs no dataset; --quick for a smaller run)
python benchmark_synthetic.py --out results/synthetic_rerun
```
Or run everything in one go: `bash run_all.sh`.

Run time on one CPU core: about 2.5 s per plate with Tesseract, and 0.5–2 s with EasyOCR. All 1,400 plates take one to
two hours per configuration.

## Main results (from `results/`)

| Setting | n | Accuracy |
|---|---|---|
| Raw Tesseract on the plate (baseline) | 240 | 2.9 % |
| Our pipeline + Tesseract, dev subset | 40 | 95.0 % |
| Our pipeline + Tesseract, held-out test subset | 240 | **88.8 %** |
| Our pipeline + EasyOCR, all plates | 1,400 | **96.3 %** |
| Hybrid variant (notebook), all plates | 1,400 | 92.9 % |
| Synthetic clean plates (digits, numbers, null) | 70 | 77.1 % |

The full-dataset and MM-Hallu numbers are in `results/full/*/summary.md` and `results/mmhallu/*/summary.md`, and in the report.
