# Robust Character Recognition on Pseudoisochromatic Test Plates
Group 17

This folder is the code for the advanced-method report (`../Report.pdf`): reading the hidden digit on
Ishihara-style plates, where figure and background are isoluminant, so ordinary OCR fails.

Two methods are implemented here (the traditional one also has its own folder, `../../Traditional/Code`):

| Method | Status |
|---|---|
| **Traditional pipeline**: chromatic clustering → Delaunay + morphology → skeleton → Tesseract | Implemented, run and measured |
| **CS-AttnNet** (dual-stream chromatic-spatial attention network) + ResNet-50 / ViT-B/16 baselines | Implemented, trained and evaluated (`runs/`, report Section 4) |

---

## Status

- CS-AttnNet, its two ablations (`_noA`, `_noB`) and the two baselines are trained with `run_all.sh` at 112×112 for 12 epochs
  under font-grouped 5-fold CV, leave-one-theme-out, a 10 % low-data setting, four perturbations, and on MM-Hallu
  ColorBlindnessEval (`train_mmhallu.py`). `aggregate_results.py` collects every `runs/*/summary.md` into the report tables
  and figures.
- `vit_b16` loads ImageNet weights from torchvision (downloaded on first use); every other model is trained from scratch.
- No trained weights are included (`*.pt` files are git-ignored).

---

## Setup

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# Tesseract 5 binary (needed by the traditional pipeline only):
#   Ubuntu/Debian: sudo apt install tesseract-ocr     macOS: brew install tesseract
```

The traditional pipeline and feature code need only the first block of `requirements.txt`. PyTorch/torchvision are needed
only for `cs_attnnet.py` / `train_cs_attnnet.py`.

---

## Quick start

```bash
# 1. Traditional pipeline on one plate (+ diagnostic figure)
python pip_traditional.py "data/0_Asap-MediumItalictheme_1 type_1.png" --debug debug.png -v

# 2. ... on the Kaggle data: a stratified subset (digit x theme/type x font), ~4 s per plate on one CPU core
python evaluate_kaggle.py data/ --per-cell 6 --seed 1 --out results/kaggle_rerun
python evaluate_kaggle.py data/ --all --out results/kaggle_full          # all 1,400 plates (~1.5 h), resumable

# 3. Synthetic isoluminant benchmark (does not need the dataset)
python benchmark_synthetic.py --quick --out results/synthetic_rerun

# 4. Advanced method: build the feature cache (~2 min), check the model, then run every experiment of the report
python cs_features.py build data/ --out cache/ --size 112 --nulls 150
python probe_features.py --cache cache/                                  # feature sanity check (no PyTorch)
python train_cs_attnnet.py --smoke                                       # quick check of all 5 models
python mmhallu_data.py download --out data_mmhallu/                      # MM-Hallu plates (Hugging Face)
python mmhallu_data.py build data_mmhallu/ --out cache_mmhallu/ --size 112
bash run_all.sh                                                          # resumable; SIZE=... EPOCHS=... to change
python aggregate_results.py --fig                                        # tables + figures for the report
```

---

## Files

| File | Purpose |
|---|---|
| `pip_traditional.py` | **Traditional pipeline** (proposal 2.1). CLI + `PIPRecognizer` class |
| `evaluate_kaggle.py` | Evaluates the traditional pipeline on the Kaggle plates (stratified subset, resumable) |
| `benchmark_synthetic.py` | Synthetic isoluminant plate generator + benchmark (clean, Null, perturbations, raw-Tesseract baseline) |
| `cs_features.py` | Stream A (Δa\*, Δb\*, ΔH) and Stream B (edge density + circular Hough) inputs; Null-plate synthesis; perturbations; cache builder |
| `cs_attnnet.py` | **CS-AttnNet** model, plus ResNet-50 / ViT-B/16 wrappers (PyTorch) |
| `train_cs_attnnet.py` | 5-fold training, ablations, robustness, latency, `--smoke` test |
| `cs_eval_utils.py` | Label space, font-grouped stratified folds, metrics, summary table (no PyTorch) |
| `probe_features.py` | Linear-probe check of the cached features (no PyTorch) |
| `train_mmhallu.py` | Training/evaluation on MM-Hallu ColorBlindnessEval (two-digit head: tens + units) |
| `mmhallu_data.py` | Downloads MM-Hallu and builds its feature cache |
| `run_all.sh` | Runs every advanced experiment of the report, one model at a time |
| `aggregate_results.py` | Collects `runs/` into `results/advanced/all_results.md`, LaTeX tables and report figures |
| `figures/make_architecture.py` | Draws the architecture figure of the report |
| `runs/` | Logs, per-fold metrics and predictions of every run (no weights) |
| `results/` | Outputs shipped with the project (see below) |

### How the traditional pipeline works
1. **Dots:** distance-transform detection of every coloured disc (centre, radius, median colour).
2. **Chromatic space:** CIELAB with L\* discarded; only (a\*, b\*) is used.
3. **Hypotheses:** k-means (k ∈ {2,3,4}) and unions of clusters, plus Otsu thresholds along 15 chromatic axes
   → candidate foreground sets. Ranked cheaply by chromatic separation × chance-corrected spatial coherence.
4. **Reconstruction:** isolated "distractor" dots removed; Delaunay triangles with short edges filled; adaptive elliptical
   closing + dilation; small components dropped.
5. **OCR:** skeletonise (spur-pruned, re-thickened), Tesseract 5 with a digit whitelist; look-alike letters
   (O→0, l→1 …) are mapped back to digits. A prediction is accepted only if the combined evidence score is high enough;
   otherwise the plate is `NULL`.

### How CS-AttnNet is built
Stream A (chromatic residuals) and Stream B (edge/Hough maps) each go through a small CNN (stride 16 → 14×14 tokens).
Two guided cross-attention blocks exchange information in both directions; the attention logits get a per-key
`log(confidence)` gate (chromatic confidence map for A→B, spatial-reliability map for B→A) and a learnable Gaussian
locality prior. A learnable-query attention pool feeds two heads: character (0–9, A–Z, NULL = 37 classes) and an auxiliary
plate-type head. 

---

## Results shipped in `results/`

All numbers are for the **traditional pipeline** on CPU (1 core), Tesseract 5.3.

**Kaggle plates** (`results/kaggle/`), 280 of 1,400 plates; no tuning was done on them:

| Subset | n | Traditional pipeline | Raw Tesseract |
|---|---|---|---|
| Dev run | 40 | 95.0% | 2.5% |
| Held-out run (different plates) | 240 | **88.8%** | 2.9% |
| Combined | 280 | 89.6% | – |

By digit (held-out run): 2, 3, 5 → 100%; 7 → 95.8%; 4, 6 → 91.7%; 1, 8 → 83.3%; 0 → 79.2%; **9 → 62.5%**. 9 of 240 plates were
answered `NULL`. Median latency 2.45 s per plate. In this dataset theme and type are confounded
(theme 1→type 1, 2→2, 3→3, 4→3), so they cannot be analysed separately.

**Synthetic benchmark** (`results/synthetic/`): all clean 77.1% (n=70; single digits 75%, two-digit 70%, Null plates
100%) vs 0% for raw Tesseract. Robustness on 10 digit plates: clean 70%, illuminant shift 80%, noise 70%, JPEG 80%,
2× downsample 90%. With 10 plates per condition, one plate is 10 points. Thresholds were tuned on this generator, so these
numbers are optimistic.

**Feature linear probe** (`results/advanced/linear_probe.txt`; 16×16 inputs, font-grouped 5-fold CV, chance 9%):

| Input | Accuracy |
|---|---|
| Raw RGB | 39.0% |
| **Stream A (chromatic)** | **67.4%** |
| Stream B (spatial) | 20.7% |
| A + B | 45.4% |

Stream A carries the glyph; Stream B adds almost nothing on these synthetic plates. Also: re-rendered Null plates allow a
shortcut (Stream B flags *any* redrawn plate as Null), so the cache includes "redrawn-real" control plates with true digit
labels. Keep them in training.

`results/traditional_pipeline_figure1_debug.png` shows every stage of the traditional pipeline on the proposal's Figure 1
plate (reads "0"). `results/advanced/features_*.png` show the Stream A/B channels.

---

## Known limitations
- Traditional pipeline is weakest on "9" and "8" (loops merged by the morphological closing, ragged skeletons) and
  sometimes reads a wide "0" as "00". Fixing these would be tuning on the test set, so it was left alone; use a fresh sample
  (`--seed 2 --exclude results/kaggle/test_rows.csv`) if you change the code.
- Everything is single-digit except the synthetic two-digit plates; Kaggle plates are synthetic, so none of this says how well
  the methods do on real clinical plates.
- Kaggle has 3 plate types (not the proposal's 4 categories), so the auxiliary head has 3 outputs. The 26 letter outputs are
  never trained on this dataset. Null plates are synthetic.
- CS-AttnNet settings (learning rates, 12 epochs, 2× Null-class weight, augmentations) are untuned defaults.
- `vit_b16` downloads ImageNet weights on first use; offline it falls back to random initialisation with a printed warning.
- At 112×112 everything runs on CPU (about 10 h for `run_all.sh` on 4 cores); 224×224 needs a GPU.

## Troubleshooting
- `TesseractNotFoundError`: install the Tesseract binary (see Setup) or set `pytesseract.pytesseract.tesseract_cmd`.
- `No discs found`: the image is not a dot-pattern plate on a plain background.
- Empty `data/`: download the Kaggle "Ishihara blind-test cards" dataset
  (https://www.kaggle.com/datasets/dupeljan/ishihara-blind-test-cards) and put the 1,400 PNGs directly in `data/`.
