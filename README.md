# pip-plate-recognition

Reading the hidden character on pseudoisochromatic (Ishihara-style) plates, where figure and background are
isoluminant so ordinary OCR fails.

| Folder | Content |
|---|---|
| `Advanced/Code` | **CS-AttnNet** (dual-stream chromatic-spatial network with guided cross-attention), ResNet-50 / ViT-B/16 baselines, ablations, experiment runner (`run_all.sh`), result aggregation |
| `Advanced/Report` | CVPR-template LaTeX report (draft) |
| `Traditional/Code` | Classical pipeline (to be filled; currently `Advanced/Code/pip_traditional.py`) |

Data: the Kaggle *Ishihara Blind Test Cards* dataset (1,400 PNGs), linked as `Advanced/Code/data/`.
The feature cache (`cache/`), the images and trained weights (`*.pt`) are not versioned.
See `Advanced/Code/README.md` for setup and commands.
