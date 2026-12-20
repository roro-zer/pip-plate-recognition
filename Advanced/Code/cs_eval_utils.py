"""
Framework-free utilities for the CS-AttnNet experiments (no PyTorch): label space, cross-validation folds,
metrics and result summaries.  Kept separate so they can be unit-tested anywhere.
"""
from __future__ import annotations

import csv
import string
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

CLASSES = list("0123456789") + list(string.ascii_uppercase) + ["NULL"]      # 37-way label space
NULL_INDEX = len(CLASSES) - 1
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}


def load_meta(cache: Path, size: int = 224):
    """Rows of meta_<S>.csv plus integer arrays: y (class index), t (plate type 0..), group (index into the sorted
    font names, which make_folds takes as `fonts`)."""
    rows = list(csv.DictReader(open(Path(cache) / f"meta_{size}.csv")))
    y = np.array([CLASS_TO_IDX[r["label"]] for r in rows])
    t = np.array([int(r["type"]) - 1 for r in rows])
    fonts = sorted({r["font"] for r in rows})
    group = np.array([fonts.index(r["font"]) for r in rows])
    return rows, y, t, group


# Test fold of every font for the report's default split (k = 5, seed = 0), as produced by scikit-learn 1.10.
# StratifiedGroupKFold assigns groups differently in other versions (e.g. 1.7), so the split is pinned here to keep
# every run of the report on the same folds whatever scikit-learn is installed.
FONT_FOLD = {
    'Tillana-Bold': 0, 'TitilliumWeb-SemiBoldItalic': 0, 'Umpush-LightOblique': 0, 'VeraMoBI': 0, 'DejaVuSans': 0,
    'K2D-Light': 0, 'LikhanNormal': 0, 'Spectral-Medium': 0,
    'ChangaOne-Regular': 1, 'DejaVuSansCondensed-Oblique': 1, 'EncodeSans-Light': 1, 'FreeSerifBoldItalic': 1,
    'Imprima-Regular': 1, 'Mate-Regular': 1, 'Ramaraja-Regular': 1, 'SpectralSC-ExtraBoldItalic': 1,
    'AveriaLibre-LightItalic': 2, 'TlwgTypewriter-Oblique': 2, 'CormorantGaramond-Light': 2, 'Waree-Oblique': 2,
    'Domine-Bold': 2, 'Exo-BlackItalic': 2, 'LiberationMono-Bold': 2,
    'AveriaSerifLibre-Regular': 3, 'TlwgTypist': 3, 'Changa-Bold': 3, 'EagleLake-Regular': 3, 'ExpletusSans-Italic': 3,
    'Fahkwang-Regular': 3, 'Oldenburg-Regular': 3, 'PlayfairDisplaySC-Italic': 3, 'PortLligatSlab-Regular': 3,
    'Asap-MediumItalic': 4, 'BalooThambi-Regular': 4, 'Varela-Regular': 4, 'Chilanka-Regular': 4,
    'DejaVuSerifCondensed-Italic': 4, 'Fahkwang-SemiBoldItalic': 4, 'HindGuntur-Bold': 4, 'Phetsarath_OT': 4,
}


def make_folds(y, t, group, k: int = 5, seed: int = 0, fonts=None):
    """Stratified (class x plate type), GROUPED (font) k-fold.  Plates of the same font - hence of the same
    glyph shapes, in every colour theme, plus their Null / redrawn variants - never straddle train and test,
    which is the proposal's 'split by plate category to avoid leakage between visually similar plates'."""
    if fonts is not None and k == 5 and seed == 0 and set(fonts) == set(FONT_FOLD):   # pinned default split
        fold_of = np.array([FONT_FOLD[fonts[g]] for g in group])
        idx = np.arange(len(y))
        folds = [(idx[fold_of != f], idx[fold_of == f]) for f in range(k)]
    else:
        strat = y * 10 + t
        cv = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
        folds = list(cv.split(np.zeros(len(y)), strat, group))
    for tr, te in folds:                                   # leakage guard
        assert not (set(group[tr]) & set(group[te])), "font leaked across train/test"
    return folds


def compute_metrics(y_true, y_pred) -> dict:
    """Top-1 accuracy, macro-F1, and the Null-class error rates.

    null_fa   : fraction of true-Null plates for which a character was predicted ('false alarm');
    null_miss : fraction of real plates predicted Null ('false Null')."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    is_null = y_true == NULL_INDEX
    out = dict(acc=float((y_true == y_pred).mean()),
               macro_f1=float(f1_score(y_true, y_pred, labels=sorted(set(y_true.tolist())), average="macro",
                                       zero_division=0)))
    out["null_fa"] = float((y_pred[is_null] != NULL_INDEX).mean()) if is_null.any() else float("nan")
    out["null_miss"] = float((y_pred[~is_null] == NULL_INDEX).mean()) if (~is_null).any() else float("nan")
    return out


def summarise(rows: list[dict], path: Path | None = None) -> str:
    """Markdown table: per model, mean +- std over folds of every numeric column."""
    models = list(dict.fromkeys(r["model"] for r in rows))
    skip = {"model", "fold"}
    cols = [c for c in rows[0] if c not in skip]
    hdr = "| model | folds | " + " | ".join(cols) + " |\n|---|---|" + "---|" * len(cols)
    lines = [hdr]
    for m in models:
        rs = [r for r in rows if r["model"] == m]
        cells = []
        for c in cols:
            v = np.array([float(r[c]) for r in rs if r[c] not in ("", None)], dtype=float)
            v = v[~np.isnan(v)]
            if len(v) == 0:
                cells.append("-")
            elif c in ("params", "n_train"):
                cells.append(f"{int(v[0]):,}")
            elif c.startswith(("acc", "dacc", "macro", "null")):
                cells.append(f"{100 * v.mean():.1f} ± {100 * v.std():.1f}")
            else:
                cells.append(f"{v.mean():.1f} ± {v.std():.1f}")
        lines.append(f"| {m} | {len(rs)} | " + " | ".join(cells) + " |")
    txt = "\n".join(lines)
    if path:
        Path(path).write_text(txt)
    return txt
