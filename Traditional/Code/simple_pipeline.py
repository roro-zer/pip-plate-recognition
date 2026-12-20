#!/usr/bin/env python3
"""Simple traditional pipeline (the notebook `traditional_pipeline.ipynb`, as a script) and its raw-hue ablation.

    single hypothesis:  watershed disc separation -> k-means (k=3) in (a*, b*) -> spatially most compact
                        cluster -> 1-D Otsu refinement on the dominant opponent axis -> solid pruned Delaunay
                        + elliptical closing -> skeleton -> EasyOCR (digits 0-9)
    --mode raw_hue   :  EasyOCR directly on the contrast-stretched HSV hue channel (no stages b/c)

Compared with the notebook, the OCR allow-list now contains "0": the notebook excluded it, which made every
"0" plate (10% of the dataset) wrong by construction.

    python simple_pipeline.py data/ --out results/simple            # all 1,400 plates, resumable
    python simple_pipeline.py data/ --out results/raw_hue --mode raw_hue
"""
from __future__ import annotations

import argparse
import csv
import re
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import Delaunay
from skimage.feature import peak_local_max
from skimage.morphology import skeletonize
from skimage.segmentation import watershed
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

DIGITS = "0123456789"
FILENAME_RE = re.compile(r"^(\d)_(.+)theme_(\d) type_(\d)\.png$")


def _ocr(reader, img, first_only: bool = True) -> str:
    res = reader.recognize(img, allowlist=DIGITS, detail=1)
    pred = "".join(r[1] for r in res).replace(" ", "").strip()
    if not pred:
        return "NONE"
    return pred[0] if first_only else pred


def predict_simple(img_bgr: np.ndarray, reader, k: int = 3, first_only: bool = True) -> str:
    # --- Stage a: colour spaces and disc mask (L* and V discarded)
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    ab = np.stack([lab[:, :, 1], lab[:, :, 2]], -1).astype(np.float32)
    _, disc_mask = cv2.threshold(hsv[:, :, 1], 25, 255, cv2.THRESH_BINARY)
    disc_mask = cv2.morphologyEx(disc_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

    # --- Stage b: watershed disc separation, per-disc chroma, k-means, compact cluster, Otsu refinement
    dist = cv2.distanceTransform(disc_mask, cv2.DIST_L2, 5)
    nz = dist[dist > 0]
    if len(nz) == 0:
        return "NONE"
    peaks = peak_local_max(dist, min_distance=max(4, int(round(np.percentile(nz, 75)))), labels=disc_mask)
    markers = np.zeros(dist.shape, np.int32)
    for i, (r, c) in enumerate(peaks, 1):
        markers[r, c] = i
    labels = watershed(-dist, markers, mask=disc_mask > 0)
    cents, radii, chroma = [], [], []
    for lid in range(1, labels.max() + 1):
        m = labels == lid
        area = m.sum()
        if area < 15:
            continue
        ys, xs = np.nonzero(m)
        cents.append([xs.mean(), ys.mean()]); radii.append(np.sqrt(area / np.pi)); chroma.append(ab[m].mean(0))
    if len(cents) < 10:
        return "NONE"
    cents, radii, chroma = np.array(cents), np.array(radii), np.array(chroma)
    cid = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(StandardScaler().fit_transform(chroma))

    def spread(c):
        p = cents[cid == c]
        return np.mean(np.linalg.norm(p - p.mean(0), axis=1)) if len(p) >= 3 else np.inf
    fg = cid == min(range(k), key=spread)
    if fg.sum() < 4 or (~fg).sum() < 4:
        return "NONE"
    a, b = chroma[:, 0].astype(np.uint8), chroma[:, 1].astype(np.uint8)
    v = a if abs(a[fg].mean() - a[~fg].mean()) >= abs(b[fg].mean() - b[~fg].mean()) else b
    t, _ = cv2.threshold(v, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    sel = (v > t) if v[fg].mean() > t else (v < t)
    pts, rs = cents[sel], radii[sel]
    if len(pts) < 4:
        return "NONE"

    # --- Stage c: solid pruned Delaunay reconstruction + elliptical closing / dilation
    canvas = np.zeros(img_bgr.shape[:2], np.uint8)
    for (cx, cy), r in zip(pts, rs):
        cv2.circle(canvas, (int(round(cx)), int(round(cy))), int(round(r)), 255, -1)
    tri = Delaunay(pts)
    edges = {tuple(sorted((s[i], s[(i + 1) % 3]))) for s in tri.simplices for i in range(3)}
    lens = {e: np.linalg.norm(pts[e[0]] - pts[e[1]]) for e in edges}
    max_d = np.median(list(lens.values())) * 1.75
    thick = max(3, int(round(np.median(rs) * 1.2)))
    for s in tri.simplices:
        q = pts[s]
        if max(np.linalg.norm(q[0] - q[1]), np.linalg.norm(q[1] - q[2]), np.linalg.norm(q[2] - q[0])) <= max_d:
            cv2.fillConvexPoly(canvas, np.round(q).astype(np.int32), 255)
    for (u, w_), d in lens.items():
        if d <= max_d:
            cv2.line(canvas, tuple(np.round(pts[u]).astype(int)), tuple(np.round(pts[w_]).astype(int)), 255, thick)
    ks = max(11, int(round(np.median(rs) * 2.5)) | 1)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ks, ks))
    glyph = cv2.dilate(cv2.morphologyEx(canvas, cv2.MORPH_CLOSE, ker), ker)

    # --- Stage d: skeleton, re-thicken, crop, EasyOCR
    sk = skeletonize(glyph > 0).astype(np.uint8) * 255
    thick_img = cv2.dilate(sk, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    ys, xs = np.nonzero(thick_img)
    if len(ys) == 0:
        return "NONE"
    crop = cv2.bitwise_not(thick_img[ys.min():ys.max() + 1, xs.min():xs.max() + 1])
    return _ocr(reader, cv2.copyMakeBorder(crop, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=255), first_only)


def predict_raw_hue(img_bgr: np.ndarray, reader) -> str:
    """Ablation: EasyOCR on the contrast-stretched hue channel, background set to white."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    valid = hsv[:, :, 1] > 12
    if not valid.any():
        return "NONE"
    h = hsv[:, :, 0][valid].astype(np.float32)
    g = np.full(hsv.shape[:2], 255, np.uint8)
    g[valid] = np.round((h - h.min()) / max(h.max() - h.min(), 1e-6) * 255).astype(np.uint8)
    ys, xs = np.nonzero(valid)
    crop = g[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    return _ocr(reader, cv2.copyMakeBorder(crop, 30, 30, 30, 30, cv2.BORDER_CONSTANT, value=255))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--out", default="results/simple")
    ap.add_argument("--mode", default="pipeline", choices=["pipeline", "raw_hue"])
    a = ap.parse_args()
    import easyocr
    reader = easyocr.Reader(["en"], gpu=False, verbose=False)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    files = sorted(f for f in Path(a.folder).iterdir() if FILENAME_RE.match(f.name))
    rows_path = out / "rows.csv"
    done = {r["file"] for r in csv.DictReader(open(rows_path))} if rows_path.exists() else set()
    fh = open(rows_path, "a", newline="")
    w = csv.DictWriter(fh, fieldnames=["file", "digit", "theme", "type", "pred", "ok", "runtime_s"])
    if not done:
        w.writeheader()
    fn = predict_simple if a.mode == "pipeline" else predict_raw_hue
    for i, f in enumerate(files, 1):
        if f.name in done:
            continue
        m = FILENAME_RE.match(f.name)
        t0 = time.perf_counter()
        try:
            pred = fn(cv2.imread(str(f)), reader)
        except Exception:                      # degenerate geometry (e.g. Delaunay on collinear points)
            pred = "NONE"
        w.writerow(dict(file=f.name, digit=m[1], theme=m[3], type=m[4], pred=pred, ok=int(pred == m[1]),
                        runtime_s=round(time.perf_counter() - t0, 2)))
        fh.flush()
        if i % 100 == 0:
            print(f"[{i}/{len(files)}]", flush=True)
    fh.close()
    rows = list(csv.DictReader(open(rows_path)))
    print(f"accuracy {np.mean([int(r['ok']) for r in rows]):.4f} on {len(rows)} plates")


if __name__ == "__main__":
    main()
