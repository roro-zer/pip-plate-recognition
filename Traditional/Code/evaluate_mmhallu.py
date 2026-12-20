#!/usr/bin/env python3
"""Traditional pipelines on MM-Hallu ColorBlindnessEval (638 plates, numbers 0-99), no tuning on this data.

    python ../../Advanced/Code/mmhallu_data.py download --out data_mmhallu/
    python evaluate_mmhallu.py data_mmhallu/ --method ours --ocr tesseract --out results/mmhallu/ours_tesseract
    python evaluate_mmhallu.py data_mmhallu/ --method ours --ocr easyocr   --out results/mmhallu/ours_easyocr
    python evaluate_mmhallu.py data_mmhallu/ --method simple               --out results/mmhallu/simple_easyocr

Plates are resized to 531 x 531 px (the Kaggle plate size) before processing.  Resumable.
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np

from benchmark_synthetic import raw_tesseract
from pip_traditional import PIPRecognizer

FIELDS = ["idx", "number", "font", "color_config", "pred", "ok", "base_pred", "base_ok", "runtime_s"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data")
    ap.add_argument("--method", choices=["ours", "simple"], default="ours")
    ap.add_argument("--ocr", choices=["tesseract", "easyocr"], default="tesseract")
    ap.add_argument("--baseline", action="store_true", help="also run raw Tesseract on the plate")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = list(csv.DictReader(open(data / "meta.csv")))
    rows_path = out / "rows.csv"
    done = {r["idx"] for r in csv.DictReader(open(rows_path))} if rows_path.exists() else set()
    fh = open(rows_path, "a", newline="")
    w = csv.DictWriter(fh, fieldnames=FIELDS)
    if not done:
        w.writeheader()
    if a.method == "ours":
        rec = PIPRecognizer(ocr=a.ocr, max_len=3)
        fn = lambda im: rec.recognize(im).text
    else:
        import easyocr
        from simple_pipeline import predict_simple
        reader = easyocr.Reader(["en"], gpu=False, verbose=False)
        fn = lambda im: predict_simple(im, reader, first_only=False)
    for k, r in enumerate(meta, 1):
        if r["idx"] in done:
            continue
        im = cv2.resize(cv2.imread(str(data / r["file"])), (531, 531), interpolation=cv2.INTER_AREA)
        t0 = time.perf_counter()
        try:
            pred = fn(im)
        except Exception:
            pred = "NONE"
        dt = time.perf_counter() - t0
        base = raw_tesseract(im) if a.baseline else ""
        w.writerow(dict(idx=r["idx"], number=r["number"], font=r["font"], color_config=r["color_config"], pred=pred,
                        ok=int(pred == r["number"]), base_pred=base, base_ok=int(base == r["number"]), runtime_s=round(dt, 2)))
        fh.flush()
        if k % 50 == 0:
            print(f"[{k}/{len(meta)}]", flush=True)
    fh.close()
    rows = list(csv.DictReader(open(rows_path)))
    acc = np.mean([int(x["ok"]) for x in rows])
    lines = [f"**Overall: {100 * acc:.1f}%** (n = {len(rows)})", "", "| colour config | n | accuracy |", "|---|---|---|"]
    for c in sorted({x["color_config"] for x in rows}):
        s = [int(x["ok"]) for x in rows if x["color_config"] == c]
        lines.append(f"| {c} | {len(s)} | {100 * np.mean(s):.1f}% |")
    for name, sel in (("single digit", lambda x: int(x["number"]) < 10), ("two digits", lambda x: int(x["number"]) >= 10)):
        s = [int(x["ok"]) for x in rows if sel(x)]
        lines.append(f"| {name} | {len(s)} | {100 * np.mean(s):.1f}% |")
    if a.baseline:
        lines.append(f"\nRaw Tesseract baseline: {100 * np.mean([int(x['base_ok']) for x in rows]):.1f}%")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
