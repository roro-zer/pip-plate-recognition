#!/usr/bin/env python3
"""MM-Hallu ColorBlindnessEval (Hugging Face, originally Apply-U/ColorBlindnessEval): download, unpack, feature cache.

638 Ishihara-like plates, numbers 0-99 (mostly two digits), fonts Arial / DejaVuSans, 5 colour configurations.

    python mmhallu_data.py download --out data_mmhallu/          # images img/NNN.png + meta.csv
    python mmhallu_data.py build data_mmhallu/ --out cache_mmhallu/ --size 112
"""
from __future__ import annotations

import argparse
import csv
import io
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

URL = "https://huggingface.co/datasets/MM-Hallu/ColorBlindnessEval/resolve/main/data-00000-of-00001.parquet"


def download(out: Path):
    import pyarrow.parquet as pq
    from PIL import Image
    out.mkdir(parents=True, exist_ok=True)
    pq_path = out / "data.parquet"
    if not pq_path.exists():
        urllib.request.urlretrieve(URL, pq_path)
    t = pq.read_table(pq_path).to_pandas()
    (out / "img").mkdir(exist_ok=True)
    rows = []
    for i, r in t.iterrows():
        Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB").save(out / "img" / f"{i:03d}.png")
        rows.append(dict(idx=i, file=f"img/{i:03d}.png", filename=r["filename"], number=r["number"],
                         font=r["font"], color_config=r["color_config"]))
    with open(out / "meta.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"{len(rows)} plates -> {out}")


def build(data: Path, out: Path, S: int):
    from cs_features import extract_features
    rows = list(csv.DictReader(open(data / "meta.csv")))
    out.mkdir(parents=True, exist_ok=True)
    N = len(rows)
    rgb = np.lib.format.open_memmap(out / f"rgb_{S}.npy", "w+", np.uint8, (N, 3, S, S))
    A = np.lib.format.open_memmap(out / f"A_{S}.npy", "w+", np.float16, (N, 3, S, S))
    B = np.lib.format.open_memmap(out / f"B_{S}.npy", "w+", np.float16, (N, 6, S, S))
    t0 = time.time()
    for i, r in enumerate(rows):
        img = cv2.imread(str(data / r["file"]))
        img = cv2.resize(img, (531, 531), interpolation=cv2.INTER_AREA)     # same scale as the Kaggle plates
        ft = extract_features(img, S)
        rgb[i], A[i], B[i] = ft["rgb"], ft["A"].astype(np.float16), ft["B"].astype(np.float16)
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{N}  {time.time() - t0:.0f}s", flush=True)
    for m in (rgb, A, B):
        m.flush()
    with open(out / f"meta_{S}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"cache: {N} plates -> {out}  [{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download"); d.add_argument("--out", default="data_mmhallu")
    b = sub.add_parser("build"); b.add_argument("data"); b.add_argument("--out", default="cache_mmhallu")
    b.add_argument("--size", type=int, default=112)
    a = ap.parse_args()
    download(Path(a.out)) if a.cmd == "download" else build(Path(a.data), Path(a.out), a.size)
