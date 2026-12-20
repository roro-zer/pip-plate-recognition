#!/usr/bin/env python3
"""Multi-digit experiments on MM-Hallu ColorBlindnessEval (numbers 0-99).

The character head is replaced by a two-slot number head: tens in {blank, 0..9} (11 logits) and units in {0..9}
(10 logits); a plate is correct only if both slots are.  Training set = every non-Null Kaggle plate (tens = blank)
+ the MM-Hallu training split; the test split is MM-Hallu only.

Protocols
  color  : leave-one-colour-configuration-out (5 runs): the test palette is never seen in training
  number : 5-fold grouped by number: the test NUMBERS are never seen in training (only their digits, in other
           combinations or positions) -> compositional generalisation

    python mmhallu_data.py download --out data_mmhallu/ && python mmhallu_data.py build data_mmhallu/ --out cache_mmhallu/
    python train_mmhallu.py --protocol color --models cs_attnnet resnet50 vit_b16 --out runs/mm_color
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import GroupKFold
from torch.utils.data import DataLoader, Dataset

from cs_attnnet import CSAttnNet, RGBBaseline, count_params
from cs_eval_utils import CLASSES
from train_cs_attnnet import DEFAULT_LR, make_amp, random_affine, seed_everything

BLANK = 10
N_OUT = 11 + 10


class Joint(Dataset):
    """Samples from several caches: items = (cache_id, row, tens, units)."""

    def __init__(self, caches, size, items):
        self.caches, self.size, self.items, self._arr = caches, size, items, None

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        if self._arr is None:
            self._arr = [[np.load(Path(c) / f"{n}_{self.size}.npy", mmap_mode="r") for n in ("rgb", "A", "B")]
                         for c in self.caches]
        c, j, t, u = self.items[i]
        r, a, b = self._arr[c]
        return (torch.from_numpy(np.array(r[j])).float() / 255.0, torch.from_numpy(np.array(a[j], dtype=np.float32)),
                torch.from_numpy(np.array(b[j], dtype=np.float32)), t, u)


def build(name, size):
    if name == "cs_attnnet":
        return CSAttnNet(num_classes=N_OUT, num_types=3, grid=size // 16)
    return RGBBaseline(name, num_classes=N_OUT, image_size=size)


def logits(model, rgb, A, B):
    return model(A, B)[0] if isinstance(model, CSAttnNet) else model(rgb)


def loss_fn(z, t, u):
    return F.cross_entropy(z[:, :11], t, label_smoothing=0.05) + F.cross_entropy(z[:, 11:], u, label_smoothing=0.05)


def train(model, ds, epochs, bs, lr, device):
    dl = DataLoader(ds, batch_size=bs, shuffle=True, drop_last=True, num_workers=0)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    steps, warm = epochs * len(dl), len(dl)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + np.cos(np.pi * min(1.0, s / steps))))
    amp, scaler = make_amp(device, True)
    model.train()
    for ep in range(epochs):
        tot = n = 0
        for rgb, A, B, t, u in dl:
            rgb, A, B, t, u = (x.to(device) for x in (rgb, A, B, t, u))
            rgb, A, B = random_affine(rgb, A, B)
            with amp():
                loss = loss_fn(logits(model, rgb, A, B), t, u)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item() * len(t); n += len(t)
        if ep == 0 or (ep + 1) % 3 == 0:
            print(f"    epoch {ep + 1}/{epochs} loss {tot / n:.4f}", flush=True)


@torch.no_grad()
def predict(model, ds, device):
    model.eval()
    T, U = [], []
    for rgb, A, B, _, _ in DataLoader(ds, batch_size=64):
        z = logits(model, rgb.to(device), A.to(device), B.to(device))
        T.append(z[:, :11].argmax(1).cpu().numpy()); U.append(z[:, 11:].argmax(1).cpu().numpy())
    return np.concatenate(T), np.concatenate(U)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--mm-cache", default="cache_mmhallu")
    ap.add_argument("--size", type=int, default=112)
    ap.add_argument("--protocol", choices=["color", "number"], default="color")
    ap.add_argument("--models", nargs="+", default=["cs_attnnet"], choices=["cs_attnnet", "resnet50", "vit_b16"])
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/mm")
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    kag = list(csv.DictReader(open(Path(a.cache) / f"meta_{a.size}.csv")))
    kag_items = [(0, i, BLANK, int(CLASSES.index(r["label"]))) for i, r in enumerate(kag) if r["is_null"] == "0"]
    mm = list(csv.DictReader(open(Path(a.mm_cache) / f"meta_{a.size}.csv")))
    num = np.array([int(r["number"]) for r in mm])
    tens = np.where(num < 10, BLANK, num // 10); units = num % 10
    cfg = np.array([int(r["color_config"].rsplit("_", 1)[1]) for r in mm])
    if a.protocol == "color":
        splits = [(np.flatnonzero(cfg != c), np.flatnonzero(cfg == c)) for c in sorted(set(cfg))]
    else:
        splits = list(GroupKFold(n_splits=5).split(num, groups=num))
    caches = [a.cache, a.mm_cache]

    rows = []
    for name in a.models:
        for f in a.folds:
            tr, te = splits[f]
            print(f"\n=== {name} | {a.protocol} split {f} | train {len(kag_items)} Kaggle + {len(tr)} MM / test {len(te)} MM ===",
                  flush=True)
            seed_everything(a.seed + f)
            model = build(name, a.size).to(device)
            ds_tr = Joint(caches, a.size, kag_items + [(1, int(i), int(tens[i]), int(units[i])) for i in tr])
            ds_te = Joint(caches, a.size, [(1, int(i), int(tens[i]), int(units[i])) for i in te])
            t0 = time.time()
            train(model, ds_tr, a.epochs, a.bs, DEFAULT_LR[name], device)
            pt, pu = predict(model, ds_te, device)
            ok = (pt == tens[te]) & (pu == units[te])
            two = num[te] >= 10
            row = dict(model=name, fold=f, n_test=len(te), acc=float(ok.mean()), acc_tens=float((pt == tens[te]).mean()),
                       acc_units=float((pu == units[te]).mean()),
                       acc_1digit=float(ok[~two].mean()) if (~two).any() else float("nan"),
                       acc_2digit=float(ok[two].mean()) if two.any() else float("nan"),
                       params=count_params(model), train_s=round(time.time() - t0, 1))
            if a.protocol == "color":
                row["held_out_config"] = int(cfg[te][0])
            print("   ", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
            np.savez(out / f"{name}_fold{f}_pred.npz", idx=te, number=num[te], pred_tens=pt, pred_units=pu)
            rows.append(row)
            with open(out / "results.csv", "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
                w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
