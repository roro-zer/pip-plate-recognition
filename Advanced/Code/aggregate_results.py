#!/usr/bin/env python3
"""Collects runs/<protocol>/<model>/results.csv into the tables and figures of the report.

    python aggregate_results.py --runs runs/ --out results/advanced/ [--fig ../Report/fig/]

Writes results/advanced/all_results.md (mean +- std over folds, every protocol), tables.tex (LaTeX rows used in
the report) and, when predictions exist, a confusion matrix and a robustness bar chart."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from cs_eval_utils import CLASSES

NAMES = {"cs_attnnet": "CS-AttnNet (ours)", "cs_attnnet_noA": "\\quad w/o Stream A", "cs_attnnet_noB": "\\quad w/o Stream B",
         "resnet50": "ResNet-50 (scratch)", "vit_b16": "ViT-B/16 (ImageNet)"}
ORDER = list(NAMES)
ROBUST = ["illuminant", "noise", "jpeg", "downsample"]


def load(runs: Path):
    res = {}
    for f in sorted(runs.glob("*/*/results.csv")):
        proto, model = f.parent.parent.name, f.parent.name
        res[(proto, model)] = list(csv.DictReader(open(f)))
    return res


def ms(rows, key, scale=100.0):
    v = np.array([float(r[key]) for r in rows if r.get(key, "") not in ("", "nan")])
    return (scale * v.mean(), scale * v.std(), len(v)) if len(v) else (np.nan, np.nan, 0)


def fmt(m, s, d=1):
    return "--" if np.isnan(m) else f"{m:.{d}f}\\,$\\pm$\\,{s:.{d}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results/advanced")
    ap.add_argument("--fig", default=None)
    a = ap.parse_args()
    runs, out = Path(a.runs), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = load(runs)
    md, tex = [], []

    # --- main table: CV accuracy, macro-F1, Null FA, theme-OOD acc, low-data acc, params, latency
    md.append("| model | CV acc | CV macro-F1 | Null FA | unseen theme acc | 10% data acc | params | latency ms (CPU) |")
    md.append("|---|---|---|---|---|---|---|---|")
    for m in ORDER:
        cv, th, ld = res.get(("cv", m), []), res.get(("theme", m), []), res.get(("lowdata10", m), [])
        if not (cv or th or ld):
            continue
        acc, f1, fa = ms(cv, "acc"), ms(cv, "macro_f1"), ms(cv, "null_fa")
        tacc, lacc = ms(th, "acc"), ms(ld, "acc")
        params = next((int(float(r["params"])) for r in cv + th + ld if r.get("params")), 0)
        lat = ms(cv, "latency_ms", 1.0)
        md.append(f"| {m} | {acc[0]:.1f} ± {acc[1]:.1f} ({acc[2]}) | {f1[0]:.1f} ± {f1[1]:.1f} | {fa[0]:.1f} ± {fa[1]:.1f} | "
                  f"{tacc[0]:.1f} ± {tacc[1]:.1f} ({tacc[2]}) | {lacc[0]:.1f} ± {lacc[1]:.1f} ({lacc[2]}) | {params/1e6:.2f} M | {lat[0]:.0f} |")
        tex.append(f"{NAMES[m]} & {fmt(*acc[:2])} & {fmt(*f1[:2])} & {fmt(*fa[:2])} & {fmt(*tacc[:2])} & {fmt(*lacc[:2])} & "
                   f"{params/1e6:.1f}\\,M & {'--' if np.isnan(lat[0]) else f'{lat[0]:.0f}'} \\\\")

    # --- robustness table (CV protocol)
    md += ["", "| model | clean | " + " | ".join(ROBUST) + " |", "|---|---|" + "---|" * len(ROBUST)]
    rtex = []
    for m in ORDER:
        cv = res.get(("cv", m), [])
        if not cv or not cv[0].get("acc_clean_raw"):
            continue
        c = ms(cv, "acc_clean_raw")
        ds = [ms(cv, f"dacc_{k}") for k in ROBUST]
        md.append(f"| {m} | {c[0]:.1f} | " + " | ".join(f"{d[0]:+.1f} ± {d[1]:.1f}" for d in ds) + " |")
        rtex.append(f"{NAMES[m]} & {c[0]:.1f} & " + " & ".join(f"{d[0]:+.1f}" for d in ds) + " \\\\")
    (out / "all_results.md").write_text("\n".join(md) + "\n")
    (out / "tables.tex").write_text("% main table rows\n" + "\n".join(tex) + "\n\n% robustness rows\n" + "\n".join(rtex) + "\n")
    print("\n".join(md))

    if a.fig:
        fig_dir = Path(a.fig); fig_dir.mkdir(parents=True, exist_ok=True)
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        # confusion matrix of CS-AttnNet, CV protocol, all folds pooled
        preds = sorted((runs / "cv" / "cs_attnnet").glob("*_pred.npz"))
        if preds:
            y = np.concatenate([np.load(p)["y"] for p in preds]); p_ = np.concatenate([np.load(p)["pred"] for p in preds])
            labs = sorted(set(y.tolist()) | set(p_.tolist()))
            cm = np.zeros((len(labs), len(labs)), int)
            for t, q in zip(y, p_):
                cm[labs.index(t), labs.index(q)] += 1
            fig, ax = plt.subplots(figsize=(3.4, 3.0))
            ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
            names = [CLASSES[i] if CLASSES[i] != "NULL" else "Ø" for i in labs]
            ax.set_xticks(range(len(labs)), names, fontsize=7); ax.set_yticks(range(len(labs)), names, fontsize=7)
            for i in range(len(labs)):
                for j in range(len(labs)):
                    if cm[i, j] and i != j:
                        ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=6, color="#b00")
            ax.set_xlabel("predicted", fontsize=8); ax.set_ylabel("true", fontsize=8)
            fig.tight_layout(); fig.savefig(fig_dir / "confusion_cs_attnnet.pdf"); plt.close(fig)
        # robustness bars
        ms_ = [m for m in ORDER if res.get(("cv", m)) and res[("cv", m)][0].get("acc_clean_raw")]
        if ms_:
            conds = ["clean_raw"] + ROBUST
            fig, ax = plt.subplots(figsize=(3.4, 2.2))
            w = 0.8 / len(ms_)
            for k, m in enumerate(ms_):
                v = [ms(res[("cv", m)], f"acc_{c}") for c in conds]
                ax.bar(np.arange(len(conds)) + k * w - 0.4 + w / 2, [x[0] for x in v], w, yerr=[x[1] for x in v],
                       label=NAMES[m].replace("\\quad ", ""), capsize=1.5, error_kw=dict(lw=0.6))
            ax.set_xticks(range(len(conds)), ["clean", "illum.", "noise", "JPEG", "down×2"], fontsize=7)
            ax.set_ylabel("accuracy (%)", fontsize=8); ax.set_ylim(0, 105); ax.tick_params(labelsize=7)
            ax.legend(fontsize=5.5, ncol=2, loc="lower left"); fig.tight_layout()
            fig.savefig(fig_dir / "robustness.pdf"); plt.close(fig)


if __name__ == "__main__":
    main()
