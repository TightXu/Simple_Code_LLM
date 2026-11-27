#!/usr/bin/env python3
"""Plot a training log (step, loss, lr, val_loss) in the style used in results/.

Usage:
    python src/plot_loss.py --csv results/1b-training-log.csv \
        --out results/loss_curve_1b.png --title "1B-v3 WSM Training Loss"

The cooldown window is detected from the LR column: it starts at the first
logged step whose LR has dropped below 95% of the run's maximum, and is drawn
as a shaded band with a dashed left edge.
"""
import argparse
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({
                "step": int(float(r["step"])),
                "loss": float(r["loss"]),
                "lr": float(r["lr"]),
                "val_loss": float(r["val_loss"]) if r.get("val_loss") else None,
            })
    return rows


def smooth(values, k=9):
    if len(values) < k:
        return np.asarray(values, dtype=float)
    kernel = np.ones(k) / k
    padded = np.concatenate([np.full(k // 2, values[0]), values, np.full(k // 2, values[-1])])
    return np.convolve(padded, kernel, mode="valid")[:len(values)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", required=True)
    ap.add_argument("--cooldown-label", default=None)
    args = ap.parse_args()

    rows = load(args.csv)
    steps = np.array([r["step"] for r in rows], dtype=float)
    loss = np.array([r["loss"] for r in rows], dtype=float)
    lrs = np.array([r["lr"] for r in rows], dtype=float)
    val_x = np.array([r["step"] for r in rows if r["val_loss"] is not None], dtype=float)
    val_y = np.array([r["val_loss"] for r in rows if r["val_loss"] is not None], dtype=float)

    fig, ax = plt.subplots(figsize=(19.5, 9.75), dpi=100)
    ax.scatter(steps, loss, s=8, color="0.75", alpha=0.55, label="train loss (raw)")
    ax.plot(steps, smooth(loss), color="#1f4e79", lw=1.6, label="train loss (smoothed)")
    if len(val_x):
        ax.plot(val_x, smooth(val_y, 5), color="#d9822b", lw=1.6, label="val loss (smoothed)")

    peak = lrs.max()
    idx = np.where(lrs < peak * 0.95)[0]
    if len(idx):
        start = steps[idx[0]]
        label = args.cooldown_label or f"cooldown (LR {peak:.1e} \u2192 {lrs[-1]:.1e})"
        ax.axvspan(start, steps[-1], color="#1f4e79", alpha=0.08, label=label)
        ax.axvline(start, color="#1f4e79", ls="--", lw=1.2)

    ax.set_title(args.title, fontsize=15)
    ax.set_xlabel("step", fontsize=12)
    ax.set_ylabel("loss", fontsize=12)
    ax.grid(True, color="0.9", lw=0.7)
    ax.legend(fontsize=11, loc="upper right", frameon=True)
    ax.set_xlim(steps.min(), steps.max())
    ax.tick_params(labelsize=10)
    fig.tight_layout()
    fig.savefig(args.out, dpi=100)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
