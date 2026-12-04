"""Matplotlib plotting utilities for Exercises 1-4."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 200,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
    }
)


def plot_exercise1_mlp(mlp_res: Dict[str, object], out_path: str | Path) -> None:
    """Plot Exercise 1: MLP training & validation loss (and accuracy)."""
    hist = mlp_res["history"]
    epochs = np.arange(1, len(hist["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    axes[0].plot(epochs, hist["train_loss"], marker="o", ms=4, label="Training Loss", color="#1f77b4")
    axes[0].plot(epochs, hist["val_loss"], marker="s", ms=4, label="Validation Loss", color="#d62728")
    axes[0].set_title("Exercise 1: MLP Training & Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()

    axes[1].plot(epochs, hist["train_acc"], marker="o", ms=4, label="Training Accuracy", color="#1f77b4")
    axes[1].plot(epochs, hist["val_acc"], marker="s", ms=4, label="Validation Accuracy", color="#d62728")
    axes[1].axhline(
        mlp_res["final_test_acc"],
        linestyle="--",
        color="#2ca02c",
        label=f"Test Acc ({mlp_res['final_test_acc']:.2f}%)",
    )
    axes[1].set_title("Exercise 1: MLP Training & Validation Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].legend()

    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_exercise2_comparison(
    mlp_res: Dict[str, object],
    cnn_res: Dict[str, object],
    out_path: str | Path,
) -> None:
    """Plot Exercise 2: MLP vs CNN loss, accuracy, and parameter efficiency."""
    mlp_h = mlp_res["history"]
    cnn_h = cnn_res["history"]
    epochs_m = np.arange(1, len(mlp_h["train_loss"]) + 1)
    epochs_c = np.arange(1, len(cnn_h["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))

    # Loss
    axes[0].plot(epochs_m, mlp_h["train_loss"], "--", color="#1f77b4", alpha=0.8, label="MLP Train")
    axes[0].plot(epochs_m, mlp_h["val_loss"], "-", color="#1f77b4", marker="o", ms=3, label="MLP Val")
    axes[0].plot(epochs_c, cnn_h["train_loss"], "--", color="#ff7f0e", alpha=0.8, label="CNN Train")
    axes[0].plot(epochs_c, cnn_h["val_loss"], "-", color="#ff7f0e", marker="s", ms=3, label="CNN Val")
    axes[0].set_title("Training & Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend(fontsize=8)

    # Validation & Train Accuracy
    axes[1].plot(epochs_m, mlp_h["train_acc"], "--", color="#1f77b4", alpha=0.8, label="MLP Train")
    axes[1].plot(epochs_m, mlp_h["val_acc"], "-", color="#1f77b4", marker="o", ms=3, label="MLP Val")
    axes[1].plot(epochs_c, cnn_h["train_acc"], "--", color="#ff7f0e", alpha=0.8, label="CNN Train")
    axes[1].plot(epochs_c, cnn_h["val_acc"], "-", color="#ff7f0e", marker="s", ms=3, label="CNN Val")
    axes[1].set_title("Training & Validation Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].legend(fontsize=8)

    # Parameter Count vs Test Accuracy
    models = ["MLP\n(3 layers)", "CNN\n(3 layers)"]
    test_accs = [mlp_res["final_test_acc"], cnn_res["final_test_acc"]]
    params_k = [mlp_res["params"] / 1e3, cnn_res["params"] / 1e3]

    x = np.arange(len(models))
    bars = axes[2].bar(x, test_accs, width=0.48, color=["#1f77b4", "#ff7f0e"], alpha=0.9)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(models)
    axes[2].set_ylim(0, max(test_accs) + 18)
    axes[2].set_ylabel("Test Accuracy (%)")
    axes[2].set_title("Test Accuracy & Parameter Count")
    for bar, acc, pk in zip(bars, test_accs, params_k):
        axes[2].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.5,
            f"{acc:.2f}%\n({pk:,.1f}K params)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    fig.suptitle("Exercise 2: MLP vs Baseline CNN on CIFAR-10", fontsize=12, y=1.02)
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_exercise3_regularisation(
    results: List[Dict[str, object]],
    out_path: str | Path,
) -> None:
    """Plot Exercise 3: Train vs Test accuracy, generalisation gap, and val loss curves."""
    names = [r["name"] for r in results]
    train_accs = [r["final_train_acc"] for r in results]
    test_accs = [r["final_test_acc"] for r in results]
    gaps = [tr - te for tr, te in zip(train_accs, test_accs)]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))

    x = np.arange(len(names))
    w = 0.35
    b1 = axes[0].bar(x - w / 2, train_accs, width=w, label="Train Accuracy", color="#4c72b0")
    b2 = axes[0].bar(x + w / 2, test_accs, width=w, label="Test Accuracy", color="#55a868")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=12, ha="right", fontsize=8.5)
    axes[0].set_ylim(0, 105)
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_title("Train vs Test Accuracy")
    axes[0].legend(fontsize=8)
    for bar in list(b1) + list(b2):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.0,
            f"{bar.get_height():.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )

    colors_gap = ["#c44e52" if g > 10 else "#dd8452" if g > 5 else "#55a868" for g in gaps]
    bgap = axes[1].bar(x, gaps, width=0.5, color=colors_gap)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=12, ha="right", fontsize=8.5)
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_ylabel("Train - Test Gap (percentage pts)")
    axes[1].set_title("Generalisation Gap (Lower = Less Overfitting)")
    for bar, g in zip(bgap, gaps):
        y_pos = bar.get_height() + 0.6 if g >= 0 else bar.get_height() - 1.8
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            y_pos,
            f"{g:+.2f} pp",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
        )

    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]
    for idx, r in enumerate(results):
        epochs = np.arange(1, len(r["history"]["val_loss"]) + 1)
        axes[2].plot(
            epochs,
            r["history"]["val_loss"],
            marker="o",
            ms=3,
            color=palette[idx % len(palette)],
            label=r["name"],
        )
    axes[2].set_title("Validation Loss Trajectory")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Validation Loss")
    axes[2].legend(fontsize=8)

    fig.suptitle("Exercise 3: Effect of Dropout & Data Augmentation on CNN Generalisation", fontsize=12, y=1.02)
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_exercise4_width_depth(
    width_results: List[Dict[str, object]],
    depth_results: List[Dict[str, object]],
    out_summary_path: str | Path,
    out_curves_path: str | Path,
) -> None:
    """Plot Exercise 4: Width/Depth summary & complexity tradeoff + training curves."""
    # 1) Summary figure (3 panels)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))

    # Panel A: Width variations
    w_labels = [r["label"] for r in width_results]
    w_val = [r["best_val_acc"] for r in width_results]
    w_final_val = [r["final_val_acc"] for r in width_results]
    w_loss = [r["final_train_loss"] for r in width_results]
    xw = np.arange(len(w_labels))

    ax_w2 = axes[0].twinx()
    ax_w2.spines["right"].set_visible(True)
    l1 = axes[0].plot(xw, w_val, marker="o", lw=2, color="#1f77b4", label="Best Val Acc (%)")
    l2 = axes[0].plot(xw, w_final_val, marker="^", lw=1.5, ls="--", color="#17becf", label="Final Val Acc (%)")
    l3 = ax_w2.plot(xw, w_loss, marker="s", lw=2, color="#d62728", label="Final Train Loss")
    axes[0].set_xticks(xw)
    axes[0].set_xticklabels(w_labels, fontsize=8.5)
    axes[0].set_ylabel("Validation Accuracy (%)")
    ax_w2.set_ylabel("Final Training Loss", color="#d62728")
    axes[0].set_title("Effect of Network Width (3 Conv Layers)")
    lines = l1 + l2 + l3
    axes[0].legend(lines, [l.get_label() for l in lines], loc="center right", fontsize=7.5)

    # Panel B: Depth variations
    d_labels = [r["label"] for r in depth_results]
    d_val = [r["best_val_acc"] for r in depth_results]
    d_final_val = [r["final_val_acc"] for r in depth_results]
    d_loss = [r["final_train_loss"] for r in depth_results]
    xd = np.arange(len(d_labels))

    ax_d2 = axes[1].twinx()
    ax_d2.spines["right"].set_visible(True)
    l1 = axes[1].plot(xd, d_val, marker="o", lw=2, color="#2ca02c", label="Best Val Acc (%)")
    l2 = axes[1].plot(xd, d_final_val, marker="^", lw=1.5, ls="--", color="#98df8a", label="Final Val Acc (%)")
    l3 = ax_d2.plot(xd, d_loss, marker="s", lw=2, color="#d62728", label="Final Train Loss")
    axes[1].set_xticks(xd)
    axes[1].set_xticklabels(d_labels, fontsize=8.5)
    axes[1].set_ylabel("Validation Accuracy (%)")
    ax_d2.set_ylabel("Final Training Loss", color="#d62728")
    axes[1].set_title("Effect of Network Depth")
    lines = l1 + l2 + l3
    axes[1].legend(lines, [l.get_label() for l in lines], loc="center right", fontsize=7.5)

    # Panel C: Val Acc vs Trainable Parameters (log scale)
    for group, res_list, color, marker in [
        ("Width Sweep", width_results, "#1f77b4", "o"),
        ("Depth Sweep", depth_results, "#2ca02c", "s"),
    ]:
        params = [r["params"] for r in res_list]
        vals = [r["best_val_acc"] for r in res_list]
        axes[2].plot(params, vals, marker=marker, ms=7, lw=1.5, color=color, label=group)
        for r in res_list:
            axes[2].annotate(
                r["short_name"],
                (r["params"], r["best_val_acc"]),
                textcoords="offset points",
                xytext=(0, 7),
                ha="center",
                fontsize=7.5,
            )
    axes[2].set_xscale("log")
    axes[2].set_xlabel("Trainable Parameters (log scale)")
    axes[2].set_ylabel("Best Validation Accuracy (%)")
    axes[2].set_title("Complexity vs Validation Accuracy")
    axes[2].legend(fontsize=8)

    fig.suptitle("Exercise 4: Effect of Model Width & Depth on CIFAR-10", fontsize=12, y=1.02)
    fig.tight_layout()
    Path(out_summary_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_summary_path, bbox_inches="tight")
    plt.close(fig)

    # 2) Training & validation curves across all 6 variations
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    w_colors = ["#6baed6", "#2171b5", "#08306b"]
    d_colors = ["#74c476", "#238b45", "#00441b"]

    for r, col in zip(width_results, w_colors):
        ep = np.arange(1, len(r["history"]["train_loss"]) + 1)
        axes[0, 0].plot(ep, r["history"]["train_loss"], "--", color=col, alpha=0.75, label=f"{r['short_name']} Train")
        axes[0, 0].plot(ep, r["history"]["val_loss"], "-", color=col, lw=2, label=f"{r['short_name']} Val")
        axes[0, 1].plot(ep, r["history"]["val_acc"], "-o", ms=3, color=col, label=r["short_name"])

    for r, col in zip(depth_results, d_colors):
        ep = np.arange(1, len(r["history"]["train_loss"]) + 1)
        axes[1, 0].plot(ep, r["history"]["train_loss"], "--", color=col, alpha=0.75, label=f"{r['short_name']} Train")
        axes[1, 0].plot(ep, r["history"]["val_loss"], "-", color=col, lw=2, label=f"{r['short_name']} Val")
        axes[1, 1].plot(ep, r["history"]["val_acc"], "-s", ms=3, color=col, label=r["short_name"])

    axes[0, 0].set_title("Width Variations: Train (--) vs Val (-) Loss")
    axes[0, 1].set_title("Width Variations: Validation Accuracy")
    axes[1, 0].set_title("Depth Variations: Train (--) vs Val (-) Loss")
    axes[1, 1].set_title("Depth Variations: Validation Accuracy")
    for ax in axes.flat:
        ax.set_xlabel("Epoch")
        ax.legend(fontsize=7.5, ncol=2)
    axes[0, 0].set_ylabel("Loss")
    axes[1, 0].set_ylabel("Loss")
    axes[0, 1].set_ylabel("Accuracy (%)")
    axes[1, 1].set_ylabel("Accuracy (%)")

    fig.tight_layout()
    fig.savefig(out_curves_path, bbox_inches="tight")
    plt.close(fig)
