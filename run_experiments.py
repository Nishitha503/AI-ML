"""Main experiment runner for CIFAR-10 Assessment 1 (Exercises 1-4)."""

from __future__ import annotations

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import json
from pathlib import Path
from typing import Dict, List

import torch

from src.data import get_dataloaders
from src.engine import train_experiment
from src.models import BaselineCNN, ConfigurableCNN, MLPClassifier
from src.plotting import (
    plot_exercise1_mlp,
    plot_exercise2_comparison,
    plot_exercise3_regularisation,
    plot_exercise4_width_depth,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run CIFAR-10 Assessment 1 experiments.")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--out-dir", type=str, default="results")
    parser.add_argument("--fig-dir", type=str, default="figures")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cnn-c1", type=int, default=32)
    parser.add_argument("--cnn-c2", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--exercises", type=int, nargs="+", default=[1, 2, 3, 4])
    return parser.parse_args()


def load_existing_results(metrics_path: Path) -> Dict[str, object]:
    if metrics_path.exists():
        return json.loads(metrics_path.read_text(encoding="utf-8"))
    return {}


def save_results(metrics_path: Path, data: Dict[str, object]) -> None:
    metrics_path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    torch.set_num_threads(args.threads)

    out_dir = Path(args.out_dir)
    fig_dir = Path(args.fig_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.json"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} | PyTorch threads: {torch.get_num_threads()}", flush=True)

    train_loader, val_loader, test_loader, meta = get_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        val_size=5000,
        seed=args.seed,
    )
    print(
        f"Data ready: train={meta['train_size']}, val={meta['val_size']}, "
        f"test={meta['test_size']}, mean={tuple(round(x, 4) for x in meta['mean'])}, "
        f"std={tuple(round(x, 4) for x in meta['std'])}",
        flush=True,
    )

    all_results = load_existing_results(metrics_path)
    all_results["config"] = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "seed": args.seed,
        "cnn_channels": [args.cnn_c1, args.cnn_c2],
        "dropout_p": args.dropout,
        "device": str(device),
        "threads": torch.get_num_threads(),
        **meta,
    }
    save_results(metrics_path, all_results)

    # ------------------------------------------------------------------
    # Exercise 1: 3-Layer MLP Classifier
    # ------------------------------------------------------------------
    if 1 in args.exercises:
        mlp_model = MLPClassifier(hidden1=512, hidden2=256)
        mlp_res = train_experiment(
            name="MLP (3-layer)",
            model=mlp_model,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            epochs=args.epochs,
            lr=args.lr,
            seed=args.seed,
            device=device,
        )
        all_results["exercise1_mlp"] = mlp_res
        save_results(metrics_path, all_results)
        plot_exercise1_mlp(mlp_res, fig_dir / "ex1_mlp_loss.png")

    # ------------------------------------------------------------------
    # Exercise 2: 3-Layer CNN Classifier
    # ------------------------------------------------------------------
    if 2 in args.exercises:
        cnn_base_model = BaselineCNN(channels=(args.cnn_c1, args.cnn_c2), dropout_p=0.0)
        cnn_base_res = train_experiment(
            name="CNN Baseline (3-layer)",
            model=cnn_base_model,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            epochs=args.epochs,
            lr=args.lr,
            seed=args.seed,
            device=device,
        )
        all_results["exercise2_cnn"] = cnn_base_res
        save_results(metrics_path, all_results)
        if "exercise1_mlp" in all_results:
            plot_exercise2_comparison(all_results["exercise1_mlp"], cnn_base_res, fig_dir / "ex2_mlp_vs_cnn.png")

    # ------------------------------------------------------------------
    # Exercise 3: Regularisation and Generalisation
    # ------------------------------------------------------------------
    if 3 in args.exercises:
        cnn_base_res = all_results["exercise2_cnn"]

        cnn_drop_model = BaselineCNN(channels=(args.cnn_c1, args.cnn_c2), dropout_p=args.dropout)
        cnn_drop_res = train_experiment(
            name=f"CNN + Dropout (p={args.dropout})",
            model=cnn_drop_model,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            epochs=args.epochs,
            lr=args.lr,
            seed=args.seed,
            device=device,
        )

        cnn_aug_model = BaselineCNN(channels=(args.cnn_c1, args.cnn_c2), dropout_p=0.0)
        cnn_aug_res = train_experiment(
            name="CNN + Augmentation",
            model=cnn_aug_model,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            epochs=args.epochs,
            lr=args.lr,
            augment=True,
            seed=args.seed,
            device=device,
        )

        cnn_both_model = BaselineCNN(channels=(args.cnn_c1, args.cnn_c2), dropout_p=args.dropout)
        cnn_both_res = train_experiment(
            name="CNN + Dropout + Aug",
            model=cnn_both_model,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            epochs=args.epochs,
            lr=args.lr,
            augment=True,
            seed=args.seed,
            device=device,
        )

        ex3_results = [cnn_base_res, cnn_drop_res, cnn_aug_res, cnn_both_res]
        all_results["exercise3_regularisation"] = ex3_results
        save_results(metrics_path, all_results)
        plot_exercise3_regularisation(ex3_results, fig_dir / "ex3_regularisation.png")

    # ------------------------------------------------------------------
    # Exercise 4: Effect of Model Width and Depth (6 Variations)
    # ------------------------------------------------------------------
    if 4 in args.exercises:
        width_specs = [
            ("Width-Narrow [16,32,64]", "W1: 16-32-64", [[16], [32], [64]]),
            ("Width-Medium [24,48,96]", "W2: 24-48-96", [[24], [48], [96]]),
            ("Width-Wide [32,64,128]", "W3: 32-64-128", [[32], [64], [128]]),
        ]
        depth_specs = [
            ("Depth-2 [16,32]", "D1: 2 Conv", [[16], [32]]),
            ("Depth-4 [16,16,32,32]", "D2: 4 Conv", [[16, 16], [32, 32]]),
            ("Depth-6 [16,16,32,32,64,64]", "D3: 6 Conv", [[16, 16], [32, 32], [64, 64]]),
        ]

        width_results: List[Dict[str, object]] = list(all_results.get("exercise4_width", []))
        done_width = {r["name"]: r for r in width_results}
        for full_name, label, stages in width_specs:
            if full_name in done_width:
                print(f"Skipping completed {full_name}", flush=True)
                continue
            if train_loader.generator is not None:
                train_loader.generator.manual_seed(args.seed)
            model = ConfigurableCNN(stage_channels=stages)
            res = train_experiment(
                name=full_name,
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                test_loader=None,  # keep test partition strictly untouched during complexity exploration
                epochs=args.epochs,
                lr=args.lr,
                seed=args.seed,
                device=device,
            )
            res["label"] = label
            res["short_name"] = label.split(":")[0]
            res["stages"] = stages
            width_results.append(res)
            all_results["exercise4_width"] = width_results
            save_results(metrics_path, all_results)

        depth_results: List[Dict[str, object]] = list(all_results.get("exercise4_depth", []))
        done_depth = {r["name"]: r for r in depth_results}
        for full_name, label, stages in depth_specs:
            if full_name in done_depth:
                print(f"Skipping completed {full_name}", flush=True)
                continue
            if train_loader.generator is not None:
                train_loader.generator.manual_seed(args.seed)
            model = ConfigurableCNN(stage_channels=stages)
            res = train_experiment(
                name=full_name,
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                test_loader=None,  # keep test partition strictly untouched during complexity exploration
                epochs=args.epochs,
                lr=args.lr,
                seed=args.seed,
                device=device,
            )
            res["label"] = label
            res["short_name"] = label.split(":")[0]
            res["stages"] = stages
            depth_results.append(res)
            all_results["exercise4_depth"] = depth_results
            save_results(metrics_path, all_results)

        plot_exercise4_width_depth(
            width_results,
            depth_results,
            fig_dir / "ex4_width_depth.png",
            fig_dir / "ex4_training_curves.png",
        )

    print(f"\nSelected exercises {args.exercises} complete! Metrics saved to {metrics_path}", flush=True)


if __name__ == "__main__":
    main()
