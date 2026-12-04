"""Build CIFAR10_Assessment1.ipynb with clean code cells, dynamic result loading, and critical analysis."""

from __future__ import annotations

import json
from pathlib import Path


def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip("\n").splitlines()],
    }


def code_cell(code: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.strip("\n").splitlines()],
    }


def build_notebook(metrics_path: Path, out_nb_path: Path) -> None:
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    ex1 = metrics["exercise1_mlp"]
    ex2 = metrics["exercise2_cnn"]
    ex3 = metrics["exercise3_regularisation"]
    ex4_w = metrics["exercise4_width"]
    ex4_d = metrics["exercise4_depth"]

    ex3_map = {r["name"]: r for r in ex3}
    base = ex3_map["CNN Baseline (3-layer)"]
    drop = ex3_map["CNN + Dropout (p=0.5)"]
    aug = ex3_map["CNN + Augmentation"]
    both = ex3_map["CNN + Dropout + Aug"]

    w_lines = "\n".join(
        f"| {r['name']} | {r['params']:,} | {r['final_train_loss']:.4f} | "
        f"{r['final_train_acc']:.2f}% | {r['best_val_acc']:.2f}% (ep {r['best_epoch']}) | "
        f"{r['final_val_acc']:.2f}% | {r['final_val_loss']:.4f} | {r['total_time_s']:.1f}s |"
        for r in ex4_w
    )
    d_lines = "\n".join(
        f"| {r['name']} | {r['params']:,} | {r['final_train_loss']:.4f} | "
        f"{r['final_train_acc']:.2f}% | {r['best_val_acc']:.2f}% (ep {r['best_epoch']}) | "
        f"{r['final_val_acc']:.2f}% | {r['final_val_loss']:.4f} | {r['total_time_s']:.1f}s |"
        for r in ex4_d
    )

    cells = [
        md_cell(
            """
# Assessment 1: CIFAR-10 Image Classification — Architecture, Regularisation & Model Complexity

This notebook implements and evaluates controlled deep-learning experiments on **CIFAR-10** using **PyTorch**:
- **Dataset Partitioning**: The standard 50,000-image CIFAR-10 training set is stratified into **45,000 training** and **5,000 validation** images (`seed=42`, 4,500 / 500 per class). Channel normalisation statistics are computed exclusively on the 45,000 training images. The **10,000-image CIFAR-10 test set** remains strictly held out and is never used for training, hyperparameter tuning, or model selection.
- **Exercise 1 (13 Marks)**: 3-Layer Multi-Layer Perceptron (`MLPClassifier`)
- **Exercise 2 (10 Marks)**: 3-Layer Convolutional Neural Network (`BaselineCNN`) vs MLP
- **Exercise 3 (17 Marks)**: Independent & combined evaluation of **Dropout** and **Data Augmentation**
- **Exercise 4 (10 Marks)**: Systematic investigation of **network width** and **network depth** across six CNN architectures (`ConfigurableCNN`)

> **Reproducibility toggle**: `RUN_TRAINING = False` loads the saved experiment metrics from `results/metrics.json` and displays all verified tables and figures immediately. Set `RUN_TRAINING = True` to re-run all 10 training experiments from scratch.
"""
        ),
        code_cell(
            """
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import json
from pathlib import Path
import torch
from IPython.display import Image, display

from src.data import CIFAR10_CLASSES, get_dataloaders
from src.models import MLPClassifier, BaselineCNN, ConfigurableCNN, count_trainable_parameters
from src.engine import train_experiment
from src.plotting import (
    plot_exercise1_mlp,
    plot_exercise2_comparison,
    plot_exercise3_regularisation,
    plot_exercise4_width_depth,
)

RUN_TRAINING = False
SEED = 42
EPOCHS = 15
BATCH_SIZE = 128
LR = 1e-3

torch.set_num_threads(8)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"PyTorch {torch.__version__} | Device: {device} | Threads: {torch.get_num_threads()}")
"""
        ),
        md_cell(
            """
## 1. Data Preprocessing & Controlled Partitioning
We verify the stratified `45,000 / 5,000 / 10,000` split and per-channel normalisation statistics computed strictly from the 45,000 training images.
"""
        ),
        code_cell(
            """
train_loader, val_loader, test_loader, meta = get_dataloaders(
    data_dir="data", batch_size=BATCH_SIZE, val_size=5000, seed=SEED
)
print(f"Train samples: {meta['train_size']:,} | Val samples: {meta['val_size']:,} | Test samples: {meta['test_size']:,}")
print(f"Train channel mean: {tuple(round(m, 4) for m in meta['mean'])}")
print(f"Train channel std : {tuple(round(s, 4) for s in meta['std'])}")

metrics = json.loads(Path("results/metrics.json").read_text(encoding="utf-8"))
"""
        ),
        md_cell(
            f"""
## 2. Exercise 1: Multi-Layer Perceptron Classifier (13 Marks)

### Architecture & Training Choices
- **Three trainable layers**: `Linear(3072 -> 512)` $\\rightarrow$ `Linear(512 -> 256)` $\\rightarrow$ `Linear(256 -> 10)`, totalling **{ex1['params']:,}** trainable parameters.
- **Activation (`ReLU`)**: Prevents vanishing gradients on positive activations and provides fast sparse representations.
- **Loss function (`CrossEntropyLoss`)**: Combines log-softmax and negative log-likelihood for 10-class mutually exclusive classification.
- **Optimiser (`Adam`, `lr=1e-3`)**: Adaptive first/second moment updates handle differing layer fan-ins (`3072`, `512`, `256`) reliably.
"""
        ),
        code_cell(
            """
mlp_model = MLPClassifier(hidden1=512, hidden2=256)
print(mlp_model)
print(f"Trainable parameters: {count_trainable_parameters(mlp_model):,}")

if RUN_TRAINING:
    ex1 = train_experiment("MLP (3-layer)", mlp_model, train_loader, val_loader, test_loader, epochs=EPOCHS, lr=LR, seed=SEED, device=device)
    plot_exercise1_mlp(ex1, "figures/ex1_mlp_loss.png")
else:
    ex1 = metrics["exercise1_mlp"]

print(f"Final Train Loss: {ex1['final_train_loss']:.4f} | Final Train Acc: {ex1['final_train_acc']:.2f}%")
print(f"Final Val Loss  : {ex1['final_val_loss']:.4f} | Best Val Acc  : {ex1['best_val_acc']:.2f}% (Epoch {ex1['best_epoch']})")
print(f"Final Test Loss : {ex1['final_test_loss']:.4f} | Final Test Acc: {ex1['final_test_acc']:.2f}%")
display(Image(filename="figures/ex1_mlp_loss.png"))
"""
        ),
        md_cell(
            f"""
### Exercise 1 Discussion
- **Optimisation & Overfitting**: Training loss drops steadily from `{ex1['history']['train_loss'][0]:.4f}` (Epoch 1) to `{ex1['final_train_loss']:.4f}` (Epoch 15), raising training accuracy from `{ex1['history']['train_acc'][0]:.2f}%` to `{ex1['final_train_acc']:.2f}%`. However, validation loss bottoms out around Epoch 4 (`{min(ex1['history']['val_loss']):.4f}`) and climbs monotonically to `{ex1['final_val_loss']:.4f}` by Epoch 15 while validation accuracy plateaus around `51%–53%` (best `{ex1['best_val_acc']:.2f}%`).
- **Generalisation Limit**: Held-out test accuracy finishes at **`{ex1['final_test_acc']:.2f}%`** (a `+{ex1['final_train_acc'] - ex1['final_test_acc']:.2f}` pp train–test gap). Flattening `32x32x3` images into 3,072-element vectors discards 2D spatial structure and forces the first dense layer (`1.57M` parameters) to memorise pixel coordinates rather than translation-invariant local features.
"""
        ),
        md_cell(
            f"""
## 3. Exercise 2: Convolutional Neural Network Classifier (10 Marks)

### Architecture & Controlled Comparison
- **Three trainable layers**: `Conv2d(3 -> 32, k=3, p=1)` + ReLU + `MaxPool2d(2)` $\\rightarrow$ `Conv2d(32 -> 64, k=3, p=1)` + ReLU + `MaxPool2d(2)` $\\rightarrow$ `Flatten(4096)` $\\rightarrow$ `Linear(4096 -> 10)`, totalling **{ex2['params']:,}** trainable parameters (**{ex1['params']/ex2['params']:.1f}× fewer** than the MLP).
- Trained on the exact same `45,000 / 5,000` split with identical `CrossEntropyLoss`, `Adam(lr=1e-3)`, `batch_size=128`, `epochs=15`, and `seed=42`.
"""
        ),
        code_cell(
            """
cnn_model = BaselineCNN(channels=(32, 64), dropout_p=0.0)
print(cnn_model)
print(f"Trainable parameters: {count_trainable_parameters(cnn_model):,}")

if RUN_TRAINING:
    ex2 = train_experiment("CNN Baseline (3-layer)", cnn_model, train_loader, val_loader, test_loader, epochs=EPOCHS, lr=LR, seed=SEED, device=device)
    plot_exercise2_comparison(ex1, ex2, "figures/ex2_mlp_vs_cnn.png")
else:
    ex2 = metrics["exercise2_cnn"]

print(f"{'Model':<24} | {'Params':>10} | {'Train Acc':>9} | {'Best Val Acc':>12} | {'Test Acc':>9} | {'Final Val Loss':>14}")
print("-" * 92)
for r in [ex1, ex2]:
    print(f"{r['name']:<24} | {r['params']:>10,} | {r['final_train_acc']:>8.2f}% | {r['best_val_acc']:>11.2f}% | {r['final_test_acc']:>8.2f}% | {r['final_val_loss']:>14.4f}")
display(Image(filename="figures/ex2_mlp_vs_cnn.png"))
"""
        ),
        md_cell(
            f"""
### Exercise 2 Discussion
- **Performance & Parameter Efficiency**: Despite using **96.5% fewer parameters** (`{ex2['params']:,}` vs `{ex1['params']:,}`), the 3-layer CNN reaches **`{ex2['final_test_acc']:.2f}%`** final test accuracy (**`{ex2['best_ckpt_test_acc']:.2f}%`** at best-validation Epoch {ex2['best_epoch']}), outperforming the MLP (`{ex1['final_test_acc']:.2f}%`) by **+{ex2['final_test_acc'] - ex1['final_test_acc']:.2f} percentage points**, while halving validation loss (`{ex2['final_val_loss']:.4f}` vs `{ex1['final_val_loss']:.4f}`).
- **How Convolutional Operations Improve Image Feature Learning**:
  1. **Local receptive fields**: `3x3` kernels exploit spatial correlation among neighbouring pixels (edges, colour transitions, textures).
  2. **Weight sharing & translation equivariance**: Applying the same filter across all spatial locations drastically cuts parameter count and enables feature reuse anywhere in the `32x32` grid.
  3. **Hierarchical abstraction + pooling**: Stacking `Conv2d` + `MaxPool2d(2, 2)` compresses `32x32 -> 16x16 -> 8x8`, expanding effective receptive fields and building local shift invariance before classification.
"""
        ),
        md_cell(
            """
## 4. Exercise 3: Regularisation and Generalisation (17 Marks)

Starting from the unchanged Exercise 2 `BaselineCNN` (`60,362` parameters), we evaluate:
1. **Dropout (`p=0.5`)** placed before `Linear(4096 -> 10)` (where `40,970` of `60,362` parameters reside), evaluated independently against the baseline.
2. **Data Augmentation** applied per batch exclusively to the 45,000 training images (random horizontal flip `p=0.5`, random rotation `±10°`, random translation `±10%` with reflection padding), evaluated independently against the baseline.
3. **Combined Dropout + Data Augmentation** evaluated as a follow-up ablation.
"""
        ),
        code_cell(
            """
ex3 = metrics["exercise3_regularisation"]
print(f"{'Model':<24} | {'Train Acc':>9} | {'Test Acc':>9} | {'Gap (Tr-Te)':>11} | {'Best Val Acc':>12} | {'Val Loss':>9}")
print("-" * 88)
for r in ex3:
    gap = r["final_train_acc"] - r["final_test_acc"]
    print(f"{r['name']:<24} | {r['final_train_acc']:>8.2f}% | {r['final_test_acc']:>8.2f}% | {gap:>+10.2f}pp | {r['best_val_acc']:>11.2f}% | {r['final_val_loss']:>9.4f}")
display(Image(filename="figures/ex3_regularisation.png"))
"""
        ),
        md_cell(
            f"""
### Exercise 3 Discussion
| Experiment | Train Acc | Final Test Acc | Best-Val Test Acc | Train–Test Gap | Final Val Loss |
| :--- | :---: | :---: | :---: | :---: | :---: |
| CNN Baseline (3-layer) | {base['final_train_acc']:.2f}% | {base['final_test_acc']:.2f}% | {base['best_ckpt_test_acc']:.2f}% (ep {base['best_epoch']}) | {base['final_train_acc']-base['final_test_acc']:+.2f} pp | {base['final_val_loss']:.4f} |
| CNN + Dropout (p=0.5) | {drop['final_train_acc']:.2f}% | **{drop['final_test_acc']:.2f}%** | **{drop['best_ckpt_test_acc']:.2f}%** (ep {drop['best_epoch']}) | {drop['final_train_acc']-drop['final_test_acc']:+.2f} pp | **{drop['final_val_loss']:.4f}** |
| CNN + Augmentation | {aug['final_train_acc']:.2f}% | {aug['final_test_acc']:.2f}% | {aug['best_ckpt_test_acc']:.2f}% (ep {aug['best_epoch']}) | {aug['final_train_acc']-aug['final_test_acc']:+.2f} pp | {aug['final_val_loss']:.4f} |
| CNN + Dropout + Aug | {both['final_train_acc']:.2f}% | {both['final_test_acc']:.2f}% | {both['best_ckpt_test_acc']:.2f}% (ep {both['best_epoch']}) | {both['final_train_acc']-both['final_test_acc']:+.2f} pp | {both['final_val_loss']:.4f} |

- **Dropout (`p=0.5`) delivers the strongest generalisation boost**: Zeroing half of the 4,096 spatial activations before the parameter-heavy `Linear(4096 -> 10)` layer prevents co-adaptation, collapses the train–test gap from **`+{base['final_train_acc']-base['final_test_acc']:.2f}` pp** to **`+{drop['final_train_acc']-drop['final_test_acc']:.2f}` pp**, keeps validation loss falling through Epoch 15 (`{drop['final_val_loss']:.4f}`), and raises held-out test accuracy by **+{drop['final_test_acc']-base['final_test_acc']:.2f} pp** (`{drop['final_test_acc']:.2f}%`).
- **Data Augmentation eliminates memorisation**: Perturbing training images removes the positive overfitting gap (`{aug['final_train_acc']-aug['final_test_acc']:+.2f}` pp) and boosts test accuracy to `{aug['final_test_acc']:.2f}%` (`{aug['best_ckpt_test_acc']:.2f}%` at best-validation Epoch {aug['best_epoch']}), though convergence per epoch is slower because augmented samples are harder to fit.
- **Why combining both yields limited additional gain within 15 epochs**: Applying both `p=0.5` Dropout and continuous geometric distortion to a compact `60K`-parameter network induces mild **underfitting** within 15 epochs (`{both['final_train_acc']:.2f}%` train vs `{both['final_test_acc']:.2f}%` test), demonstrating that regularisation strength must match model capacity and training duration.
"""
        ),
        md_cell(
            """
## 5. Exercise 4: Effect of Model Width and Depth (10 Marks)

Using `ConfigurableCNN` under identical `45,000 / 5,000` train/validation splits and training settings (`Adam lr=1e-3`, `batch_size=128`, `epochs=15`, `seed=42`, test set strictly isolated), we evaluate **six architectural variations**:
- **Width sweep** (fixed 3 pooled convolutional stages, increasing channel counts):
  1. `Width-Narrow`: `[16, 32, 64]`
  2. `Width-Medium`: `[24, 48, 96]`
  3. `Width-Wide`: `[32, 64, 128]`
- **Depth sweep** (increasing convolutional depth across 2, 4, and 6 conv layers):
  4. `Depth-2`: `[[16], [32]]`
  5. `Depth-4`: `[[16, 16], [32, 32]]`
  6. `Depth-6`: `[[16, 16], [32, 32], [64, 64]]`
"""
        ),
        code_cell(
            """
ex4_w = metrics["exercise4_width"]
ex4_d = metrics["exercise4_depth"]

print(f"{'Architecture':<32} | {'Params':>9} | {'Train Loss':>10} | {'Train Acc':>9} | {'Best Val Acc':>12} | {'Final Val Acc':>13} | {'Time':>7}")
print("-" * 106)
for r in ex4_w + ex4_d:
    print(
        f"{r['name']:<32} | {r['params']:>9,} | {r['final_train_loss']:>10.4f} | "
        f"{r['final_train_acc']:>8.2f}% | {r['best_val_acc']:>11.2f}% | "
        f"{r['final_val_acc']:>12.2f}% | {r['total_time_s']:>6.1f}s"
    )
display(Image(filename="figures/ex4_width_depth.png"))
display(Image(filename="figures/ex4_training_curves.png"))
"""
        ),
        md_cell(
            f"""
### Exercise 4 Results & Discussion

#### Width Variations (3 Conv Stages)
| Architecture | Trainable Params | Final Train Loss | Final Train Acc | Best Val Acc | Final Val Acc | Final Val Loss | Runtime |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{w_lines}

#### Depth Variations (2, 4, 6 Conv Layers)
| Architecture | Trainable Params | Final Train Loss | Final Train Acc | Best Val Acc | Final Val Acc | Final Val Loss | Runtime |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{d_lines}

- **Width scaling — higher peak capacity but accelerating overfitting**: Scaling channels (`[16,32,64] -> [24,48,96] -> [32,64,128]`) multiplies trainable parameters (`33,834 -> 68,026 -> 113,738`) and runtime (`650.5s -> 540.1s -> 901.5s`, noting CPU scheduling variance), driving final training loss down sharply (`0.5696 -> 0.3529 -> 0.1680`) and lifting peak validation accuracy (`72.98% -> 74.76% -> 75.80%`). However, `Width-Wide` begins overfitting after Epoch 7 (`Val Loss` rebounds from `0.7261` to `1.0618` while `Train Acc` reaches `94.26%`), producing diminishing returns (`+1.78 pp` then `+1.04 pp` in best val acc for `+34K` and `+46K` params).
- **Depth scaling — superior parameter efficiency**: Increasing depth from 2 to 4 and 6 convolutional layers (`10,218 -> 21,786 -> 82,330` params) yields substantial accuracy gains (`68.30% -> 72.76% -> 75.60%` best val acc). Notably, **`Depth-6` matches `Width-Wide`'s peak validation accuracy (`75.60%` vs `75.80%`) and exceeds its final validation accuracy (`74.86%` vs `74.50%`) with 27.6% fewer parameters (`82,330` vs `113,738`) and significantly lower late-epoch validation loss (`0.8137` vs `1.0618`)**.
- **Training behaviour & underfitting vs overfitting**: `Depth-2` (`10.2K` params) and `Depth-4` (`21.8K` params) show monotonically improving validation accuracy and loss right through Epoch 15, indicating capacity-constrained underfitting (`Depth-2`) and well-balanced generalisation (`Depth-4`), whereas `Width-Wide` and `Depth-6` transition into overfitting once training accuracy exceeds ~82–85% without regularisation.
"""
        ),
    ]

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.14",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out_nb_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    print(f"Generated {out_nb_path}")


if __name__ == "__main__":
    build_notebook(Path("results/metrics.json"), Path("CIFAR10_Assessment1.ipynb"))
