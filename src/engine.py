"""Training and evaluation utilities with deterministic seeding and metric tracking."""

from __future__ import annotations

import copy
import random
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .data import apply_batch_augmentation
from .models import count_trainable_parameters


def set_seed(seed: int = 42) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    augment: bool = False,
) -> Tuple[float, float]:
    """Run one training epoch and return (mean_loss, accuracy_pct)."""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)
        if augment:
            inputs = apply_batch_augmentation(inputs)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        batch_size = targets.size(0)
        total_loss += loss.item() * batch_size
        preds = outputs.argmax(dim=1)
        correct += (preds == targets).sum().item()
        total += batch_size

    return total_loss / total, 100.0 * correct / total


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    """Evaluate model on a DataLoader and return (mean_loss, accuracy_pct)."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)

        outputs = model(inputs)
        loss = criterion(outputs, targets)

        batch_size = targets.size(0)
        total_loss += loss.item() * batch_size
        preds = outputs.argmax(dim=1)
        correct += (preds == targets).sum().item()
        total += batch_size

    return total_loss / total, 100.0 * correct / total


def train_experiment(
    name: str,
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader | None = None,
    epochs: int = 15,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    augment: bool = False,
    seed: int = 42,
    device: torch.device | None = None,
) -> Dict[str, object]:
    """Train a model with consistent settings and record full epoch-by-epoch metrics."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    set_seed(seed)
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "epoch_time_s": [],
    }

    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())

    start_total = time.perf_counter()
    print(f"\n=== [{name}] params={count_trainable_parameters(model):,} | epochs={epochs} | lr={lr} | aug={augment} ===", flush=True)

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device, augment=augment)
        va_loss, va_acc = evaluate(model, val_loader, criterion, device)
        dt = time.perf_counter() - t0

        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(va_loss)
        history["val_acc"].append(va_acc)
        history["epoch_time_s"].append(dt)

        if va_acc > best_val_acc:
            best_val_acc = va_acc
            best_val_loss = va_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

        print(
            f"Epoch {epoch:02d}/{epochs:02d} ({dt:5.1f}s) | "
            f"Train Loss: {tr_loss:.4f} Acc: {tr_acc:5.2f}% | "
            f"Val Loss: {va_loss:.4f} Acc: {va_acc:5.2f}%",
            flush=True,
        )

    total_time = time.perf_counter() - start_total

    result: Dict[str, object] = {
        "name": name,
        "params": count_trainable_parameters(model),
        "epochs": epochs,
        "lr": lr,
        "total_time_s": total_time,
        "history": history,
        "final_train_loss": history["train_loss"][-1],
        "final_train_acc": history["train_acc"][-1],
        "final_val_loss": history["val_loss"][-1],
        "final_val_acc": history["val_acc"][-1],
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_val_acc": best_val_acc,
    }

    if test_loader is not None:
        final_test_loss, final_test_acc = evaluate(model, test_loader, criterion, device)
        model.load_state_dict(best_state)
        best_test_loss, best_test_acc = evaluate(model, test_loader, criterion, device)
        result["final_test_loss"] = final_test_loss
        result["final_test_acc"] = final_test_acc
        result["best_ckpt_test_loss"] = best_test_loss
        result["best_ckpt_test_acc"] = best_test_acc
        print(
            f"--> [{name}] Final Test Acc: {final_test_acc:.2f}% | "
            f"Best-Val (ep {best_epoch}) Test Acc: {best_test_acc:.2f}%",
            flush=True,
        )

    return result
