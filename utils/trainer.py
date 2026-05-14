"""
Training utilities: one-epoch loop, validation, full training with early stopping.
Matches the training protocol in Section 4.2 of the paper.
"""

import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------------------------------------------------------------------------
# Hyperparameters (Section 4.2)
# -------------------------------------------------------------------------
LR           = 1e-4
WEIGHT_DECAY = 1e-4
NUM_EPOCHS   = 50
PATIENCE     = 10


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler,          # GradScaler or None
) -> Tuple[float, float]:
    """One training epoch. Returns (avg_loss, accuracy%)."""
    model.train()
    total_loss, correct = 0.0, 0

    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()

        if scaler is not None:
            with torch.cuda.amp.autocast():
                logits, _ = model(imgs)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            logits, _ = model(imgs)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        total_loss += loss.item()
        correct    += (logits.argmax(1) == labels).sum().item()

    n = len(loader.dataset)
    return total_loss / len(loader), 100.0 * correct / n


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
) -> Tuple[float, float, List, List]:
    """Validation pass. Returns (avg_loss, accuracy%, y_true, y_pred)."""
    model.eval()
    total_loss, correct = 0.0, 0
    y_true, y_pred = [], []

    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        logits, _    = model(imgs)
        loss         = criterion(logits, labels)
        total_loss  += loss.item()
        preds        = logits.argmax(1)
        correct     += (preds == labels).sum().item()
        y_true.extend(labels.cpu().tolist())
        y_pred.extend(preds.cpu().tolist())

    n = len(loader.dataset)
    return total_loss / len(loader), 100.0 * correct / n, y_true, y_pred


def train_model(
    model: nn.Module,
    model_name: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    ckpt_path: str,
    num_epochs: int = NUM_EPOCHS,
    patience: int   = PATIENCE,
) -> Tuple[Dict, float]:
    """Full training loop with early stopping and best-checkpoint saving."""
    model.to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2
    )
    scaler = torch.cuda.amp.GradScaler() if torch.cuda.is_available() else None

    best_acc = 0.0
    counter  = 0
    history  = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    print(f"\n{'='*65}")
    print(f"  Training : {model_name}  |  max {num_epochs} epochs")
    print(f"{'='*65}")

    for epoch in range(num_epochs):
        t0 = time.time()
        t_loss, t_acc = train_one_epoch(model, train_loader, criterion, optimizer, scaler)
        v_loss, v_acc, _, _ = validate(model, val_loader, criterion)
        scheduler.step()
        elapsed = time.time() - t0

        history["train_loss"].append(t_loss)
        history["val_loss"].append(v_loss)
        history["train_acc"].append(t_acc)
        history["val_acc"].append(v_acc)

        print(
            f"  [{epoch+1:03d}/{num_epochs}]  "
            f"Train: loss={t_loss:.4f} acc={t_acc:.2f}%  |  "
            f"Val: loss={v_loss:.4f} acc={v_acc:.2f}%  ({elapsed:.1f}s)"
        )

        if v_acc > best_acc:
            best_acc = v_acc
            torch.save(model.state_dict(), ckpt_path)
            counter = 0
        else:
            counter += 1
            if counter >= patience:
                print(f"  Early stopping triggered at epoch {epoch+1}")
                break

    print(f"  Best Val Acc : {best_acc:.2f}%  →  saved to {ckpt_path}")
    return history, best_acc


def final_evaluation(
    model: nn.Module,
    test_loader: DataLoader,
    class_names: List[str],
    model_name: str = "",
) -> None:
    """Print full classification report on test set."""
    criterion = nn.CrossEntropyLoss()
    _, acc, y_true, y_pred = validate(model, test_loader, criterion)
    print(f"\n  {model_name}  |  Test Acc: {acc:.2f}%")
    print(classification_report(y_true, y_pred, target_names=class_names, digits=4))
