"""
Uncertainty quantification and selective prediction utilities.

Implements the analysis from Section 4.10-4.11 of the paper:
  - Entropy-based correct / misclassified separation
  - Expected Calibration Error (ECE)
  - Brier Score
  - Selective prediction under entropy thresholds
"""

from typing import List, Dict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# -------------------------------------------------------------------------
# MC Dropout inference
# -------------------------------------------------------------------------

def mc_predict(
    model: nn.Module,
    x: torch.Tensor,
    mc_samples: int = 10,
) -> tuple:
    """Run K stochastic forward passes; return (mean_probs, entropy).
    
    Eq. (21)-(22) in the paper.
    """
    model.eval()
    # Activate dropout for MC sampling
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()

    with torch.no_grad():
        preds = torch.stack(
            [torch.softmax(model(x)[0], dim=-1) for _ in range(mc_samples)],
            dim=0
        )

    # Restore eval mode
    model.eval()

    mean_p  = preds.mean(0)                                      # (B, C)
    entropy = -(mean_p * (mean_p + 1e-8).log()).sum(-1)          # (B,)
    return mean_p, entropy


# -------------------------------------------------------------------------
# Calibration metrics
# -------------------------------------------------------------------------

def expected_calibration_error(
    confidences: np.ndarray,
    accuracies: np.ndarray,
    n_bins: int = 15,
) -> float:
    """ECE: weighted average calibration gap across confidence bins."""
    bins       = np.linspace(0, 1, n_bins + 1)
    ece        = 0.0
    n_samples  = len(confidences)

    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (confidences > lo) & (confidences <= hi)
        if mask.sum() == 0:
            continue
        avg_conf = confidences[mask].mean()
        avg_acc  = accuracies[mask].mean()
        ece     += (mask.sum() / n_samples) * abs(avg_conf - avg_acc)
    return float(ece)


def brier_score(probs: np.ndarray, labels: np.ndarray, n_classes: int) -> float:
    """Multi-class Brier Score."""
    one_hot = np.eye(n_classes)[labels]
    return float(((probs - one_hot) ** 2).sum(axis=1).mean())


# -------------------------------------------------------------------------
# Full uncertainty evaluation on a dataset split
# -------------------------------------------------------------------------

@torch.no_grad()
def uncertainty_evaluation(
    model: nn.Module,
    loader: DataLoader,
    class_names: List[str],
    mc_samples: int = 10,
) -> Dict:
    """Compute entropy statistics and calibration metrics (Tables 13-15)."""
    all_probs, all_labels, all_entropy = [], [], []

    for imgs, labels in loader:
        imgs = imgs.to(device)
        mp, ent = mc_predict(model, imgs, mc_samples)
        all_probs.append(mp.cpu().numpy())
        all_labels.append(labels.numpy())
        all_entropy.append(ent.cpu().numpy())

    probs   = np.concatenate(all_probs)
    labels  = np.concatenate(all_labels)
    entropy = np.concatenate(all_entropy)

    preds       = probs.argmax(axis=1)
    correct_mask = (preds == labels)
    n_classes   = len(class_names)

    correct_ent     = entropy[correct_mask]
    wrong_ent       = entropy[~correct_mask]
    confidences     = probs.max(axis=1)
    correct_flags   = correct_mask.astype(float)
    ece  = expected_calibration_error(confidences, correct_flags)
    bs   = brier_score(probs, labels, n_classes)

    return {
        "n_correct":   int(correct_mask.sum()),
        "n_wrong":     int((~correct_mask).sum()),
        "n_total":     len(labels),
        "mean_H_correct": float(correct_ent.mean()) if len(correct_ent) else 0.0,
        "mean_H_wrong":   float(wrong_ent.mean())   if len(wrong_ent) else 0.0,
        "mean_H_all":     float(entropy.mean()),
        "ece":            ece,
        "brier_score":    bs,
        "entropy":        entropy,
        "labels":         labels,
        "preds":          preds,
    }


# -------------------------------------------------------------------------
# Selective prediction
# -------------------------------------------------------------------------

def selective_prediction(
    entropy: np.ndarray,
    labels: np.ndarray,
    preds: np.ndarray,
    thresholds: List[float] = [0.05, 0.10, 0.20, 0.30],
) -> List[Dict]:
    """Evaluate selective prediction at multiple entropy thresholds (Table 16)."""
    n = len(labels)
    results = []

    for tau in thresholds:
        keep = entropy <= tau
        if keep.sum() == 0:
            continue
        auto_acc  = (preds[keep] == labels[keep]).mean() * 100
        referral  = (~keep).mean() * 100
        coverage  = keep.mean() * 100
        errors    = (preds != labels)
        caught    = int((errors & ~keep).sum())
        missed    = int((errors & keep).sum())
        n_errors  = int(errors.sum())

        results.append({
            "tau":      tau,
            "coverage": round(coverage, 1),
            "auto_acc": round(auto_acc, 2),
            "referral": round(referral, 1),
            "missed":   missed,
            "caught":   caught,
            "n_errors": n_errors,
        })

    # No threshold baseline
    baseline_acc = (preds == labels).mean() * 100
    results.append({
        "tau":      None,
        "coverage": 100.0,
        "auto_acc": round(baseline_acc, 2),
        "referral": 0.0,
        "missed":   int((preds != labels).sum()),
        "caught":   0,
        "n_errors": int((preds != labels).sum()),
    })
    return results


def print_selective_table(results: List[Dict], dataset_name: str = "") -> None:
    """Pretty-print selective prediction table."""
    print(f"\n  Selective Prediction — {dataset_name}")
    print(f"  {'τ':>6}  {'Coverage':>9}  {'Auto-ACC':>9}  "
          f"{'Referral':>9}  {'Missed':>7}  {'Caught':>7}")
    print("  " + "-" * 58)
    for r in results:
        tau = f"{r['tau']:.2f}" if r["tau"] is not None else "None"
        print(f"  {tau:>6}  {r['coverage']:>9.1f}  {r['auto_acc']:>9.2f}  "
              f"{r['referral']:>9.1f}  "
              f"{r['missed']:>4}/{r['n_errors']:<3}  "
              f"{r['caught']:>4}/{r['n_errors']:<3}")
