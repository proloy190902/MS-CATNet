#!/usr/bin/env python3
"""
Evaluation script: classification report + uncertainty quantification.

Usage:
    python evaluate.py --checkpoint checkpoints/best_mscatnet_ds1.pth \
                       --data_dir data/DS1 --num_classes 3
"""

import argparse
import torch

from models import MSCATNet
from utils  import build_loaders, final_evaluation
from utils.uncertainty import uncertainty_evaluation, selective_prediction, print_selective_table

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint",  required=True, type=str)
    p.add_argument("--data_dir",    required=True, type=str)
    p.add_argument("--num_classes", type=int, default=3)
    p.add_argument("--mc_samples",  type=int, default=10)
    p.add_argument("--batch_size",  type=int, default=16)
    return p.parse_args()


def main():
    args = parse_args()

    _, _, test_loader, class_names = build_loaders(
        args.data_dir, batch_size=args.batch_size
    )

    model = MSCATNet(num_classes=args.num_classes, mc_samples=args.mc_samples)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.to(device)

    print("\n" + "="*65)
    print("  Classification Report")
    print("="*65)
    final_evaluation(model, test_loader, class_names, model_name="MS-CATNet")

    print("\n" + "="*65)
    print("  Uncertainty Calibration (MC Dropout K=10)")
    print("="*65)
    unc = uncertainty_evaluation(model, test_loader, class_names, args.mc_samples)

    print(f"  Correctly classified  : {unc['n_correct']:>5}  |  Mean H = {unc['mean_H_correct']:.4f}")
    print(f"  Misclassified         : {unc['n_wrong']:>5}  |  Mean H = {unc['mean_H_wrong']:.4f}")
    sep = unc['mean_H_wrong'] / (unc['mean_H_correct'] + 1e-8)
    print(f"  Entropy separation    : ×{sep:.1f}")
    print(f"  ECE                   : {unc['ece']:.4f}")
    print(f"  Brier Score           : {unc['brier_score']:.4f}")

    print("\n" + "="*65)
    print("  Selective Prediction")
    print("="*65)
    sel = selective_prediction(
        unc["entropy"], unc["labels"], unc["preds"],
        thresholds=[0.05, 0.10, 0.20, 0.30]
    )
    print_selective_table(sel, dataset_name=args.data_dir)


if __name__ == "__main__":
    main()
