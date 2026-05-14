#!/usr/bin/env python3
"""
Train all 4 models (MS-CATNet + 3 baselines) sequentially and compare.

Usage:
    python scripts/train_all.py --data_dir data/DS1 --num_classes 3
"""

import argparse
import os
import torch
import matplotlib.pyplot as plt

from models import MSCATNet, ConvBiFuseNet, TripleCNNEnsemble, ViTCrossAttn
from utils  import build_loaders, train_model, final_evaluation

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir",    required=True)
    p.add_argument("--num_classes", type=int, default=3)
    p.add_argument("--epochs",      type=int, default=50)
    p.add_argument("--patience",    type=int, default=10)
    p.add_argument("--save_dir",    type=str, default="checkpoints")
    p.add_argument("--out_dir",     type=str, default="outputs")
    return p.parse_args()


def plot_training_curves(histories, save_path):
    n = len(histories)
    fig, axes = plt.subplots(2, n, figsize=(5 * n, 8))
    fig.suptitle("Training Curves — All Models", fontsize=14, fontweight="bold")

    for i, (mname, hist) in enumerate(histories):
        ep = range(1, len(hist["train_loss"]) + 1)
        ax_loss = axes[0, i]
        ax_acc  = axes[1, i]

        ax_loss.plot(ep, hist["train_loss"], color="#E74C3C", lw=2, label="Train")
        ax_loss.plot(ep, hist["val_loss"],   color="#2ECC71", lw=2, label="Val")
        ax_loss.set_title(f"{mname}\nLoss", fontsize=9, fontweight="bold")
        ax_loss.set_xlabel("Epoch"); ax_loss.set_ylabel("Loss")
        ax_loss.legend(fontsize=8); ax_loss.grid(alpha=0.3)

        ax_acc.plot(ep, hist["train_acc"], color="#E74C3C", lw=2, label="Train")
        ax_acc.plot(ep, hist["val_acc"],   color="#2ECC71", lw=2, label="Val")
        ax_acc.set_title(f"{mname}\nAccuracy", fontsize=9, fontweight="bold")
        ax_acc.set_xlabel("Epoch"); ax_acc.set_ylabel("Accuracy (%)")
        ax_acc.legend(fontsize=8); ax_acc.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def main():
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.out_dir,  exist_ok=True)

    train_loader, val_loader, test_loader, class_names = build_loaders(
        args.data_dir, batch_size=16
    )
    nc = args.num_classes

    model_configs = [
        ("MS-CATNet (Ours)",    MSCATNet(num_classes=nc),          "best_mscatnet.pth"),
        ("ConvBiFuseNet",       ConvBiFuseNet(num_classes=nc),     "best_convbifusenet.pth"),
        ("Triple-CNN Ensemble", TripleCNNEnsemble(num_classes=nc), "best_triple_cnn.pth"),
        ("ViT + Cross-Attn",    ViTCrossAttn(num_classes=nc),      "best_vit_crossattn.pth"),
    ]

    all_histories    = []
    trained_models   = {}

    for mname, model, ckpt_file in model_configs:
        ckpt_path = os.path.join(args.save_dir, ckpt_file)
        hist, best_acc = train_model(
            model, mname, train_loader, val_loader,
            ckpt_path=ckpt_path,
            num_epochs=args.epochs,
            patience=args.patience,
        )
        all_histories.append((mname, hist))
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        trained_models[mname] = model

    # Training curves
    plot_training_curves(
        all_histories,
        save_path=os.path.join(args.out_dir, "all_training_curves.png")
    )

    # Final test evaluation
    print("\n" + "="*65)
    print("  Final Test Set Evaluation (best checkpoints)")
    print("="*65)
    for mname, _, _ in model_configs:
        model = trained_models[mname]
        final_evaluation(model, test_loader, class_names, model_name=mname)


if __name__ == "__main__":
    main()
