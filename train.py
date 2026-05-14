#!/usr/bin/env python3
"""
Main training script for MS-CATNet.

Usage:
    python train.py --data_dir data/DS1 --num_classes 3
    python train.py --config configs/ds2_config.yaml
    python train.py --data_dir data/DS3 --num_classes 4 --epochs 50
"""

import argparse
import os
from pathlib import Path

import torch
import yaml

from models import MSCATNet
from utils  import build_loaders, train_model, final_evaluation

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def parse_args():
    p = argparse.ArgumentParser(description="Train MS-CATNet")
    p.add_argument("--config",      type=str, default=None,
                   help="Path to YAML config (overrides other args)")
    p.add_argument("--data_dir",    type=str, default="data/DS1")
    p.add_argument("--num_classes", type=int, default=3)
    p.add_argument("--epochs",      type=int, default=50)
    p.add_argument("--patience",    type=int, default=10)
    p.add_argument("--batch_size",  type=int, default=16)
    p.add_argument("--lr",          type=float, default=1e-4)
    p.add_argument("--embed_dim",   type=int,   default=512)
    p.add_argument("--mc_samples",  type=int,   default=10)
    p.add_argument("--dropout_p",   type=float, default=0.3)
    p.add_argument("--save_dir",    type=str,   default="checkpoints")
    p.add_argument("--ckpt_name",   type=str,   default="best_mscatnet.pth")
    return p.parse_args()


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def main():
    args = parse_args()

    # Optionally load YAML config
    cfg = {}
    if args.config:
        cfg = load_config(args.config)

    # Resolve final values (YAML takes precedence)
    data_dir    = cfg.get("data", {}).get("data_dir",    args.data_dir)
    num_classes = cfg.get("model",{}).get("num_classes", args.num_classes)
    epochs      = cfg.get("training",{}).get("epochs",   args.epochs)
    patience    = cfg.get("training",{}).get("patience", args.patience)
    batch_size  = cfg.get("data",{}).get("batch_size",   args.batch_size)
    embed_dim   = cfg.get("model",{}).get("embed_dim",   args.embed_dim)
    mc_samples  = cfg.get("model",{}).get("mc_samples",  args.mc_samples)
    dropout_p   = cfg.get("model",{}).get("dropout_p",   args.dropout_p)
    save_dir    = cfg.get("checkpoint",{}).get("save_dir", args.save_dir)
    ckpt_name   = cfg.get("checkpoint",{}).get("name",     args.ckpt_name)

    os.makedirs(save_dir, exist_ok=True)
    ckpt_path = str(Path(save_dir) / ckpt_name)

    print(f"Device      : {device}")
    print(f"Data dir    : {data_dir}")
    print(f"Num classes : {num_classes}")
    print(f"Checkpoint  : {ckpt_path}")

    # Build data loaders
    train_loader, val_loader, test_loader, class_names = build_loaders(
        data_dir, batch_size=batch_size
    )

    # Build model
    model = MSCATNet(
        num_classes=num_classes,
        embed_dim=embed_dim,
        mc_samples=mc_samples,
        dropout_p=dropout_p,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Parameters  : {n_params:.2f} M")

    # Train
    history, best_val_acc = train_model(
        model, "MS-CATNet",
        train_loader, val_loader,
        ckpt_path=ckpt_path,
        num_epochs=epochs,
        patience=patience,
    )

    # Reload best checkpoint and evaluate on test set
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    print("\n" + "="*65)
    print("  Final Test Evaluation")
    print("="*65)
    final_evaluation(model, test_loader, class_names, model_name="MS-CATNet")


if __name__ == "__main__":
    main()
