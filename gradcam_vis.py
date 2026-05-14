#!/usr/bin/env python3
"""
Grad-CAM visualization and localization metric comparison across all 4 models.

Usage:
    python gradcam_vis.py --data_dir data/DS1 \
        --ckpt_mscatnet checkpoints/best_mscatnet_ds1.pth \
        --ckpt_convbi   checkpoints/best_convbifusenet_ds1.pth \
        --ckpt_triple   checkpoints/best_triple_ds1.pth \
        --ckpt_vit      checkpoints/best_vit_ds1.pth \
        --num_classes 3
"""

import argparse
import csv
import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import cv2

from models import MSCATNet, ConvBiFuseNet, TripleCNNEnsemble, ViTCrossAttn
from utils  import build_loaders, GradCAM, evaluate_gradcam

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG_SIZE = 224


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir",       required=True)
    p.add_argument("--ckpt_mscatnet",  required=True)
    p.add_argument("--ckpt_convbi",    required=True)
    p.add_argument("--ckpt_triple",    required=True)
    p.add_argument("--ckpt_vit",       required=True)
    p.add_argument("--num_classes",    type=int, default=3)
    p.add_argument("--n_samples",      type=int, default=None)
    p.add_argument("--out_dir",        type=str, default="outputs")
    return p.parse_args()


def load_model(ModelClass, num_classes, ckpt_path):
    m = ModelClass(num_classes=num_classes).to(device)
    m.load_state_dict(torch.load(ckpt_path, map_location=device))
    m.eval()
    return m


def build_gradcam_configs(args, class_names):
    nc = args.num_classes
    mscatnet = load_model(MSCATNet,          nc, args.ckpt_mscatnet)
    convbi   = load_model(ConvBiFuseNet,     nc, args.ckpt_convbi)
    triple   = load_model(TripleCNNEnsemble, nc, args.ckpt_triple)
    vit_ca   = load_model(ViTCrossAttn,      nc, args.ckpt_vit)

    return [
        ("MS-CATNet (Ours)",    mscatnet, GradCAM(mscatnet, mscatnet.msfp.cbam_l4),    7),
        ("ConvBiFuseNet",       convbi,   GradCAM(convbi,   convbi.cbam_out),           7),
        ("Triple-CNN Ensemble", triple,   GradCAM(triple,   triple.rn_layer4[-1].conv3), 7),
        ("ViT + Cross-Attn",    vit_ca,   GradCAM(vit_ca,   vit_ca.proj[0]),            7),
    ]


def get_one_sample_per_class(loader, num_classes):
    samples = {}
    for imgs, labels in loader:
        lbl = labels[0].item()
        if lbl not in samples:
            samples[lbl] = imgs[0:1]
        if len(samples) == num_classes:
            break
    return samples


def visualize_gradcam_grid(configs, class_names, loader, save_path):
    samples   = get_one_sample_per_class(loader, len(class_names))
    n_models  = len(configs)
    n_classes = len(class_names)
    mean = np.array([0.485, 0.456, 0.406])
    std  = np.array([0.229, 0.224, 0.225])

    fig = plt.figure(figsize=(4.5 * n_models, 4 * n_classes))
    fig.suptitle("Grad-CAM Activation Maps: Model Comparison",
                 fontsize=15, fontweight="bold", y=1.01)
    gs = gridspec.GridSpec(n_classes, n_models, hspace=0.3, wspace=0.1)

    for cls_idx, cls_name in enumerate(class_names):
        if cls_idx not in samples:
            continue
        img_t = samples[cls_idx]

        for m_idx, (mname, model, gradcam, cam_size) in enumerate(configs):
            try:
                cam = gradcam.generate(img_t.to(device), class_idx=cls_idx)
            except Exception as e:
                print(f"  [WARN] {mname}/{cls_name}: {e}")
                continue

            cam_up = cv2.resize(cam.astype(np.float32), (IMG_SIZE, IMG_SIZE),
                                interpolation=cv2.INTER_LINEAR)
            if cam_up.max() > 1e-8:
                cam_up = cam_up / cam_up.max()

            img_np  = img_t[0].cpu().numpy().transpose(1, 2, 0)
            img_np  = np.clip(img_np * std + mean, 0, 1)
            hm      = np.float32(plt.get_cmap("jet")(cam_up)[:, :, :3])
            overlay = np.clip(0.5 * img_np + 0.5 * hm, 0, 1)

            ax       = fig.add_subplot(gs[cls_idx, m_idx])
            combined = np.concatenate([img_np, overlay], axis=1)
            ax.imshow(combined)
            ax.set_title(f"{mname}\n{cls_name}", fontsize=8, fontweight="bold", pad=3)
            ax.axis("off")
            ax.axvline(x=IMG_SIZE - 0.5, color="white",
                       linewidth=1.0, linestyle="--", alpha=0.7)

    sm   = plt.cm.ScalarMappable(cmap="jet", norm=plt.Normalize(0, 1))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=fig.axes, fraction=0.012, pad=0.02)
    cbar.set_label("Activation Intensity", fontsize=9)
    cbar.set_ticks([0, 0.5, 1.0])
    cbar.set_ticklabels(["Low", "Mid", "High"])

    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_metrics_bar(results, save_path):
    model_names = [r["model"] for r in results]
    metrics     = ["pg", "ec", "iou", "ent"]
    labels      = ["Pointing Game ↑", "Energy Concentration ↑",
                   "IoU w/ Annotation ↑", "Saliency Entropy ↓"]
    colors      = ["#2ECC71", "#3498DB", "#9B59B6", "#E74C3C"]

    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    fig.suptitle("Grad-CAM Localization Quality Metrics", fontsize=13, fontweight="bold")

    for ax, metric, label, color in zip(axes, metrics, labels, colors):
        vals = [r[metric] for r in results]
        bars = ax.bar(model_names, vals, color=color, alpha=0.85,
                      edgecolor="white", linewidth=0.8)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{val:.3f}", ha="center", va="bottom",
                    fontsize=9, fontweight="bold")
        ax.set_title(label, fontsize=10, fontweight="bold")
        ax.set_ylim(0, max(vals) * 1.2 + 0.05)
        ax.set_xticklabels(model_names, rotation=22, ha="right", fontsize=8)
        ax.grid(axis="y", alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def save_metrics_csv(results, path):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Model", "N", "PointingGame", "EnergyConc", "IoU", "SaliencyEntropy"])
        for r in results:
            writer.writerow([r["model"], r["n"],
                             f"{r['pg']:.4f}", f"{r['ec']:.4f}",
                             f"{r['iou']:.4f}", f"{r['ent']:.4f}"])
    print(f"  Saved: {path}")


def main():
    args = parse_args()
    import os; os.makedirs(args.out_dir, exist_ok=True)

    _, val_loader, _, class_names = build_loaders(args.data_dir, batch_size=1)
    configs = build_gradcam_configs(args, class_names)

    print("\n  Computing Grad-CAM localization metrics...")
    all_results = []
    for mname, model, gradcam, cam_size in configs:
        print(f"  Evaluating: {mname}")
        res = evaluate_gradcam(model, gradcam, val_loader, mname,
                               class_names, cam_size, args.n_samples)
        all_results.append(res)

    # Summary table
    print(f"\n{'='*78}")
    print(f"  {'Model':<25} {'Point.Game↑':>12} {'EnergyConc↑':>12} {'IoU↑':>8} {'Entropy↓':>10}")
    print("-"*78)
    for r in all_results:
        print(f"  {r['model']:<25} {r['pg']:>12.4f} {r['ec']:>12.4f} "
              f"{r['iou']:>8.4f} {r['ent']:>10.4f}")
    print("="*78)

    # Visualizations
    visualize_gradcam_grid(
        configs, class_names, val_loader,
        save_path=f"{args.out_dir}/gradcam_comparison.png"
    )
    plot_metrics_bar(all_results, save_path=f"{args.out_dir}/gradcam_metrics_bar.png")
    save_metrics_csv(all_results, f"{args.out_dir}/gradcam_metrics.csv")


if __name__ == "__main__":
    main()
