"""
Grad-CAM engine and localization quality metrics.

Grad-CAM targets the CBAM-refined L4 feature map (F̃4) for MS-CATNet,
as described in Section 3.8 (Eq. 23-24).

Metrics:
  - Pointing Game Accuracy
  - Energy Concentration
  - IoU with annotation mask
  - Saliency Entropy
"""

from typing import Optional
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# -------------------------------------------------------------------------
# Grad-CAM
# -------------------------------------------------------------------------

class GradCAM:
    """Gradient-weighted Class Activation Mapping (Selvaraju et al., 2017).
    
    Usage:
        gc = GradCAM(model, model.msfp.cbam_l4)
        cam = gc.generate(image_tensor, class_idx=predicted_class)
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model       = model
        self.gradients   = None
        self.activations = None
        target_layer.register_forward_hook(self._save_act)
        target_layer.register_full_backward_hook(self._save_grad)

    def _save_act(self, m, inp, out):
        self.activations = out.detach()

    def _save_grad(self, m, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def generate(
        self,
        x: torch.Tensor,
        class_idx: Optional[int] = None,
    ) -> np.ndarray:
        """Generate a normalised CAM heatmap (values in [0, 1]).
        
        Args:
            x         : input tensor (1, C, H, W) on the correct device.
            class_idx : target class; uses argmax if None.
        Returns:
            numpy array of shape (H', W') — spatial size of target layer.
        """
        self.model.eval()
        x = x.to(device)
        out    = self.model(x)
        logits = out[0] if isinstance(out, (tuple, list)) else out

        if class_idx is None:
            class_idx = logits.argmax(dim=1).item()

        self.model.zero_grad()
        logits[0, class_idx].backward()

        # Global average pool gradients  (Eq. 23)
        pooled = self.gradients.mean(dim=[2, 3], keepdim=True)
        # Weighted sum of activation maps (Eq. 24)
        cam    = (pooled * self.activations).sum(dim=1).squeeze()
        cam    = F.relu(cam)

        # Normalise to [0, 1]
        mn, mx = cam.min(), cam.max()
        if mx - mn > 1e-8:
            cam = (cam - mn) / (mx - mn)
        else:
            cam = torch.zeros_like(cam)

        return cam.cpu().numpy()


# -------------------------------------------------------------------------
# Ground-truth mask (proxy annotation)
# -------------------------------------------------------------------------

def get_gt_mask(H: int, W: int, margin: float = 0.25) -> np.ndarray:
    """Simple centre-crop proxy for ground-truth tumour region."""
    mask = np.zeros((H, W), dtype=np.float32)
    mask[
        int(H * margin): int(H * (1 - margin)),
        int(W * margin): int(W * (1 - margin)),
    ] = 1.0
    return mask


# -------------------------------------------------------------------------
# Localization metrics
# -------------------------------------------------------------------------

def pointing_game(cam: np.ndarray, gt: np.ndarray) -> float:
    """1 if peak activation falls inside the ground-truth mask."""
    peak = np.unravel_index(cam.argmax(), cam.shape)
    return float(gt[peak] > 0)


def energy_concentration(cam: np.ndarray, gt: np.ndarray) -> float:
    """Fraction of total activation energy inside the GT mask."""
    return float((cam * gt).sum() / (cam.sum() + 1e-8))


def iou_with_annotation(
    cam: np.ndarray,
    gt: np.ndarray,
    thr: float = 0.5,
) -> float:
    """Binary IoU between thresholded CAM and GT mask."""
    pred  = (cam >= thr).astype(np.float32)
    inter = (pred * gt).sum()
    union = np.clip(pred + gt, 0, 1).sum()
    return float(inter / (union + 1e-8))


def saliency_entropy(cam: np.ndarray) -> float:
    """Shannon entropy of the normalised saliency distribution."""
    flat = cam.flatten().astype(np.float64)
    flat = flat / (flat.sum() + 1e-8)
    return float(-(flat * np.log(flat + 1e-10)).sum())


# -------------------------------------------------------------------------
# Full evaluation loop
# -------------------------------------------------------------------------

def evaluate_gradcam(
    model: nn.Module,
    gradcam: GradCAM,
    val_loader: DataLoader,
    model_name: str,
    class_names: list,
    cam_size: int = 7,
    n_samples: Optional[int] = None,
) -> dict:
    """Compute Grad-CAM localization metrics over the validation set."""
    model.eval()
    gt = get_gt_mask(cam_size, cam_size)
    pg_l, ec_l, iou_l, ent_l = [], [], [], []
    per_class = {
        c: {"pg": [], "ec": [], "iou": [], "ent": []}
        for c in class_names
    }
    count = 0

    for imgs, labels in val_loader:
        if n_samples and count >= n_samples:
            break
        img   = imgs[0:1].to(device)
        label = labels[0].item()

        try:
            cam = gradcam.generate(img, class_idx=label)
        except Exception as e:
            print(f"  [WARN] {model_name} sample {count}: {e}")
            count += 1
            continue

        if cam.shape != (cam_size, cam_size):
            cam = cv2.resize(
                cam.astype(np.float32), (cam_size, cam_size),
                interpolation=cv2.INTER_LINEAR
            )
        if cam.max() > 1e-8:
            cam = cam / cam.max()

        pg  = pointing_game(cam, gt)
        ec  = energy_concentration(cam, gt)
        iou = iou_with_annotation(cam, gt)
        ent = saliency_entropy(cam)

        pg_l.append(pg); ec_l.append(ec)
        iou_l.append(iou); ent_l.append(ent)

        cls = class_names[label]
        per_class[cls]["pg"].append(pg)
        per_class[cls]["ec"].append(ec)
        per_class[cls]["iou"].append(iou)
        per_class[cls]["ent"].append(ent)
        count += 1

    print(f"  {model_name}: {count} samples evaluated")
    return {
        "model": model_name,
        "n":     count,
        "pg":    np.mean(pg_l),
        "ec":    np.mean(ec_l),
        "iou":   np.mean(iou_l),
        "ent":   np.mean(ent_l),
        "per_class": {
            cls: {k: np.mean(v) if v else 0.0 for k, v in m.items()}
            for cls, m in per_class.items()
        },
    }
