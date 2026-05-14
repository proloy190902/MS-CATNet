# MS-CATNet 🧠

**MS-CATNet: A Multi-Scale Cross-Attention Transformer Network for Accurate, Uncertainty-Aware, and Explainable Brain Tumor Classification from MRI**

> Proloy Kumar Mondal, Md Ariful Islam Mozumder, Hee Cheol Kim  
> Institute of Digital Anti-Aging Healthcare, Inje University, Republic of Korea  
> *Preprint submitted to Elsevier*

---

## 📌 Highlights

- 🔬 **Multi-Scale Feature Pyramid** — CBAM attention at ResNet-50 levels L2, L3, L4
- ⚖️ **Adaptive Scale Gating** — Learnable class-specific resolution preferences
- 🔄 **Bidirectional Cross-Attention Bridge** — Symmetric CNN ↔ ViT mutual refinement
- 🎲 **Monte Carlo Dropout Head** — Calibrated predictive uncertainty (×12–×15 entropy separation)
- 🗺️ **Grad-CAM Explainability** — Clinically plausible tumor boundary localization

---

## 📊 Results Summary

| Dataset | Macro F1 (%) | AUC    | Cohen κ |
|---------|-------------|--------|---------|
| DS-1    | 98.93       | 0.9984 | 0.9840  |
| DS-2    | 98.66       | 0.9978 | 0.9799  |
| DS-3    | 99.37       | 0.9993 | 0.9916  |

Uncertainty-guided selective prediction intercepts **up to 100%** of misclassifications at ~9–11% referral cost.

---

## 🏗️ Architecture

```
Input (224×224×3)
    │
    ▼
ResNet-50 Backbone
    ├── F2 (512×28×28)  ──CBAM──┐
    ├── F3 (1024×14×14) ──CBAM──┤──► Adaptive Scale Gating ──► F_fused (512×7×7)
    └── F4 (2048×7×7)   ──CBAM──┘
                                        │
                              Patch Embed (2×2)
                                        │
                                   ViT Block (MHSA)
                                        │
                        ┌───────────────┴──────────────┐
                    T_CNN tokens                   T_ViT tokens
                        │◄── Bidirectional Cross-Attn ──►│
                        └───────────────┬──────────────┘
                                  Concat + Linear
                                        │
                                  Avg Pool → z (512)
                                        │
                             MC Dropout Head (K=10)
                                        │
                              ŷ (class) + H(x) (entropy)
```

---

## 🚀 Quick Start

### Installation

```bash
git clone https://github.com/your-username/ms-catnet.git
cd ms-catnet
pip install -r requirements.txt
```

### Dataset Preparation

Download datasets and organize as:
```
data/
├── DS1/          # Bangladesh Brain Cancer MRI Dataset
│   ├── brain_glioma/
│   ├── brain_menin/
│   └── brain_tumor/
├── DS2/          # Figshare Brain Tumor Dataset
│   ├── glioma/
│   ├── meningioma/
│   └── pituitary/
└── DS3/          # Extended Brain Tumor MRI Dataset
    ├── glioma/
    ├── meningioma/
    ├── notumor/
    └── pituitary/
```

**Dataset Sources:**
- DS-1: [Kaggle — Brain Cancer MRI Dataset](https://www.kaggle.com/datasets/orvile/brain-cancer-mri-dataset)
- DS-2: [Kaggle — Figshare Brain Tumor](https://www.kaggle.com/datasets/rahimanshu/figshare-brain-tumor-classification)
- DS-3: [Mendeley Data](https://data.mendeley.com/datasets/w4sw3s9f59/1)

### Training

```bash
# Train MS-CATNet on DS-1
python train.py --dataset DS1 --data_dir data/DS1 --epochs 50 --batch_size 16

# Train with custom config
python train.py --config configs/ds2_config.yaml

# Train all 4 models (MS-CATNet + baselines)
python train_all.py --data_dir data/DS1
```

### Evaluation

```bash
# Evaluate with uncertainty quantification
python evaluate.py --checkpoint checkpoints/best_mscatnet_ds1.pth --data_dir data/DS1

# Run Grad-CAM visualization
python gradcam_vis.py --checkpoint checkpoints/best_mscatnet_ds1.pth --data_dir data/DS1

# Full comparison (all 4 models)
python compare_models.py --data_dir data/DS1
```

---

## 📁 Repository Structure

```
ms-catnet/
├── models/
│   ├── mscatnet.py          # Proposed MS-CATNet (full architecture)
│   ├── baselines.py         # ConvBiFuseNet, Triple-CNN, ViT+CrossAttn
│   └── blocks.py            # CBAM, SEBlock, ViTBlock, PatchEmbed, etc.
├── utils/
│   ├── dataset.py           # DataLoader, augmentation pipeline
│   ├── trainer.py           # Training loop, validation, early stopping
│   ├── gradcam.py           # Grad-CAM engine + localization metrics
│   └── uncertainty.py       # MC Dropout inference, entropy, selective prediction
├── configs/
│   ├── ds1_config.yaml
│   ├── ds2_config.yaml
│   └── ds3_config.yaml
├── scripts/
│   ├── train_all.py         # Train all 4 models sequentially
│   └── run_crossval.py      # 5-fold cross-validation
├── train.py                 # Main training entry point
├── evaluate.py              # Evaluation + uncertainty analysis
├── gradcam_vis.py           # Grad-CAM visualization script
├── compare_models.py        # Full model comparison pipeline
├── requirements.txt
└── README.md
```

---

## ⚙️ Configuration

Key hyperparameters (see `configs/`):

| Parameter        | Value              |
|------------------|--------------------|
| Image size       | 224 × 224          |
| Batch size       | 16                 |
| Optimizer        | AdamW              |
| Learning rate    | 1 × 10⁻⁴           |
| Weight decay     | 1 × 10⁻⁴           |
| Scheduler        | CosineAnnealingWR  |
| T₀ / T_mult      | 10 / 2             |
| Epochs           | 50                 |
| Early stopping   | patience = 10      |
| Label smoothing  | ε = 0.1            |
| MC Dropout K     | 10                 |
| Dropout rate     | p = 0.3            |
| Embed dim        | 512                |
| ViT heads        | 8                  |

---

## 📈 Uncertainty & Selective Prediction

MS-CATNet's MC Dropout head outputs both a class prediction and a predictive entropy score H(x):

```python
from models.mscatnet import MSCATNet

model = MSCATNet(num_classes=3)
model.load_state_dict(torch.load('checkpoints/best_mscatnet_ds1.pth'))
model.eval()

# Returns (mean_prediction, entropy)
pred, entropy = model(image)

# Defer to clinician if entropy > threshold
THRESHOLD = 0.05
if entropy > THRESHOLD:
    print(f"Uncertain prediction — refer to radiologist (H={entropy:.4f})")
else:
    print(f"Confident prediction: class {pred.argmax()}")
```

At τ = 0.05: **99.85% autonomous accuracy** with only ~10% referral rate.

---

## 🗺️ Grad-CAM Visualization

```python
from utils.gradcam import GradCAM

gradcam = GradCAM(model, model.msfp.cbam_l4)
cam = gradcam.generate(image, class_idx=predicted_class)
# cam is a 7×7 numpy array, upsampled to 224×224 for overlay
```

---

## 📐 Ablation Study (DS-1)

| Model Variant                          | ACC (%) | ΔACC   |
|----------------------------------------|---------|--------|
| M1: ResNet-50 + ViT (Concat)           | 96.32   | —      |
| M2: + Single-Scale CBAM (L4)           | 97.09   | +0.77  |
| M3: + Multi-Scale Pyramid (L2+L3+L4)  | 97.85   | +0.76  |
| M4: + Adaptive Scale Gating            | 98.16   | +0.31  |
| M5: + Unidirectional Cross-Attention   | 98.47   | +0.31  |
| M6: + Bidirectional Cross-Attn Bridge  | 98.78   | +0.31  |
| **MS-CATNet: + Uncertainty Head**      | **98.93** | **+0.15** |

---

## 🖥️ Computational Efficiency

| Method              | Params (M) | FLOPs (G) | FPS    | AUC    |
|---------------------|------------|-----------|--------|--------|
| ResNet-50           | 25.56      | 4.11      | 198.4  | 0.9871 |
| ViT-Base/16         | 86.57      | 17.58     | 87.6   | 0.9851 |
| CG-MAF              | 112.00     | 22.47     | 73.2   | 0.9999 |
| **MS-CATNet (K=10)**| **31.82**  | **14.28** | **53.4** | **0.9993** |
| MS-CATNet (K=1)     | 31.82      | 1.43      | 120.5  | 0.9993 |

---

## 📜 Citation

```bibtex
@article{mondal2025mscatnet,
  title     = {MS-CATNet: A Multi-Scale Cross-Attention Transformer Network for 
               Accurate, Uncertainty-Aware, and Explainable Brain Tumor 
               Classification from MRI},
  author    = {Mondal, Proloy Kumar and Mozumder, Md Ariful Islam and Kim, Hee Cheol},
  journal   = {Preprint submitted to Elsevier},
  year      = {2025},
  institution = {Institute of Digital Anti-Aging Healthcare, Inje University}
}
```

---

## 📄 License

This project is released under the MIT License. See [LICENSE](LICENSE) for details.

---

## 🙏 Acknowledgements

This research was funded by the National Science Foundation.  
ResNet-50 pretrained weights from [torchvision](https://pytorch.org/vision/stable/models.html).  
Datasets: [Kaggle Brain Cancer MRI](https://www.kaggle.com/datasets/orvile/brain-cancer-mri-dataset), [Figshare](https://www.kaggle.com/datasets/rahimanshu/figshare-brain-tumor-classification), [Mendeley DS-3](https://data.mendeley.com/datasets/w4sw3s9f59/1).
