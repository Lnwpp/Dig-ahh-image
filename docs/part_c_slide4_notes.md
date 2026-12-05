# Slide Part 4 Reference Notes — Deep Learning (M2 & M3)

## 1. ResNet18 Architecture & Tensor Shapes

Backbone: `torchvision.models.resnet18(weights=IMAGENET1K_V1)` with the final classification head replaced (`Linear(512, 5)`).

| Stage | Operation / Layers | Output Tensor Shape | Purpose |
| :--- | :--- | :--- | :--- |
| Input | Grayscale (1ch) → 3ch RGB + ImageNet Norm | `(B, 3, 224, 224)` | Standardized input compatible with ImageNet pretrained `conv1` |
| Stem | `conv1` (`7×7`, stride 2, pad 3) + BN + ReLU + `maxpool` (`3×3`, stride 2) | `(B, 64, 56, 56)` | Captures low-level edges, noise grains, blur gradients, and 8×8 JPEG edges |
| `layer1` | 2 × BasicBlock (64 ch, `3×3` conv + skip) | `(B, 64, 56, 56)` | Fine local texture & artifact patterns |
| `layer2` | 2 × BasicBlock (128 ch, stride 2 downsample) | `(B, 128, 28, 28)` | Mid-level spatial & frequency-like structures |
| `layer3` | 2 × BasicBlock (256 ch, stride 2 downsample) | `(B, 256, 14, 14)` | Regional anatomical + degradation interaction |
| `layer4` | 2 × BasicBlock (512 ch, stride 2 downsample) | `(B, 512, 7, 7)` | High-level semantic & global quality representation |
| Head | `AdaptiveAvgPool2d((1, 1))` → Flatten → `fc (512 → 5)` | `(B, 5)` | Maps pooled 512-D embedding to logits for `good, noise, blur, dark, jpeg` |

> Note: For **M3 test-time inference**, `FiveCrop(224)` produces `(B, 5, 3, 224, 224)`. Each crop passes through ResNet18 independently to produce 5 softmax probability vectors, which are averaged per image into the final `(B, 5)` probability vector.

---

## 2. Training Setup & Hyperparameters

- **Loss Function**: `CrossEntropyLoss` (dataset is balanced at 662 images per class)
- **Optimizer**: `Adam(lr=1e-4, weight_decay=1e-4)`
- **Epochs & Early Stopping**: `15 epochs` max, early stopping (`patience=5`) monitoring **Validation Macro-F1**; best checkpoint saved to Drive (`checkpoints/M2_best.pt`, `checkpoints/M3_best.pt`)
- **Batch Size**: `32`
- **Reproducibility**: `seed = 42` (`random`, `numpy`, `torch`, `cuda`, deterministic DataLoader)
- **Augmentation (Strict Policy)**: **Horizontal flip (`p=0.5`) and crop only**. Brightness/contrast/blur/noise augmentations are intentionally forbidden because they would corrupt the ground-truth quality labels.

---

## 3. Design Rationales (For Q&A and Slide Talking Points)

### Why Pretrained `IMAGENET1K_V1` + Full Fine-Tuning?
1. **Faster, more stable convergence**: Starting from ImageNet weights avoids overfitting on ~2,315 training images compared to training ResNet18 from scratch.
2. **Why fine-tune all layers (not freeze backbone)?**: Early layers (`conv1`, `layer1`) trained on natural photos must adapt to subtle pixel-level CXR degradations (high-frequency Gaussian noise, Gaussian blur, and 8×8 JPEG block boundaries). Using a conservative `lr=1e-4` adapts low-level filters without destroying deeper structural priors.

### Why Compare M2 (Resize 224) vs M3 (Crop 224)?
- **M2 (Global Resize 1024 → 224)**: Sees the entire lung field and global exposure at once, so it excels at global luminance issues (`dark`), but bilinear downsampling (~4.5×) smooths out high-frequency `noise`, slight `blur`, and `8×8` JPEG block boundaries.
- **M3 (RandomCrop 224 train / FiveCrop 224 test)**: Preserves native `1024px` pixel resolution so fine-grained artifacts remain intact.

### Why `FiveCrop(224)` Probability Averaging over Single `CenterCrop(224)`?
- A single `CenterCrop(224)` covers less than 5% of a `1024×1024` radiograph and may miss peripheral artifacts or fall solely on dense mediastinal structures.
- `FiveCrop(224)` evaluates 5 deterministic regions (4 corners + center) and averages softmax probabilities, reducing crop-location variance and capturing both central lung tissue and peripheral borders.
