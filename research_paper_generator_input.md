# Research Paper Generation Kit — GMFRM-AreaNet (`T2 Mamba CLCD`)

> **How to use this file:**
> 1. **To generate a paper with an AI / paper-writing tool** (ChatGPT, Gemini, Claude, Overleaf AI, SciSpace, etc.): Copy **Section 1 (Ready-to-Use Prompt)** together with **Sections 2–6** (or upload this entire `.md` file).
> 2. **To compile directly in LaTeX / Overleaf**: You already have [`research_paper.tex`](file:///c:/Users/YAKEEN/T2%20Mamba%20CLCD/research_paper.tex) in this folder (Elsevier `elsarticle` format). Check **Section 7** before submitting, as there are important differences between `research_paper.tex` and the local validation outputs.

---

## 1. Ready-to-Use Prompt (Copy & Paste)

```text
Write a complete, publication-grade research paper (specify target format: IEEE Conference two-column LaTeX / Elsevier elsarticle / Springer LNCS / College Minor Project Report) based strictly on the project specification, architecture, equations, experimental results, and figures provided below.

Requirements:
1. Title: "GMFRM-AreaNet: Global-Local Multiscale Feature Refinement Mamba Network for Remote Sensing Change Detection and Physical Area Quantification"
2. Keep all reported numbers, parameter counts, training hyperparameters, and evaluation metrics strictly faithful to the provided verified data (do NOT invent results or citations).
3. Clearly distinguish between:
   - The 60-epoch training/validation checkpoint results (Peak Val F1 = 99.40%, Peak Val IoU = 98.81% at Epoch 59), and
   - The standalone local 8-scene and 5-scene validation evaluations on raw IGN HRSCD tiles, including honest discussion of false-positive over-prediction and threshold/morphological sensitivity.
4. Reference the exact figures and tables listed in Section 6 using proper figure captions and LaTeX/Markdown cross-references.
5. Structure: Abstract, Keywords, 1. Introduction, 2. Related Work, 3. Proposed Methodology (Encoder, GLCSB, MCSRB, Adaptive Loss, Physical Area & Transition Quantification, Tiled Inference & Morphological Post-Processing), 4. Experimental Setup & Results, 5. Discussion & Limitations, 6. Conclusion, References.
```

---

## 2. Project Identity & Existing Files

- **Project Title:** GMFRM-AreaNet: Global-Local Multiscale Feature Refinement Mamba Network for Remote Sensing Change Detection and Physical Area Quantification
- **Base Reference Manuscript:** `review_GMFRMNet.pdf` (Jia et al., *GMFRMNet: A Global-Local Multiscale Feature Refinement Mamba Network for Cropland Change Detection*, *Advances in Space Research* draft `AISR-D-26-01631`)
- **Existing LaTeX Manuscript:** `research_paper.tex` (Elsevier `elsarticle` class, `5p, times, twocolumn`)
- **Implementation Notebooks:**
  - `GMFRMNet_Colab_Training_Pipeline.ipynb` & `GMFRMNet_Colab_Training_Pipeline_full_backup.ipynb` (Colab training, patch extraction, adaptive loss, step-6 PR/ROC/threshold evaluation)
  - `Model_Validation_and_Inference.ipynb` (standalone validation, checkpoint inspection, confusion matrix, ROC/PR curves, physical area & 6-class transition matrix, 6-panel scene dashboards)
  - `Custom_Validation_and_Inference_Pipeline.ipynb` (Hanning-blended sliding-window tiled inference, multi-strategy thresholding comparison, morphological cleanup, `evaluate_custom_pair(...)`)
- **Checkpoints:**
  - `best_gmfrmnet.pth` (`201,053,503` bytes; best validation weights)
  - `checkpoint_latest.pth` (`603,137,616` bytes; 60-epoch training checkpoint + `history`)

---

## 3. Exact Implemented Architecture (`GMFRMNet`)

Verified directly from `Model_Validation_and_Inference.ipynb` and `Custom_Validation_and_Inference_Pipeline.ipynb`:

- **Input:** Bi-temporal RGB image pair $I^{T_1}, I^{T_2} \in \mathbb{R}^{B \times 3 \times 256 \times 256}$ (normalized with ImageNet mean $[0.485, 0.456, 0.406]$ and std $[0.229, 0.224, 0.225]$).
- **Total Parameters (`best_gmfrmnet.pth`):** `50,229,965` (`50.23 M`), all trainable.
- **Channel Pyramid (`dims`):** `[64, 128, 256, 512]` at spatial scales `1/4`, `1/8`, `1/16`, `1/32` (`64×64`, `32×32`, `16×16`, `8×8` for `256×256` input).

### 3.1 Weight-Shared Siamese Visual Mamba Encoder (`VMambaEncoder`)
1. **Patch Embedding (`patch_embed`):** Two stride-2 `3×3` `Conv2d` + `BatchNorm2d` + `ReLU` layers reducing `3 -> 32 -> 64` channels (`H/4 × W/4`).
2. **4 Hierarchical Stages (`stage1`–`stage4`):** Each stage uses a `VSSBlock` separated by stride-2 `3×3` downsampling convolutions (`down1`–`down3`).
3. **`VSSBlock`:** Pre-norm (`BatchNorm2d`) -> `SelectiveScan2D` + residual -> Pre-norm (`BatchNorm2d`) -> 2-layer `1×1` Conv MLP with `GELU` (`C -> 2C -> C`) + residual.
4. **`SelectiveScan2D` (`d_state=16`):**
   - `1×1` input projection + `3×3` depthwise conv.
   - Flattens feature map along **4 spatial scan directions** ($d \in \{1, 2, 3, 4\}$: row-major, flipped row-major, column-major, flipped column-major).
   - Computes gated state representation `h = sigmoid(B_proj(s)) * sigmoid(A[d].mean(dim=0))` and projects via `V_proj`, reverses the 4 spatial orientations, averages them, applies `1×1` `proj_out`, and adds residual.

### 3.2 Global-Local Context State-Space Block (`GLCSB`)
Applied at all 4 encoder scales (`F1`–`F4`), taking concatenated bi-temporal features $D = [f^{T_1}_n, f^{T_2}_n] \in \mathbb{R}^{B \times 2C \times H_n \times W_n}$:
- **Global Relational Path:** Projects $D$ via $1\times1$ convs (`phi_q`, `phi_k`, `phi_v`) into $Q, K, V$; computes scaled dot-product spatial attention $\text{Softmax}(QK^\top / \sqrt{d_k}) V$ and adds a $1\times1$ residual projection `proj_d(D)`.
- **Local Enhancement Path:** Passes $D$ through `SelectiveScan2D(2C)` followed by `3×3` `Conv2d` and `ReLU`.
- **Fusion:** Concatenates $[F_{\text{Global}}, F_{\text{Local}}]$ and compresses via $1\times1$ `Conv2d` back to $C$ channels.

### 3.3 Multiscale Channel-Spatial Refinement Block (`MCSRB`) & Decoder
- **4 Parallel Multiscale Convolutions:** $1\times1$, $3\times3$, $5\times5$, and $7\times7$ `Conv2d` branches concatenated into $J \in \mathbb{R}^{B \times 4C \times H \times W}$.
- **Channel Attention (`J_C`):** Global Average Pooling -> `1×1` Conv (`4C -> C`) -> `ReLU` -> `1×1` Conv (`C -> 4C`) -> `Sigmoid`, multiplied element-wise with $J$.
- **Spatial Attention (`J_S`):** Channel-wise `MaxPool` + `Mean` concatenated (`2` channels) -> `1×1` Conv (`2 -> 1`) -> `Sigmoid`, multiplied element-wise with $J$.
- **Residual Fusion:** `Conv1x1(J + J_C + J_S)` -> `BatchNorm2d` -> `ReLU`.
- **Progressive Decoder:** Bilinear `2×` upsampling + skip concatenation with GLCSB features (`F3`, `F2`, `F1`) + `1×1` channel projections (`proj3`, `proj2`, `proj1`) + `MCSRB` stages.
- **Prediction Head (`pred_head`):** Bilinear `4×` upsampling -> `3×3` Conv (`64 -> 32`) + `BatchNorm2d` + `ReLU` -> `1×1` Conv (`32 -> 1`) producing binary change logits.

### 3.4 Adaptive Weighted Loss Function (Training Notebook)
- Combines Binary Cross-Entropy with Logits ($L_{\text{BCE}}$) and soft Dice loss ($L_{\text{Dice}}$, $\epsilon = 10^{-5}$):
  $$L_{\text{Total}} = \alpha L_{\text{BCE}} + \beta L_{\text{Dice}}, \quad \alpha = \frac{L_{\text{BCE}}}{L_{\text{BCE}} + L_{\text{Dice}} + \epsilon}, \quad \beta = \frac{L_{\text{Dice}}}{L_{\text{BCE}} + L_{\text{Dice}} + \epsilon}$$

### 3.5 Physical Area Quantification, Post-Processing & Tiled Inference
- **GSD Conversion:** French IGN HRSCD orthophotos have $\text{GSD} = 0.5\text{ m}$ ($A_{\text{pixel}} = 0.25\text{ m}^2$).
  - Area in $\text{m}^2 = N_{\text{changed}} \times 0.25$
  - Area in $\text{ha} = \text{Area}_{\text{m}^2} / 10{,}000$
  - Area in $\text{km}^2 = \text{Area}_{\text{m}^2} / 1{,}000{,}000$
- **Multiclass Land-Cover Transition Matrix (`6×6` in ha):** Cross-tabulates predicted changed pixels (`pred == 1`) against 2006 ($T_1$) and 2012 ($T_2$) HRSCD land-cover labels across 6 classes:
  - `0`: No Data / Other
  - `1`: Artificial Surfaces (Urban)
  - `2`: Agricultural Areas (Cropland)
  - `3`: Forests & Semi-Natural
  - `4`: Wetlands
  - `5`: Water Bodies
- **Tiled Inference (`Custom_Validation_and_Inference_Pipeline.ipynb`):** Sliding-window `256×256` inference (default `stride=128`) blended with a 2D Hanning window (floored at `0.05`) for arbitrary-size GeoTIFFs.
- **Morphological Filtering:** `3×3` rectangular `cv2.MORPH_OPEN` followed by connected-component filtering (`MIN_PARCEL_AREA_PX = 20`).

---

## 4. Dataset & Training Configuration

- **Dataset:** French IGN High-Resolution Semantic Change Detection (HRSCD) benchmark (`images_2006.zip`, `images_2012.zip`, `labels_change.zip`, `labels_land_cover_2006.zip`, `labels_land_cover_2012.zip`; `10,000 × 10,000` pixel tiles at `0.5 m` GSD).
- **Curated Patch Dataset (per `research_paper.tex`):** `10,000` paired `256×256` patches from `291` matched tile sets, split `8,500` training (`85%`) / `1,500` validation (`15%`).
- **Training Hyperparameters (from `research_paper.tex` & `Model_Validation_and_Inference.ipynb`):**
  - Environment: PyTorch on NVIDIA T4 GPU (16 GB VRAM, Google Colab) with AMP FP16 and Google Drive checkpointing (`checkpoint_latest.pth`)
  - Optimizer: Adam, initial LR $\eta = 1 \times 10^{-4}$, weight decay $\lambda = 5 \times 10^{-3}$
  - Scheduler: Cosine Annealing to $\eta_{\min} = 1 \times 10^{-6}$
  - Batch size: `16`
  - Epochs trained in `checkpoint_latest.pth`: `60`

---

## 5. Verified Experimental Results (Observed in Project Outputs)

### 5.1 Training & Validation Checkpoint History (`checkpoint_latest.pth`, 60 Epochs)
- **Peak Validation F1-Score:** `99.40%` (Epoch 59; observed in `training_validation_history.png` and `checkpoint_latest.pth` scorecard)
- **Peak Validation IoU:** `98.81%` (Epoch 59; observed in `training_validation_history.png`)

### 5.2 Standalone 8-Scene Validation (`Model_Validation_and_Inference.ipynb`, `τ = 0.50`)
Evaluated on 8 authentic `256×256` crops (`524,288` total pixels = `13.11 ha`) from HRSCD tiles `0420-6900` (5 change scenes) and `0415-6890` (3 unchanged baseline scenes):

| Metric (`evaluation_metrics_report.csv`) | Scope / Class | Value |
|---|---|---|
| Overall Accuracy (OA) | Global | `36.25%` (`0.3625`) |
| Precision (Changed) | Class 1 | `9.49%` (`0.0949`) |
| Recall / Sensitivity (Changed) | Class 1 | `50.52%` (`0.5052`) |
| F1-Score / Dice (Changed) | Class 1 | `15.98%` (`0.1598`) |
| IoU (Changed) | Class 1 | `8.68%` (`0.0868`) |
| Specificity / TNR | Class 0 | `34.31%` (`0.3431`) |
| Precision (Unchanged) | Class 0 | `83.57%` (`0.8357`) |
| F1-Score (Unchanged) | Class 0 | `48.65%` (`0.4865`) |
| IoU (Unchanged) | Class 0 | `32.14%` (`0.3214`) |
| Macro Average F1 | Macro | `32.31%` (`0.3231`) |
| Macro Average IoU (mIoU) | Macro | `20.41%` (`0.2041`) |
| Matthews Correlation Coeff (MCC) | Global | `-10.26%` (`-0.1026`) |
| PR-AUC (`roc_pr_threshold_curves.png`) | Global | `0.2480` |
| ROC-AUC (`roc_pr_threshold_curves.png`) | Global | `0.3988` |

**Confusion Matrix (`confusion_matrix.csv`):**
- `TN = 158,298`, `FP = 303,086`, `FN = 31,123`, `TP = 31,781`

**Physical Ground Area Quantification (`physical_area_quantification.csv`):**
- Total Evaluated Ground Area: `13.11 ha`
- Ground Truth (IGN): `62,904` px (`15,726.00 m²` / `1.573 ha` / `0.0157 km²`)
- GMFRMNet Prediction: `334,867` px (`83,716.75 m²` / `8.372 ha` / `0.0837 km²`)

**Observed Multiclass Transitions (`landcover_transition_matrix.csv`, tile `0420-6900` 5 scenes, in ha):**
- `Agricultural Areas (Cropland)` -> `Agricultural Areas (Cropland)` (predicted changed pixels): `3.851 ha`
- `Agricultural Areas (Cropland)` -> `Artificial Surfaces (Urban)`: `0.795 ha`
- `Artificial Surfaces (Urban)` -> `Artificial Surfaces (Urban)`: `0.641 ha`

### 5.3 Multi-Strategy Thresholding Comparison (`Custom_Validation_and_Inference_Pipeline.ipynb`, 5 Changed Scenes on `0420-6900`)
From `custom_validation_results/reports/strategy_comparison_report.csv`:

| Strategy | Changed Pixels | Est. Area (ha) | OA | Precision | Recall | F1-Score | IoU |
|---|---|---|---|---|---|---|---|
| 1. Baseline ($\tau = 0.50$, Raw) | 211,453 | 5.286 ha | 35.67% | 15.03% | 50.52% | 23.17% | 13.10% |
| 2. Optimal Threshold ($\tau^* = 0.10$) | 223,375 | 5.584 ha | 33.14% | 15.04% | 53.42% | 23.47% | 13.30% |
| 3. Otsu Adaptive Auto-Threshold | 211,174 | 5.279 ha | 35.73% | 15.03% | 50.45% | 23.16% | 13.09% |
| 4. Optimal $\tau^*$ (`0.10`) + Morph Cleanup | 222,678 | 5.567 ha | 33.27% | 15.03% | 53.19% | 23.43% | 13.27% |
| Ground Truth (IGN Reference) | 62,904 | 1.573 ha | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |

---

## 6. Available High-DPI Figures in the Workspace

Include these existing figures directly in LaTeX (`\includegraphics`) or Word/Markdown:

1. `output_results/figures/training_validation_history.png` — 3-panel training/validation adaptive loss, Val F1 (`99.40%` at Epoch 59), and Val IoU (`98.81%` at Epoch 59).
2. `output_results/figures/confusion_matrix_heatmap.png` — Raw pixel counts and row-normalized confusion matrix across the 8 validation scenes.
3. `output_results/figures/roc_pr_threshold_curves.png` — PR curve (`AUC = 0.2480`), ROC curve (`AUC = 0.3988`), and threshold sensitivity ($\tau \in [0.05, 0.95]$).
4. `output_results/figures/landcover_transition_heatmap.png` — `6×6` IGN land-cover transition matrix in hectares.
5. `output_results/predictions/inference_scene_1_0420-6900_5632_8960.png` through `inference_scene_4_0420-6900_4352_8192.png` — 6-panel visual inspection dashboards (`T1`, `T2`, Ground Truth, Probability Heatmap, TP/FP/FN/TN Error Map, T2 Overlay).
6. `custom_validation_results/figures/strategy_comparison_chart.png` — Bar chart comparing Precision, Recall, F1, and IoU across thresholding & morphological strategies.
7. `custom_validation_results/predictions/interactive_custom_inference_demo.png` — Custom-pair inference visualization.

---

## 7. Important Checks Before Finalizing the Paper

When reviewing or updating [`research_paper.tex`](file:///c:/Users/YAKEEN/T2%20Mamba%20CLCD/research_paper.tex), verify these four items:
1. **Author & Affiliation Placeholders:** `research_paper.tex` currently has `Author One`, `Author Two`, `Author Three` and placeholder city/institution fields (`lines 22-37`). Replace them with your real author details.
2. **Parameter Count Mismatch:** `research_paper.tex` Table 1 reports `26.15 M` params / `30.46 G` FLOPs (matching the reference paper `review_GMFRMNet.pdf`), whereas the trained local checkpoint `best_gmfrmnet.pth` actually contains `50,229,965` (`50.23 M`) parameters.
3. **Checkpoint vs. Raw Tile Evaluation Gap:** `checkpoint_latest.pth` achieved `99.40%` Val F1 / `98.81%` Val IoU on its Colab validation split, whereas offline inference on the 8 raw HRSCD crops (`Model_Validation_and_Inference.ipynb`) yielded `15.98%` F1 / `8.68%` IoU due to heavy false-positive over-prediction (`FP = 303,086`, `8.372 ha` predicted vs `1.573 ha` ground truth). If writing an honest engineering/minor-project paper, discuss this domain/distribution shift (e.g., balanced training patch subsampling vs. sparse real-world tiles, or radiometric mismatch) as a key finding and future work.
4. **Missing Figure File in `research_paper.tex`:** Line 77 has a commented-out `% \includegraphics[width=0.92\linewidth]{figures/architecture.pdf}` that does not exist in the workspace; replace or supplement it with the generated figures in `output_results/figures/` and `output_results/predictions/`.
