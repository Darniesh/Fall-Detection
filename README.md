# 🏥 AI-Powered Patient Activity Monitoring & Fall Detection System

A complete, modular deep-learning pipeline for detecting human activities
(Walking, Sitting, Lying, Falling) from video, with high-accuracy fall alerts.

---

## 📁 Project Structure

```
fall_detection_system/
│
├── data_loader.py       # NTU RGB+D (.skeleton) & UR Fall (PNG) dataset loaders
├── preprocessing.py     # Motion-based frame filtering, augmentation, windowing
├── pose_extraction.py   # MediaPipe Pose wrapper – extracts 33 body keypoints
├── model.py             # DSTE model (Spatial Encoder + GRU + MG-FD + Classifier)
├── train_ntu.py         # Stage 1: train on NTU RGB+D skeleton dataset
├── train_ur.py          # Stage 2: fine-tune on UR Fall Detection dataset
├── test_video.py        # Run inference on any uploaded video file
├── visualization.py     # Skeleton overlay, timeline, confidence plots, reports
├── utils.py             # Shared utilities (seed, metrics, early stopping, logger)
├── demo_synthetic.py    # ⭐ Full demo WITHOUT real datasets
│
├── requirements.txt
├── README.md
│
├── data/                # Put your datasets here
│   ├── ntu_skeletons/   # *.skeleton files from NTU RGB+D
│   └── ur_fall/         # fall-01-cam0-rgb/ … adl-01-cam0-rgb/ …
│
├── models/              # Saved checkpoints
└── outputs/             # Output videos, plots, reports
```

---

## 🚀 Quick Start (No Real Dataset Needed)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the synthetic demo – trains model + generates all outputs
python demo_synthetic.py
```

Output files appear in `outputs/demo/`:
- `training_curves.png` – loss & accuracy over epochs
- `confusion_matrix.png` – per-class prediction matrix
- `activity_timeline.png` – activity vs time bar chart
- `confidence_plot.png` – confidence curves per class
- `report.txt` – text summary with fall events

---

## 📦 Full Pipeline with Real Datasets

### Step 1 – Install Requirements

```bash
pip install -r requirements.txt
```

### Step 2 – Prepare Data

**NTU RGB+D Dataset**
```
data/ntu_skeletons/
    S001C001P001R001A005.skeleton   ← walking
    S001C001P001R001A010.skeleton   ← fall
    ...
```

**UR Fall Detection Dataset**
```
data/ur_fall/
    fall-01-cam0-rgb/
        frame-000001.png
        frame-000002.png
        ...
    adl-01-cam0-rgb/
        frame-000001.png
        ...
```

### Step 3 – Stage 1: Train on NTU RGB+D

```bash
python train_ntu.py \
    --data_dir  data/ntu_skeletons \
    --save_dir  models \
    --epochs    50 \
    --batch_size 32 \
    --lr        1e-3
```

Outputs:
- `models/dste_ntu_best.pth` – best checkpoint
- `models/dste_ntu.pth` – final checkpoint
- `models/ntu_training_curves.png`

### Step 4 – Stage 2: Fine-tune on UR Fall

```bash
python train_ur.py \
    --data_dir   data/ur_fall \
    --pretrained models/dste_ntu_best.pth \
    --save_dir   models \
    --epochs     30 \
    --fall_weight 5.0
```

Outputs:
- `models/dste_ur_best.pth` – best fall-detection model
- `models/ur_training_curves.png`
- `models/ur_confusion_matrix.png`

### Step 5 – Test on a Video

```bash
python test_video.py \
    --video          path/to/patient_video.mp4 \
    --model          models/dste_ur_best.pth \
    --output         outputs \
    --fall_threshold 0.60
```

Outputs:
- `outputs/patient_video_annotated.mp4` – skeleton + label overlay
- `outputs/activity_timeline.png`
- `outputs/confidence_plot.png`
- `outputs/report.txt`

Console log example:
```
  [ 00:05]   Walking       93.2%
  [ 00:12]   Sitting       87.5%
  [ 00:21]   Falling       91.0%  🚨  FALL DETECTED
  [ 00:25]   Lying         88.3%
```

---

## 🧠 Model Architecture (DSTE)

```
Input: (Batch, T=60, J=33, C=3)
        ↓
 Spatial Encoder
  - Linear projection per joint (3 → 128)
  - Multi-head self-attention over joints
  - Feed-forward network
  - AdaptiveAvgPool over joints
        ↓ (B, T, 128)
 Temporal Encoder
  - Bidirectional GRU (2 layers)
  - Temporal attention pooling
        ↓ (B, 256)
 MG-FD Decorrelation Layer
  - BatchNorm + GELU
  - Linear projection
  - Covariance decorrelation loss (training)
        ↓ (B, 128)
 Classifier
  - Linear → ReLU → Dropout → Linear
  - Softmax over 4 classes
        ↓
Output: Walking | Sitting | Lying | Falling
```

---

## 📊 Evaluation Metrics

| Metric | Description |
|---|---|
| Accuracy | Overall correct predictions |
| Precision | TP / (TP + FP) per class |
| Recall | TP / (TP + FN) per class |
| F1-Score | Harmonic mean of precision & recall |
| **Sensitivity** | **Recall for FALL class – most critical** |
| Specificity | TN / (TN + FP) for FALL |

---

## ⚙️ Key Configuration Options

| Argument | Default | Description |
|---|---|---|
| `--fall_threshold` | 0.60 | Min confidence to trigger fall alert |
| `--fall_weight` | 5.0 | Extra loss weight for FALL class |
| `--window_size` | 60 | Frames per inference window |
| `--stride` | 15 | Overlap between windows |
| `--motion_thresh` | 4.0 | Frame diff threshold (lower = more sensitive) |
| `--freeze_backbone` | off | Train only classifier head during fine-tune |

---

## 🔧 Troubleshooting

**MediaPipe not detecting person:**
- Ensure video is well-lit and person is clearly visible
- Try `--model_complexity 2` in PoseExtractor for better accuracy

**Too many false positives:**
- Raise `--fall_threshold` to 0.70–0.80
- Lower `--motion_thresh` to avoid missing subtle falls

**Out of memory:**
- Reduce `--batch_size` to 8 or 16
- Use `--model_complexity 0` for MediaPipe (faster, lighter)

**No .skeleton files found:**
- Ensure filenames match NTU format: `S001C001P001R001A005.skeleton`
- Add your action codes to `NTU_LABEL_MAP` in `data_loader.py`

---

## 📋 Dataset Citations

- **NTU RGB+D**: Shahroudy et al., "NTU RGB+D: A Large Scale Dataset for 3D Human Activity Analysis", CVPR 2016
- **UR Fall Detection**: Kwolek & Kepski, "Human fall detection on embedded platform using depth maps and wireless accelerometer", CMPB 2014
