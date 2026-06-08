# 🛡️ AI-Based Hygiene & Safety Monitoring System

<div align="center">

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-00BFFF?logo=ultralytics)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30%2B-FF4B4B?logo=streamlit&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

**A real-time computer vision system for kitchen hygiene and food safety inspection using YOLOv8.**

[Features](#features) · [Demo](#demo) · [Setup](#setup) · [Model](#model--training) · [Results](#results) · [Team](#team)

</div>

---

## Overview

This project implements an **AI-powered hygiene and safety monitoring system** for kitchen environments. It uses a custom-trained **YOLOv8s** model to simultaneously detect:

- 🧤 **PPE Compliance** — gloves, hair caps, masks (proper and improper)
- 🐀 **Pest Detection** — cockroaches, flies, rats
- 🍎 **Food Freshness** — fresh vs. rotten fruits and vegetables
- 🦐 **Ingredient Presence** — shrimp and other food items

The system is deployed as an interactive **Streamlit web application** with tiled inference support for high-resolution images.

---

## Features

| Feature | Description |
|---------|-------------|
| 🎯 **30-Class Detection** | PPE, pests, and 20 food freshness categories |
| 🔲 **Tiled Inference** | Slice-and-merge strategy for large/high-res images |
| ⚡ **GPU / CPU Support** | Auto-detects CUDA; falls back to CPU seamlessly |
| 📊 **Confidence Tuning** | Real-time threshold slider in the sidebar |
| 📥 **Export Results** | Download annotated images with one click |
| 🖥️ **Streamlit UI** | Clean, interactive web interface |

---

## Demo

```
Upload Image → Tiled Inference (YOLOv8s) → Bounding Box Overlay → Download
```

> Run locally using the instructions below. No cloud deployment required.

---

## Project Structure

```
AI-Based Hygiene & Safety Monitoring System/
│
├── app.py                        # Streamlit web application (main entry point)
├── tiling_inference.py           # Tiled inference engine with NMS merging
├── data.yaml                     # Dataset configuration (30 classes)
│
├── runs/
│   └── detect/
│       └── kitchen_yolov8_optimized/
│           ├── weights/
│           │   └── best.pt       # ⚠️ Not tracked — download separately (see below)
│           ├── results.png       # Training loss & metric curves
│           ├── confusion_matrix.png
│           ├── BoxPR_curve.png
│           └── ...               # Validation batch visualisations
│
├── train_model.ipynb             # Model training notebook
├── merge_datasets.ipynb          # Dataset merging & preprocessing
├── ppe_dataset_download.ipynb    # Dataset download from Roboflow
│
├── requirements.txt
├── CONTRIBUTORS.md
├── LICENSE
└── .gitignore
```

---

## Setup

### Prerequisites

- Python 3.8 or higher
- CUDA-capable GPU *(optional but recommended — CPU inference is supported)*
- Git

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/AI-Based-Hygiene-Safety-Monitoring-System.git
cd "AI-Based-Hygiene-Safety-Monitoring-System"
```

### 2. Create and activate a virtual environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download model weights ⚠️

Model weights are **not included** in the repository due to file size. Place the trained weight file at:

```
runs/detect/kitchen_yolov8_optimized/weights/best.pt
```

> **Option A — Use your own trained weights:** Run `train_model.ipynb` to retrain (requires dataset).  
> **Option B — Download pre-trained weights:** *(Share a Google Drive / HuggingFace link here)*

### 5. (Optional) Set up the dataset for retraining

Place your dataset as follows (matching `data.yaml`):

```
dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```

You can use `ppe_dataset_download.ipynb` to fetch the PPE dataset from Roboflow, and `merge_datasets.ipynb` to merge multiple sources.

---

## Running the App

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

### Inference Settings (Sidebar)

| Setting | Default | Description |
|---------|---------|-------------|
| Tiled inference | ✅ On | Better for large/high-res images |
| Tile size | 768 px | Size of each tile |
| Tile overlap | 0.25 | Overlap fraction between tiles |
| Confidence threshold | 0.25 | Minimum detection confidence |

---

## Model & Training

### Architecture

| Parameter | Value |
|-----------|-------|
| Base model | YOLOv8s (pretrained on COCO) |
| Input size | 640 × 640 px |
| Number of classes | 30 |
| Optimizer | AdamW |
| Learning rate | 0.001 (cosine decay → 0.01) |
| Batch size | 8 |
| Epochs | 10 |
| Augmentations | Mosaic, RandAugment, HSV jitter, horizontal flip |
| Dropout | 0.1 |
| Hardware | NVIDIA GPU (CUDA) |

### Detection Classes

#### 🧤 PPE (Personal Protective Equipment)
`apron` · `gloves` · `haircap` · `mask` · `mask_improperly` · `no_apron` · `no_cap` · `no_gloves` · `no_mask`

#### 🐀 Pests
`cockroach` · `fly` · `rat` · `shrimp`

#### 🍎 Food Freshness
| Fresh | Rotten |
|-------|--------|
| fresh_apple | rotten_apple |
| fresh_banana | rotten_banana |
| fresh_bellpepper | rottenbellpepper |
| fresh_carrot | rotten_carrot |
| fresh_cucumber | rotten_cucumber |
| fresh_mango | rotten_mango |
| fresh_orange | rotten_orange |
| fresh_potato | rotten_potato |
| — | rotten_tomato |

---

## Results

Training metrics after **10 epochs** on the merged kitchen dataset:

| Metric | Value |
|--------|-------|
| **mAP@0.5** | **71.2%** |
| **mAP@0.5:0.95** | **47.1%** |
| Precision | 72.6% |
| Recall | 67.2% |

Training curves and validation visualisations are available in:
```
runs/detect/kitchen_yolov8_optimized/
```

---

## How It Works

```
┌─────────────────┐     ┌──────────────────────────────────────────┐
│  Input Image    │────▶│         Tiling Engine                    │
│  (any size)     │     │  • Slice into tile_size × tile_size tiles │
└─────────────────┘     │  • tile_overlap % overlap between tiles  │
                        └──────────────┬───────────────────────────┘
                                       │
                        ┌──────────────▼───────────────────────────┐
                        │         YOLOv8s Inference                │
                        │  • Per-tile object detection             │
                        │  • Offset coordinates back to full image │
                        └──────────────┬───────────────────────────┘
                                       │
                        ┌──────────────▼───────────────────────────┐
                        │     NMS Merging (torchvision.ops.nms)    │
                        │  • Per-class NMS, IoU threshold = 0.45   │
                        │  • Eliminate duplicate cross-tile detects│
                        └──────────────┬───────────────────────────┘
                                       │
                        ┌──────────────▼───────────────────────────┐
                        │     Annotated Output + Streamlit UI      │
                        │  • Bounding boxes drawn on PIL image     │
                        │  • Per-class count summary               │
                        │  • Download button                       │
                        └──────────────────────────────────────────┘
```

---

## Team

See [CONTRIBUTORS.md](CONTRIBUTORS.md) for full team details.

| Name | Roll No. |
|------|----------|
| A. Seetha Sriram | 23003 |
| G. Prudhvi | 23027 |
| J. Naga Teja | 23031 |
| P. Teja Swaroop Reddy | 23055 |

*Deep Learning — Semester 5 Project*

---

## License

This project is licensed under the [MIT License](LICENSE).
