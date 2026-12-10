# 🌿 Plant Pathology Diagnosis — YOLO26 + Dynamic Attention (DSCA)

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLO-111F68)](https://docs.ultralytics.com/)
[![Gradio](https://img.shields.io/badge/Gradio-Web%20App-FF7C00?logo=gradio&logoColor=white)](https://www.gradio.app/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An end-to-end **Computer Vision & Explainable AI (XAI)** system for classifying **38 plant leaf disease and healthy classes** using a custom **Dynamic Spatial-Coordinate Attention (DSCA)** module integrated into lightweight YOLO26 backbones (`YOLO26n + DSCA` and `YOLO26u + DSCA`).

Designed for both **edge/mobile deployment** (down to **1.22 MB** and **5,201+ img/s** on CUDA) and **transparent field diagnostics** with live **Grad-CAM** lesion localization and **6-condition weather/noise stress testing** via a Gradio web app and CLI tool.

---

## ✨ Key Highlights

- **Custom Attention Architecture (`DynamicAttention` / DSCA):** Combines directional coordinate pooling (`AdaptiveAvgPool2d` along height & width with a shared 1x1 bottleneck) and a 3x3 spatial gate at **Layer 9** to isolate leaf lesions while suppressing background bias.
- **99.84% Accuracy with Fewer Parameters:** `Lightweight (YOLO26n + DSCA)` matches the 99.84% Top-1 accuracy of the C2PSA baseline (`5,459` test images) while reducing parameters by **14.1%** (`1.36M` vs `1.58M`) and improving Macro F1 (`0.99736`) and 20% few-shot accuracy (`99.03%`).
- **Ultra-Lightweight Edge Variant:** `Ultra-Lightweight (YOLO26u + DSCA)` cuts parameters by **64.75%** (`556.8K` params, `1.22 MB` weights, `0.24 GFLOPs`) while maintaining **99.56%** Top-1 accuracy and **5,201.9 img/s** CUDA throughput.
- **Explainable AI (Grad-CAM Layer 9):** Real-time heatmap overlay and lesion active-area ratio (`CAM > 0.5`) to verify model focus on diseased leaf regions.
- **Live Field Robustness Stress-Test:** Automatically evaluates prediction stability under simulated real-world perturbations: bright sunlight (`+0.3`), overcast shadow (`-0.3`), morning fog/low contrast (`x0.5`), smartphone sensor noise (`Gaussian s=0.05`), and drone motion blur (`Gaussian k=9`).
- **Multi-Model Side-by-Side Comparison:** One-click Gradio interface comparing **Baseline (C2PSA)**, **Lightweight (YOLO26n + DSCA)**, and **Ultra-Lightweight (YOLO26u + DSCA)** on the same leaf image.

---

## 🖥️ Interactive Web App Showcase

Built with **Gradio Blocks**, the web app lets users upload a leaf image (or capture via webcam / try built-in samples) to run 1-click diagnosis, inspect Layer 9 Grad-CAM lesion localization, stress-test against 6 weather/sensor conditions, and benchmark all 3 models side-by-side:

| Diagnosis & Grad-CAM Interface | Field Robustness & 3-Model Comparison |
| :---: | :---: |
| ![Web App Diagnosis & Metrics](assets/webapp_diagnosis.png) | ![Web App Robustness & Model Comparison](assets/webapp_tables.png) |

---

## 🏗️ Architecture Overview

The **DSCA (`DynamicAttention`)** block replaces standard heavy attention at Layer 9 of the backbone:

1. **Directional Coordinate Pooling:** Pools features independently along horizontal `(H, 1)` and vertical `(1, W)` axes to preserve spatial coordinate structure.
2. **Shared Bottleneck Transform:** Concatenates pooled descriptors through `Conv1x1 -> BatchNorm -> SiLU`, then splits and projects them back to channel dimension `C` via `conv_h` and `conv_w` + Sigmoid gating.
3. **Spatial Gate Refinement:** Applies a `Conv3x3 -> BatchNorm -> Sigmoid` spatial mask on the coordinate-reweighted feature map.

<p align="center">
  <img src="yolo26_dynamic_attention_results/outputs/diagram_dcsa_dynamic_attention.png" alt="DSCA Dynamic Attention Architecture" width="85%"/>
</p>

<p align="center">
  <img src="yolo26_dynamic_attention_results/outputs/diagram_yolo26_architecture.png" alt="YOLO26 + DSCA Overall Architecture" width="85%"/>
</p>

---

## 📊 Experimental Results (5,459 Test Images, 38 Classes)

### 1. Clean Evaluation & Efficiency Benchmark

| Model | Top-1 Acc (%) | Macro F1 | Parameters | Param Delta | GFLOPs | Weight Size | CUDA Latency (b=1) | CPU Latency (b=1) | CUDA Throughput | Few-Shot 20% Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (C2PSA)** | 99.835% | 0.99729 | 1,579,782 | 0.0% | 0.399 | 3.28 MB | 5.25 ms | 11.68 ms | 4,047.7 img/s | 98.956% |
| **Lightweight (YOLO26n + DSCA)** | **99.835%** | **0.99736** | 1,357,000 | **-14.10%** | 0.376 | 2.82 MB | 4.66 ms | 11.22 ms | 4,192.6 img/s | **99.029%** |
| **Ultra-Lightweight (YOLO26u + DSCA)** | 99.560% | 0.99322 | **556,848** | **-64.75%** | **0.240** | **1.22 MB** | **4.44 ms** | **10.42 ms** | **5,201.9 img/s** | 95.604% |

### 2. Environmental & Sensor Robustness Accuracy (%)

| Model | Clean | Noise `s=0.05` | Noise `s=0.10` | Dark `-0.3` | Bright `+0.3` | Contrast `x0.5` | Blur `k=9` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (C2PSA)** | 99.835% | 93.277% | 56.934% | **95.695%** | 99.231% | 99.524% | **83.642%** |
| **Lightweight (YOLO26n + DSCA)** | **99.835%** | **94.688%** | **59.938%** | 95.549% | **99.341%** | **99.560%** | 80.234% |
| **Ultra-Lightweight (YOLO26u + DSCA)** | 99.560% | 94.651% | 18.795% | 85.089% | 96.410% | 97.985% | 80.692% |

---

## 🔍 Visual Showcase: Grad-CAM & Diagnostics

| Grad-CAM Multi-Model Comparison | Live CLI Demo Output |
| :---: | :---: |
| ![Grad-CAM Comparison](yolo26_dynamic_attention_results/outputs/gradcam_comparison.png) | ![Live Demo Result](hasil_demo_terbaru.png) |

| Robustness Comparison | Training Curves |
| :---: | :---: |
| ![Robustness Comparison](yolo26_dynamic_attention_results/outputs/robustness_comparison.png) | ![Training Curves](yolo26_dynamic_attention_results/outputs/training_curves_comparison.png) |

---

## 🚀 Quickstart

### 1. Clone & Install Dependencies

```bash
git clone https://github.com/KyuraNyx/plant-pathology-yolo26-dsca.git
cd plant-pathology-yolo26-dsca
pip install -r requirements.txt
```

### 2. Launch the Interactive Gradio Web App

```bash
python app.py
```

Optional flags:
- `--port 7860` — specify local server port (default: `7860`)
- `--share` — generate a temporary public Gradio share link

Then open `http://127.0.0.1:7860` in your browser. You can upload your own leaf photo, use your webcam, or test directly with the built-in sample images (`daun 1.jpeg`, `daun 2.jpeg`).

### 3. Run the CLI Direct Inference Demo

```bash
# Default Lightweight (YOLO26n + DSCA)
python demo_uji_langsung.py "daun 1.jpeg"

# Ultra-Lightweight (YOLO26u + DSCA)
python demo_uji_langsung.py "daun 2.jpeg" ultra
```

The CLI prints Top-1 & Top-3 predictions, latency, the 6-condition field stress-test table, Grad-CAM active area ratio, and saves the visual overlay to `hasil_demo_terbaru.png`.

---

## 📁 Project Structure

```text
.
├── app.py                               # Gradio web application for diagnosis & 3-model comparison
├── demo_uji_langsung.py                 # CLI tool for single-image inference, stress-test & Grad-CAM
├── dsca_core.py                         # Shared DSCA module, preprocessing, Grad-CAM & stress-test utilities
├── yolo26_dynamic_attention.ipynb       # Full training, evaluation, Grad-CAM & 20% few-shot notebook
├── requirements.txt                     # Python dependencies
├── daun 1.jpeg / daun 2.jpeg            # Sample leaf images for quick testing
├── hasil_demo_terbaru.png               # Sample CLI Grad-CAM output image
├── assets/                              # Gradio web app UI screenshots for README showcase
└── yolo26_dynamic_attention_results/
    ├── outputs/
    │   ├── weights/                     # Trained PyTorch weights (Baseline, Lightweight, Ultra-Lightweight)
    │   ├── master_summary.md / .csv     # Consolidated benchmark & robustness metrics
    │   └── *.png / *.csv                # Architecture diagrams, confusion matrices, Grad-CAM & F1 reports
    └── runs/                            # Training logs, hyperparameters & validation curves
```

---

## 🛠️ Tech Stack

- **Deep Learning & Vision:** PyTorch, Torchvision, Ultralytics YOLO
- **Explainability & Visualization:** Custom Hook-based Grad-CAM, Matplotlib, Pillow
- **Web Interface & Data:** Gradio Blocks, NumPy, Pandas

---

## 👤 Author & Credits

- **Author:** Hayqal ([KyuraNyx](https://github.com/KyuraNyx)) — Computer Vision Project (Kelompok 14), Faculty of Computer Science, Universitas Brawijaya (FILKOM UB).
- **License:** Released under the [MIT License](LICENSE).
