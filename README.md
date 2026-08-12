# 🏙️ Street Cleanliness AI & Smart Bin Analytics Engine

[![CUDA Accelerated](https://img.shields.io/badge/CUDA-11.8%20%7C%2012.x-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-C%2B%2B%20%7C%20WebGPU-00599C?style=for-the-badge&logo=onnx&logoColor=white)](https://onnxruntime.ai/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Computer%20Vision-00FFFF?style=for-the-badge)](https://github.com/ultralytics/ultralytics)

An end-to-end, high-throughput **Computer Vision & Urban Cleanliness Analytics Platform**. Built with GPU-accelerated deep learning (PyTorch/CUDA), dual-pass hybrid inference, host-side heuristic false-positive suppression, and high-performance ONNX deployment pipelines.

---

## ⚡ High-Level System Architecture

```mermaid
graph TD
    A[Camera Input / Urban Frame] --> B[Dual-Pass Hybrid Inference Engine]
    
    subgraph GPU-Accelerated Backend [FastAPI: app.py]
        B --> C[Pass 1: Fine-Grained Segmentation Cloud Workflow]
        B --> D[Pass 2: CUDA Accelerated Local Model - YOLOv8]
        
        C -->|Segmented Bounding Coordinates| E[Trash Label Normalizer]
        D -->|Contextual Classes: People / Vehicles| F[Crowd & Traffic Density Profiler]
        D -->|Object Assist Detections| E
        
        E --> G[Spatial Visual Field Prior & Aspect Ratio Filter]
        G --> H[Class-Agnostic Non-Maximum Suppression]
    end
    
    F --> I[Crowd Density Metric]
    H --> J[Surrounding Waste Metric & Cleanliness Index]
    
    I & J --> K[Smart Bin Analytics Payload Formatter]
    K --> L[Edge / Cloud Synchronization Stream]
```

---

## 🎯 Key Technical Capabilities & Innovations

### 1. 🚀 GPU CUDA Kernels & Tensor Execution Mechanics
- **Device Stream & Synchronous Debugging**: Configured with `CUDA_LAUNCH_BLOCKING=1` environment hooks to track device memory allocations and ensure precise kernel exception tracing during training loops.
- **Hardware-Aware Memory Patching (`patch_nms`)**: Implements dynamic CPU/GPU tensor routing during Non-Maximum Suppression (NMS) routines. Prevents out-of-memory kernel traps on legacy CUDA compute architectures (e.g., Maxwell/Quadro hardware) by executing bounding box reduction on host memory and transferring result tensors back to GPU VRAM for down-stream processing.
- **Automatic Mixed Precision (AMP) Stability Control**: Custom precision configuration toggles between FP32 and FP16 compute graphs to maximize Tensor Core throughput while ensuring mathematical stability against underflow/overflow during backpropagation.
- **Cross-Platform Compilation (ONNX / WebGPU Target)**: Includes automated compilation passes that convert trained PyTorch checkpoints into optimized `.onnx` execution graphs. Enables zero-copy host-side integration for **C++ ONNX Runtime**, **TensorRT**, and **WebGPU/GLSL shader inference pipelines** on client dashboards.

### 2. 🧠 Transfer Learning & Layer Freezing Strategy
To preserve low-level spatial edge/texture feature extractors learned on large-scale datasets while adapting detection heads to localized urban waste materials:
$$\text{Freezed Layers} = \{0, 1, 2, \dots, 9\} \quad (\text{YOLOv8 Backbone})$$
- Freezes the first 10 backbone feature extraction layers.
- Trains only the Neck and Task-Specific Detection Heads (`lr0 = 0.0005`), completely eliminating **Catastrophic Forgetting** when fine-tuning on specialized dataset splits.

### 3. 🛡️ Heuristic Spatial False-Positive Suppression Engine
Urban computer vision models often trigger false positives on building facades, brick textures, wire fences, and windows. The backend features a real-time host-side post-processing filter (`suppress_trash_false_positive`):

$$\text{Area Ratio} = \frac{W \times H}{W_{\text{img}} \times H_{\text{img}}}$$

$$\text{Aspect Ratio} = \max\left(\frac{W}{H}, \frac{H}{W}\right)$$

* **Massive Object Suppression**: Rejects candidates with $\text{Area Ratio} > 0.35$.
* **Structural Artifact Suppression**: Discards detections with $\text{Aspect Ratio} > 8.0$ and $\text{Area Ratio} > 0.015$ (filtering powerlines, fences, and wall cracks).
* **Visual Field Ground Prior**: Enforces normalized vertical coordinate constraints ($y_2 / H_{\text{img}}$):
  - Strict Top-Region Cutoff: Discards detections in the upper sky/facade region ($y_2 / H_{\text{img}} < 0.32$).
  - Mid-Region Confidence Shield: Detections in mid-frame ($y_{\text{center}} < 0.40$) require high confidence ($\ge 0.80$).

### 4. 🧮 Mathematical Cleanliness Metrics
The cleanliness index computes a continuous score $S \in [0, 100]$:

$$S = \max\left(0, 100 - C_p - A_p\right)$$

Where:
* **Count Penalty ($C_p$)**:
  $$C_p = \min\left(55, N_{\text{trash}} \times 3\right)$$
* **Area Penalty ($A_p$)**:
  $$A_p = \min\left(45, \frac{\sum \text{Area}_{\text{trash}}}{\text{Image Area}} \times 220\right)$$

---

## 🛠️ Data Engineering & Hard Negative Mining

- **Zero-Byte Label Injection**: Uses FiftyOne to extract complex architectural features (building facades, doors, brick patterns) from **Open Images V7**. Injected into training splits with 0-byte label files, forcing the GPU loss function to penalize non-litter detections.
- **Dataset Health Inspector**: Automated validation script (`verify_dataset_quality.py`) verifies bounding box normalization ($x, y, w, h \in [0, 1]$), removes unreadable bitstreams via OpenCV, and balances class weights.

---

## 📁 Repository Structure

```
.
├── backend/
│   ├── app.py                   # FastAPI dual-pass inference & REST payload server
│   └── requirements.txt         # Server runtime dependencies
├── frontend/
│   └── index.html               # Web UI dashboard for real-time video/image analytics
├── model/
│   ├── train.py                 # PyTorch CUDA training & validation script
│   ├── finetune_nano.py         # Nano model fine-tuning with custom NMS GPU patch
│   ├── prepare_wall_negatives.py# Hard negative mining pipeline (Open Images V7)
│   ├── verify_dataset_quality.py# Automated dataset integrity validator
│   └── download_positives.py    # Class balance & positive sample downloader
├── AI_MODEL_EXPLANATION.md      # Detailed deep-dive architecture specification
├── deployment_checklist.md      # Production rollout documentation
├── run_full_pipeline.ps1        # PowerShell pipeline orchestration script
└── README.md                    # Project documentation
```

---

## 💻 Quick Start & Deployment

### 1. Prerequisites
* **Python**: 3.9+
* **NVIDIA GPU**: CUDA 11.8 or 12.x recommended
* **PyTorch**: Compiled with CUDA support (`torch.cuda.is_available() == True`)

### 2. Environment Setup

```bash
# Clone the repository
git clone https://github.com/Ahmed-El-Gendy/street-cleanliness-ai.git
cd street-cleanliness-ai

# Install backend dependencies
cd backend
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Launching the Backend Server

```bash
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

### 4. Running Model Training on GPU

```bash
python model/train.py --epochs 30 --batch 8 --device 0 --imgsz 768
```

---

## 📊 Export & Production Deployment

To export trained weights to ONNX format for accelerated C++ runtime / WebGPU browser execution:

```python
from ultralytics import YOLO

model = YOLO("path/to/best.pt")
model.export(format="onnx", dynamic=True, simplify=True)
```

---

## 📜 License
Distributed under the MIT License. See `LICENSE` for more information.
