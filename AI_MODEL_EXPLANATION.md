# Street Cleanliness AI Model: Architecture & Implementation

This document provides a detailed technical explanation of the AI model architecture, training protocols, preprocessing scripts, and runtime inference pipeline used in the **Street Cleanliness & Smart Bin System**.

---

## 1. High-Level Pipeline Architecture

The system utilizes a **dual-pass hybrid inference pipeline** designed to balance high-accuracy litter segmentation with contextual scene understanding (identifying people, animals, and vehicles). It combines a remote cloud-based service (Roboflow) with a local edge-device model (YOLOv8) to achieve robustness.

### System Dataflow

```mermaid
graph TD
    A[Camera Input / Uploaded Image] --> B[Dual-Pass Inference]
    
    subgraph Dual-Pass Pipeline [FastAPI Backend: app.py]
        B --> C[Pass 1: Roboflow Cloud Workflow]
        B --> D[Pass 2: Local YOLOv8m Model]
        
        C -->|Segmented Trash Coordinates| E[Trash Normalizer & Filter]
        D -->|General Detections: Person/Vehicle/Animal| F[Context Aggregator]
        D -->|Specific Trash Assist: Bottle/Cup/Glass| E
        
        E --> G[Visual Field Prior & Area Filtering]
        G --> H[Class-Agnostic NMS Merging]
    end
    
    F --> I[Crowd Density Metric]
    H --> J[Surrounding Waste Metric & Cleanliness Score]
    
    I & J --> K[Smart Bin API Payload Formatter]
    K --> L[Parallel Forwarding to Smart Bin Cloud]
```

---

## 2. Dual-Pass Inference Pipeline

The core execution of the AI pipeline resides inside the `run_inference_on_image` function in [backend/app.py](file:///d:/Study/Colege%20project/backend/app.py#L236-L368).

### Pass 1: Fine-Grained Litter Detection (Roboflow Workflow)
- **Engine**: Roboflow Inference API.
- **Workflow**: `general-segmentation-api-6` under workspace `electronics-hgmnz`.
- **Target**: Class `"trash"` ([backend/app.py:L272-278](file:///d:/Study/Colege%20project/backend/app.py#L272-L278)).
- **Normalization**: Labels are mapped to standard trash subcategories via `normalize_trash_label` ([backend/app.py:L90-108](file:///d:/Study/Colege%20project/backend/app.py#L90-L108)):
  | Original/Raw Token | Normalized Label | Display Label (Frontend) |
  | :--- | :--- | :--- |
  | `plastic` | `trash_plastic` | `trash_plastic` |
  | `metal` | `trash_metal` | `trash_metal` |
  | `paper` | `trash_paper` | `trash_paper` |
  | `glass` | `trash_glass` | `trash_glass` |
  | `organic` | `trash_organic` | `trash_organic` |
  | `trash` / Others | `trash_other` | `trash` |

### Pass 2: Local Context & Object Detection (YOLOv8m)
- **Model File**: [backend/yolov8m.pt](file:///d:/Study/Colege%20project/backend/yolov8m.pt) (YOLOv8 Medium weights).
- **Inference Parameter**: Configured with a default threshold of `0.30` ([backend/app.py:L72](file:///d:/Study/Colege%20project/backend/app.py#L72)).
- **Core Functionality**:
  1. **Scene Context Extraction**:
     - Class `person` $\rightarrow$ mapped to `"person"` (crowd counts).
     - Classes `dog`, `cat`, `bird`, etc. $\rightarrow$ mapped to `"animal"`.
     - Classes `car`, `truck`, `bus`, `motorcycle`, `bicycle` $\rightarrow$ mapped to `"vehicle"` ([backend/app.py:L111-120](file:///d:/Study/Colege%20project/backend/app.py#L111-L120)).
  2. **Trash Assist Fallback**:
     - Some standard COCO classes represent common trash items. The local model intercepts these and converts them to feed the trash aggregator ([backend/app.py:L122-129](file:///d:/Study/Colege%20project/backend/app.py#L122-L129)):
       - `bottle` / `cup` $\rightarrow$ `trash_plastic`
       - `wine glass` $\rightarrow$ `trash_glass`
     - These assist detections are down-weighted by a factor of **0.90** (`confidence * 0.90` in [backend/app.py:L342](file:///d:/Study/Colege%20project/backend/app.py#L342)) to prioritize Roboflow's custom trash classifier.

---

## 3. False Positive Suppression Engine

Litter detection models trained on street imagery frequently encounter false positives when applied to building facades, windows, doors, and fences (misinterpreting brick details or shadows as trash). To combat this, `backend/app.py` implements a heuristic-based safety checker: `suppress_trash_false_positive` ([backend/app.py:L131-178](file:///d:/Study/Colege%20project/backend/app.py#L131-L178)).

### Filtering Criteria
1. **Size Boundary Filter**:
   $$\text{Area Ratio} = \frac{\text{Width} \times \text{Height}}{\text{Image Area}}$$
   - If $\text{Area Ratio} > 0.35$ ([backend/app.py:L148](file:///d:/Study/Colege%20project/backend/app.py#L148)), the detection is immediately discarded (litter is rarely massive relative to the frame).
2. **Aspect Ratio Filter**:
   - Aspect ratio is computed as $\max(\frac{W}{H}, \frac{H}{W})$.
   - If aspect ratio $> 8.0$ and area ratio $> 0.015$ ([backend/app.py:L150](file:///d:/Study/Colege%20project/backend/app.py#L150)), it is suppressed (removes long horizontal/vertical lines from cracks, fences, or wires).
3. **Visual Field Prior (Lower-Field Ground Prior)**:
   - In outdoor environments, litter exists on the ground, while facades and structures populate the upper region of the camera lens. The engine defines a dynamic vertical cutoff using coordinates normalized relative to the image height $H$:
     - **Strict Top Cutoff**: If $\text{Bottom Ratio} (y_2/H) < 0.32$ and $\text{Area Ratio} > 0.003$, it is filtered ([backend/app.py:L156](file:///d:/Study/Colege%20project/backend/app.py#L156)).
     - **Confidence Ground Override**: Objects in the middle heights (center ratio $< 0.40$) are only kept if confidence is exceptionally high ($\ge 0.80$) ([backend/app.py:L158](file:///d:/Study/Colege%20project/backend/app.py#L158)).
4. **Semantic Class Priors**:
   - Generic trash labels (`trash_other`) represent the highest false positive risk (e.g. wall textures). Consequently, they are subjected to strict rules:
     - Area limit: $\text{Area Ratio} \le 0.12$ ([backend/app.py:L165](file:///d:/Study/Colege%20project/backend/app.py#L165)).
     - High confidence check: For center ratios $< 0.45$, confidence must be $\ge 0.65$ ([backend/app.py:L171](file:///d:/Study/Colege%20project/backend/app.py#L171)).

---

## 4. Non-Maximum Suppression (NMS) Merging

Because both Pass 1 (Roboflow Workflow) and Pass 2 (YOLOv8 General Assist) can return boxes representing the same physical object, the system runs a custom **Class-Agnostic Non-Maximum Suppression** function: `nms_by_label` ([backend/app.py:L199-214](file:///d:/Study/Colege%20project/backend/app.py#L199-L214)).

- **Configuration**: Overlap threshold is set to `0.55` IoU ([backend/app.py:L348](file:///d:/Study/Colege%20project/backend/app.py#L348)).
- **Mechanism**:
  - Sorts all candidate trash detections by confidence in descending order.
  - Sequentially selects the highest confidence box and discards any other box having an Intersection-over-Union (IoU) $\ge 0.55$ with the selected box.
  - Class-agnostic processing ensures a `bottle` (detected by local YOLO) and a `trash_plastic` (detected by Roboflow) merging together into a single bounding box rather than double-counting.

---

## 5. Mathematical Formulations & Metrics

### Cleanliness Index Calculation
The cleanliness score is calculated dynamically in [backend/app.py:L356-360](file:///d:/Study/Colege%20project/backend/app.py#L356-L360) and represents a value from `0` (worst) to `100` (immaculate cleanliness):

$$\text{Cleanliness Score} = \max(0, 100 - C_p - A_p)$$

Where:
* **Count Penalty ($C_p$)**:
  $$C_p = \min(55, N_{\text{trash}} \times 3)$$
  *(Each piece of trash subtracts 3 points, up to a maximum penalty of 55).*
* **Area Penalty ($A_p$)**:
  $$A_p = \min\left(45, \frac{\sum \text{Area}_{\text{trash}}}{\text{Image Area}} \times 220\right)$$
  *(The percentage of visual area covered by trash subtracts up to a maximum penalty of 45).*

### Smart Bin Payload Mapping
The qualitative levels requested by the Smart Bin system endpoints are determined in `build_api_metrics` ([backend/app.py:L374-422](file:///d:/Study/Colege%20project/backend/app.py#L374-L422)):

* **Crowd Density Level** (`/api/CrowdDensity`):
  $$\text{Density Level} = \begin{cases} \text{Low} & \text{if } N_{\text{people}} = 0 \\ \text{Medium} & \text{if } 1 \le N_{\text{people}} \le 4 \\ \text{High} & \text{if } N_{\text{people}} \ge 5 \end{cases}$$
* **Waste Level** (`/api/SurroundingWaste`):
  $$\text{Waste Level} = \begin{cases} \text{Low} & \text{if } \text{Cleanliness Score} \ge 70 \\ \text{Medium} & \text{if } 40 \le \text{Cleanliness Score} < 70 \\ \text{High} & \text{if } \text{Cleanliness Score} < 40 \end{cases}$$

---

## 6. Model Training & Data Curation Pipelines

The scripts inside [model/](file:///d:/Study/Colege%20project/model) define how custom YOLO models are compiled, fine-tuned, and verified.

### Backbone Freezing Strategy
To preserve general feature extractors (like edge and shape detection) learned during pre-training on larger datasets (like MS-COCO or street views), both [model/train.py](file:///d:/Study/Colege%20project/model/train.py#L159) and [model/finetune_nano.py](file:///d:/Study/Colege%20project/model/finetune_nano.py#L99) freeze the initial layers:

```python
freeze = 10  # Freezes YOLOv8 Backbone layers 0-9; trains Neck + Detection Head
```

This prevents **Catastrophic Forgetting (Model Collapse)** when adapting the model to smaller datasets.

### Hard Negative Injection (Wall & Facade Training)
A specialized dataset augmentation script ([model/prepare_wall_negatives.py](file:///d:/Study/Colege%20project/model/prepare_wall_negatives.py)) downloads architectural features (walls, facades, windows, houses) from **Open Images V7** via FiftyOne. 
- **Method**: The images are injected into the dataset splits (`train/images` and `val/images`), but their corresponding label files (`.txt`) are kept completely empty (0 bytes).
- **Result**: In YOLO training, images with empty label files are treated as negative backgrounds. The model's loss function penalizes false positive activations on architectural patterns, drastically reducing field deployment errors.

### Dataset Quality Inspector
Before initiating training, [model/verify_dataset_quality.py](file:///d:/Study/Colege%20project/model/verify_dataset_quality.py) runs an automated health check:
- Reads every image via OpenCV to detect and remove corrupted files ([model/verify_dataset_quality.py:L35](file:///d:/Study/Colege%20project/model/verify_dataset_quality.py#L35)).
- Validates the coordinate values (must be normalized coordinates $x, y, w, h \in [0, 1]$).
- Replaces missing label text files with empty text files to ensure correct background representation ([model/verify_dataset_quality.py:L57](file:///d:/Study/Colege%20project/model/verify_dataset_quality.py#L57)).

### Hardware Optimization (AMP Safe Mode)
In both training files, Automatic Mixed Precision (`amp`) is explicitly disabled:

```python
amp = False  # Required on Maxwell-era GPUs (e.g. Quadro M2200) to prevent CUDA illegal memory access crash
```

Additionally, NMS operation in legacy setups is patched to bypass GPU memory allocations where necessary via the CPU fallback wrapper `patch_nms` ([model/finetune_nano.py:L25-58](file:///d:/Study/Colege%20project/model/finetune_nano.py#L25-L58)).
