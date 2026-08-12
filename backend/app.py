from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import asyncio
import numpy as np
from PIL import Image, ImageDraw
from ultralytics import YOLO
import io
import os
from collections import defaultdict
from pathlib import Path
from inference_sdk import InferenceHTTPClient
import httpx

app = FastAPI(title="Street Cleanliness API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def clamp(value: float, low: float = 0.01, high: float = 0.99) -> float:
    return max(low, min(high, float(value)))


def first_existing(paths: list[Path]) -> str | None:
    for p in paths:
        if p.exists():
            return str(p)
    return None


ROOT_DIR = Path(__file__).resolve().parents[1]

# Detect if a local Roboflow Inference Server is running
is_local = False
try:
    with httpx.Client(timeout=0.5) as check_client:
        r = check_client.get("http://localhost:9001")
        if r.status_code == 200 or r.status_code == 404:
            is_local = True
except Exception:
    pass

ROBOFLOW_API_URL = os.getenv("ROBOFLOW_API_URL", "http://localhost:9001" if is_local else "https://detect.roboflow.com").strip()
ROBOFLOW_API_KEY = os.getenv("ROBOFLOW_API_KEY", "WKuLrgdG5W1bcAm4P2QH").strip()

roboflow_client = InferenceHTTPClient(
    api_url=ROBOFLOW_API_URL,
    api_key=ROBOFLOW_API_KEY
)

# Smart Bin platform base URL — defaults to production cloud.
# Override with env var for local testing: set SMARTBIN_BASE_URL=http://localhost:5025
SMARTBIN_BASE_URL = os.getenv("SMARTBIN_BASE_URL", "https://smartbinpsu.runasp.net").strip().rstrip("/")

# Global lock to serialize AI inference (prevents high load by limiting to 1 concurrent analysis)
inference_lock = asyncio.Lock()

general_candidates = [
    ROOT_DIR / "backend" / "yolov8m.pt",
    ROOT_DIR / "yolov8m.pt",
]
GENERAL_MODEL_PATH = os.getenv("GENERAL_MODEL_PATH", "").strip() or first_existing(general_candidates) or "yolov8m.pt"
general_model = YOLO(GENERAL_MODEL_PATH)

TRASH_CONF_THRESHOLD = float(os.getenv("YOLO_TRASH_CONF", "0.18"))
GENERAL_CONF_THRESHOLD = float(os.getenv("YOLO_GENERAL_CONF", "0.30"))
IOU_THRESHOLD = float(os.getenv("YOLO_IOU_THRESHOLD", "0.50"))
IMG_SIZE = int(os.getenv("YOLO_IMGSZ", "768"))
MAX_DET = int(os.getenv("YOLO_MAX_DET", "1000"))
MIN_TRASH_AREA_RATIO = float(os.getenv("YOLO_MIN_TRASH_AREA_RATIO", "0.00008"))
MIN_OTHER_TRASH_CONF = float(os.getenv("YOLO_MIN_OTHER_CONF", "0.20"))
MAX_GENERIC_TRASH_AREA_RATIO = float(os.getenv("YOLO_MAX_GENERIC_TRASH_AREA_RATIO", "0.12"))
MAX_SPECIFIC_TRASH_AREA_RATIO = float(os.getenv("YOLO_MAX_SPECIFIC_TRASH_AREA_RATIO", "0.10"))
MIN_GENERIC_BOTTOM_RATIO = float(os.getenv("YOLO_MIN_GENERIC_BOTTOM_RATIO", "0.52"))
MIN_GENERIC_CENTER_RATIO = float(os.getenv("YOLO_MIN_GENERIC_CENTER_RATIO", "0.45"))
GENERIC_HIGH_CONF_KEEP = float(os.getenv("YOLO_GENERIC_HIGH_CONF_KEEP", "0.65"))
STRICT_TOP_CUTOFF_RATIO = float(os.getenv("YOLO_STRICT_TOP_CUTOFF_RATIO", "0.32"))
MIN_TRASH_CENTER_RATIO = float(os.getenv("YOLO_MIN_TRASH_CENTER_RATIO", "0.40"))
HIGH_CONF_GROUND_OVERRIDE = float(os.getenv("YOLO_HIGH_CONF_GROUND_OVERRIDE", "0.80"))
UPPER_FIELD_BOTTOM_RATIO = float(os.getenv("YOLO_UPPER_FIELD_BOTTOM_RATIO", "0.45"))
UPPER_FIELD_MIN_CONF = float(os.getenv("YOLO_UPPER_FIELD_MIN_CONF", "0.50"))


def normalize_trash_label(label: str) -> str:
    token = str(label).strip().lower().replace("-", "_").replace(" ", "_")
    mapping = {
        "plastic": "trash_plastic",
        "metal": "trash_metal",
        "paper": "trash_paper",
        "glass": "trash_glass",
        "trash": "trash_other",
        "organic": "trash_organic",
        "trash_plastic": "trash_plastic",
        "trash_metal": "trash_metal",
        "trash_paper": "trash_paper",
        "trash_glass": "trash_glass",
        "trash_organic": "trash_organic",
        "trash_other": "trash_other",
        "unidentified_trash": "unidentified_trash",
        "mixed_trash": "mixed_trash",
    }
    return mapping.get(token, "trash_other")


def map_general_label(label: str) -> str | None:
    token = str(label).strip().lower()
    if token == "person":
        return "person"
    if token in {"dog", "cat", "bird", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"}:
        return "animal"
    if token in {"car", "truck", "bus", "motorcycle", "bicycle"}:
        return "vehicle"
    return None


def map_general_trash_assist(label: str) -> str | None:
    token = str(label).strip().lower()
    if token in {"bottle", "cup"}:
        return "trash_plastic"
    if token == "wine glass":
        return "trash_glass"
    return None


def suppress_trash_false_positive(
    label: str,
    confidence: float,
    box: list[float],
    image_h: int,
    image_area: float,
) -> bool:
    x1, y1, x2, y2 = box
    width = max(1e-6, x2 - x1)
    height = max(1e-6, y2 - y1)
    area_ratio = (width * height) / image_area
    bottom_ratio = y2 / max(1.0, float(image_h))
    center_ratio = ((y1 + y2) * 0.5) / max(1.0, float(image_h))
    aspect = max(width / height, height / width)
    generic = label in {"trash_other", "unidentified_trash", "mixed_trash"}

    # Globally unreasonable trash boxes.
    if area_ratio > 0.35:
        return True
    if aspect > 8.0 and area_ratio > 0.015:
        return True
    if y2 < image_h * 0.35 and area_ratio > 0.004:
        return True

    # Strong ground prior: trash should mostly live in the lower visual field.
    if bottom_ratio < STRICT_TOP_CUTOFF_RATIO and area_ratio > 0.003:
        return True
    if center_ratio < MIN_TRASH_CENTER_RATIO and area_ratio > 0.006 and confidence < HIGH_CONF_GROUND_OVERRIDE:
        return True
    if bottom_ratio < UPPER_FIELD_BOTTOM_RATIO and area_ratio > 0.0015 and confidence < UPPER_FIELD_MIN_CONF:
        return True

    # Generic trash is the usual source of building false positives.
    if generic:
        if area_ratio > MAX_GENERIC_TRASH_AREA_RATIO:
            return True
        if area_ratio > 0.05 and center_ratio < 0.62:
            return True
        if bottom_ratio < MIN_GENERIC_BOTTOM_RATIO and area_ratio > 0.01:
            return True
        if center_ratio < MIN_GENERIC_CENTER_RATIO and confidence < GENERIC_HIGH_CONF_KEEP:
            return True
    else:
        # Specific trash classes can be large only if they are near ground.
        if area_ratio > MAX_SPECIFIC_TRASH_AREA_RATIO and bottom_ratio < 0.68:
            return True

    return False


def box_iou(box_a: list[float], box_b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
        return 0.0
    inter = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
    area_a = max(0.0, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(0.0, (bx2 - bx1) * (by2 - by1))
    union = area_a + area_b - inter
    if union <= 0:
        return 0.0
    return inter / union


def nms_by_label(candidates: list[dict], iou_thresh: float = 0.45, class_agnostic: bool = False) -> list[dict]:
    kept = []
    labels = ["__all__"] if class_agnostic else sorted(set(c["label"] for c in candidates))
    for label in labels:
        label_boxes = sorted(
            candidates if class_agnostic else [c for c in candidates if c["label"] == label],
            key=lambda x: x["confidence"],
            reverse=True,
        )
        while label_boxes:
            best = label_boxes.pop(0)
            kept.append(best)
            label_boxes = [
                c for c in label_boxes if box_iou(best["box"], c["box"]) < iou_thresh
            ]
    return kept


def generate_tiles(width: int, height: int, overlap: float = 0.20) -> list[tuple[int, int, int, int]]:
    half_w = max(1, width // 2)
    half_h = max(1, height // 2)
    pad_w = int(half_w * overlap)
    pad_h = int(half_h * overlap)
    # Focus on lower regions where street litter is likely, reducing facade noise.
    horizon = int(height * 0.35)
    tiles = [
        (0, horizon, width, height),
        (0, max(0, half_h - pad_h), min(width, half_w + pad_w), height),
        (max(0, half_w - pad_w), max(0, half_h - pad_h), width, height),
    ]
    return tiles


# ─────────────────────────────────────────────────────────────────────────────
# SHARED INFERENCE HELPER
# ─────────────────────────────────────────────────────────────────────────────

async def run_inference_on_image(
    image: Image.Image,
    image_np: np.ndarray,
    trash_conf_value: float,
    iou_value: float,
    general_conf_value: float,
    classes: str | None = None,
) -> dict:
    """Run the full two-pass AI pipeline, serialized using a global lock."""
    async with inference_lock:
        image_h, image_w = image_np.shape[:2]
        image_area = float(max(1, image_h * image_w))

        general_results = general_model.predict(
            source=image_np,
            conf=general_conf_value,
            iou=iou_value,
            imgsz=IMG_SIZE,
            max_det=MAX_DET,
            verbose=False,
        )

        detections = []
        trash_candidates = []
        analytics = {
            "total_trash": 0,
            "total_people": 0,
            "total_animals": 0,
            "total_vehicles": 0,
            "trash_breakdown": defaultdict(int),
            "cleanliness_score": 100,
        }
        total_trash_area = 0.0

        # Pass 1: Roboflow workflow — trash segmentation
        try:
            roboflow_results = roboflow_client.run_workflow(
                workspace_name="electronics-hgmnz",
                workflow_id="general-segmentation-api-6",
                images={"image": image},
                parameters={"classes": classes or "trash"},
                use_cache=True
            )
            if roboflow_results and len(roboflow_results) > 0 and "predictions" in roboflow_results[0]:
                predictions_data = roboflow_results[0]["predictions"]
                if isinstance(predictions_data, dict) and "predictions" in predictions_data:
                    predictions_list = predictions_data["predictions"]
                else:
                    predictions_list = predictions_data if isinstance(predictions_data, list) else []

                for pred in predictions_list:
                    rx = float(pred["x"])
                    ry = float(pred["y"])
                    rw = float(pred["width"])
                    rh = float(pred["height"])
                    x1 = max(0.0, rx - rw / 2.0)
                    y1 = max(0.0, ry - rh / 2.0)
                    x2 = min(float(image_w), rx + rw / 2.0)
                    y2 = min(float(image_h), ry + rh / 2.0)
                    confidence = float(pred["confidence"])
                    raw_label = str(pred["class"])
                    label = normalize_trash_label(raw_label)
                    box_area = max(0.0, (x2 - x1) * (y2 - y1))
                    area_ratio = box_area / image_area
                    if area_ratio < MIN_TRASH_AREA_RATIO:
                        continue
                    if label == "trash_other" and confidence < MIN_OTHER_TRASH_CONF:
                        continue
                    if suppress_trash_false_positive(label, confidence, [x1, y1, x2, y2], image_h, image_area):
                        continue
                    trash_candidates.append({
                        "label": label,
                        "confidence": confidence,
                        "box": [x1, y1, x2, y2],
                        "source_model": "roboflow_workflow",
                    })
        except Exception as e:
            print(f"[Roboflow Workflow Error] {e}")

        # Pass 2: YOLOv8m — people / animals / vehicles + trash assist
        for result in general_results:
            for box in result.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                confidence = float(box.conf[0])
                cls_id = int(box.cls[0])
                raw_label = str(general_model.names[cls_id])
                mapped = map_general_label(raw_label)
                if mapped is not None:
                    detections.append({
                        "label": mapped,
                        "confidence": confidence,
                        "box": [x1, y1, x2, y2],
                        "source_model": "general_model",
                    })
                    if mapped == "person":
                        analytics["total_people"] += 1
                    elif mapped == "animal":
                        analytics["total_animals"] += 1
                    elif mapped == "vehicle":
                        analytics["total_vehicles"] += 1
                    continue
                assist_label = map_general_trash_assist(raw_label)
                if assist_label is not None and confidence >= 0.35:
                    if not suppress_trash_false_positive(assist_label, confidence, [x1, y1, x2, y2], image_h, image_area):
                        trash_candidates.append({
                            "label": assist_label,
                            "confidence": confidence * 0.90,
                            "box": [x1, y1, x2, y2],
                            "source_model": "general_model_assist",
                        })

        # NMS merge + finalize trash counts
        merged_trash = nms_by_label(trash_candidates, iou_thresh=0.55, class_agnostic=True)
        for item in merged_trash:
            x1, y1, x2, y2 = item["box"]
            total_trash_area += max(0.0, (x2 - x1) * (y2 - y1))
            detections.append(item)
            analytics["total_trash"] += 1
            analytics["trash_breakdown"][item["label"]] += 1

        trash_ratio = min(1.0, total_trash_area / image_area)
        count_penalty = min(55, int(analytics["total_trash"] * 3))
        area_penalty = min(45, int(trash_ratio * 220))
        analytics["cleanliness_score"] = max(0, 100 - count_penalty - area_penalty)
        analytics["trash_breakdown"] = dict(analytics["trash_breakdown"])

        return {
            "detections": detections,
            "analytics": analytics,
            "trash_candidates": trash_candidates,
            "merged_trash": merged_trash,
        }


# ─────────────────────────────────────────────────────────────────────────────
# SMART BIN METRIC MAPPING HELPER
# ─────────────────────────────────────────────────────────────────────────────

def build_api_metrics(analytics: dict, detections: list) -> tuple[dict, dict]:
    """Map AI analytics to Smart Bin API payload dicts.

    Returns:
        crowd_payload  — fields for /api/CrowdDensity
        waste_payload  — fields for /api/SurroundingWaste
    """
    people_count = int(analytics.get("total_people", 0))
    trash_count  = int(analytics.get("total_trash", 0))
    score        = int(analytics.get("cleanliness_score", 100))

    # DensityLevel: thresholds are 0 = Low, 1-4 = Medium, 5+ = High
    if people_count == 0:
        density_level = "Low"
    elif people_count <= 4:
        density_level = "Medium"
    else:
        density_level = "High"

    # WasteLevel: mirrors cleanliness score (higher score = cleaner = lower waste)
    if score >= 70:
        waste_level = "Low"
    elif score >= 40:
        waste_level = "Medium"
    else:
        waste_level = "High"

    # Average confidence for crowd detections (people only)
    person_confs = [d["confidence"] for d in detections if d.get("label") == "person"]
    crowd_conf_pct = round(float(sum(person_confs) / len(person_confs)) * 100, 1) if person_confs else 0.0

    # Average confidence for trash detections
    trash_confs = [
        d["confidence"] for d in detections
        if d.get("label", "").startswith("trash") or d.get("label") in {"unidentified_trash", "mixed_trash"}
    ]
    waste_conf_pct = round(float(sum(trash_confs) / len(trash_confs)) * 100, 1) if trash_confs else 0.0

    crowd_payload = {
        "DensityLevel": density_level,
        "PeopleCount": people_count,
        "AiConfidencePercentage": crowd_conf_pct,
    }
    waste_payload = {
        "WasteLevel": waste_level,
        "DetectedObjectsCount": trash_count,
        "AiConfidencePercentage": waste_conf_pct,
    }
    return crowd_payload, waste_payload


def annotate_image(image: Image.Image, detections: list) -> Image.Image:
    """Draw bounding boxes and labels on the image."""
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    
    color_map = {
        "person": (255, 0, 0),        # Red
        "animal": (0, 0, 255),        # Blue
        "vehicle": (0, 255, 0),       # Green
        "trash_plastic": (255, 105, 180), # Hot Pink
        "trash_metal": (255, 165, 0),     # Orange
        "trash_paper": (255, 255, 0),     # Yellow
        "trash_glass": (144, 238, 144),   # Light Green
        "trash_organic": (139, 69, 19),   # Brown
        "trash_other": (0, 255, 255),     # Cyan
        "unidentified_trash": (128, 128, 128), # Gray
        "mixed_trash": (255, 0, 255),     # Magenta
    }
    
    for det in detections:
        label = det["label"]
        conf = det["confidence"]
        box = det["box"]
        x1, y1, x2, y2 = box
        
        color = color_map.get(label, (255, 255, 255))
        
        # Draw the rectangle
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        
        # Clean up "trash_other" to display as "trash"
        display_label = "trash" if label == "trash_other" else label
        
        # Draw a simple text label with percentage (e.g., "trash 89%")
        draw.text((x1 + 3, max(2.0, y1 - 12)), f"{display_label} {int(conf * 100)}%", fill=color)
        
    return annotated


# ─────────────────────────────────────────────────────────────────────────────
# SMART BIN HTTP FORWARDING HELPER
# ─────────────────────────────────────────────────────────────────────────────

async def forward_to_smartbin(
    token: str,
    crowd_payload: dict,
    waste_payload: dict,
    image_bytes: bytes,
    image_filename: str = "frame.jpg",
) -> tuple[dict, dict]:
    """POST crowd density and surrounding waste data to the Smart Bin platform
    in parallel.  The original camera image is always forwarded.

    Args:
        token:          Camera/bin identification token (sent as Token header).
        crowd_payload:  Crowd density fields (DensityLevel, PeopleCount, ...).
        waste_payload:  Surrounding waste fields (WasteLevel, DetectedObjects, ...).
        image_bytes:    Raw image bytes from the camera upload.
        image_filename: Original filename to preserve in the multipart upload.

    Returns:
        (crowd_response_json, waste_response_json)
    """
    headers = {"Token": token}

    async def _post_crowd():
        async with httpx.AsyncClient(timeout=15.0) as client:
            response = await client.post(
                f"{SMARTBIN_BASE_URL}/api/CrowdDensity",
                headers=headers,
                data=crowd_payload,
                files={"Image": (image_filename, image_bytes, "image/jpeg")},
            )
            try:
                return response.json()
            except Exception:
                return {"raw": response.text, "status_code": response.status_code}

    async def _post_waste():
        async with httpx.AsyncClient(timeout=15.0) as client:
            response = await client.post(
                f"{SMARTBIN_BASE_URL}/api/SurroundingWaste",
                headers=headers,
                data=waste_payload,
                files={"Image": (image_filename, image_bytes, "image/jpeg")},
            )
            try:
                return response.json()
            except Exception:
                return {"raw": response.text, "status_code": response.status_code}

    crowd_result, waste_result = await asyncio.gather(_post_crowd(), _post_waste())
    return crowd_result, waste_result


@app.post("/analyze")
async def analyze_image(
    file: UploadFile = File(...),
    conf: float | None = Form(None),
    iou: float | None = Form(None),
    trash_conf: float | None = Form(None),
    general_conf: float | None = Form(None),
    high_accuracy: bool | None = Form(None),
    classes: str | None = Form(None),
):
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")
    image_np = np.array(image)

    trash_conf_value = clamp(
        trash_conf if trash_conf is not None else (conf if conf is not None else TRASH_CONF_THRESHOLD)
    )
    iou_value = clamp(iou if iou is not None else IOU_THRESHOLD)
    if general_conf is None:
        general_conf_value = max(GENERAL_CONF_THRESHOLD, min(0.95, trash_conf_value + 0.10))
    else:
        general_conf_value = clamp(general_conf)
    use_high_accuracy = True if high_accuracy is None else bool(high_accuracy)

    result = await run_inference_on_image(
        image, image_np, trash_conf_value, iou_value, general_conf_value, classes
    )

    return {
        "detections": result["detections"],
        "analytics": result["analytics"],
        "model_paths": {
            "trash_model": "general-segmentation-api-6",
            "roboflow_workflow": f"{ROBOFLOW_API_URL}/electronics-hgmnz/general-segmentation-api-6",
            "general_model": str(GENERAL_MODEL_PATH),
        },
        "class_names": {
            "roboflow_workflow": ["trash"],
            "general_model": list(general_model.names.values()),
        },
        "thresholds": {
            "trash_conf": trash_conf_value,
            "general_conf": general_conf_value,
            "iou": iou_value,
            "imgsz": IMG_SIZE,
            "high_accuracy": use_high_accuracy,
        },
        "trash_candidate_count": len(result["trash_candidates"]),
        "trash_final_count": len(result["merged_trash"]),
    }


# ─────────────────────────────────────────────────────────────────────────────
# CAMERA BRIDGE ENDPOINT
# ─────────────────────────────────────────────────────────────────────────────

@app.post("/camera-analyze")
async def camera_analyze(
    file: UploadFile = File(...),
    token: str = Form(...),
):
    """
    Camera bridge endpoint.

    Receives a JPEG/PNG image + camera identification token from a physical
    camera device, runs the full AI analysis pipeline, then automatically
    forwards the results (including the original image) to the Smart Bin
    platform APIs in parallel:
      - POST /api/CrowdDensity
      - POST /api/SurroundingWaste

    Form fields:
        file  — Image captured by the camera (JPEG or PNG, multipart upload).
        token — Camera/Bin identification token (as issued by the Smart Bin
                admin panel).  Forwarded as the `Token` HTTP header.

    Returns a JSON summary of what was sent and the Smart Bin API responses.
    """
    # 1. Read image bytes once — reused for inference AND forwarding
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image_np = np.array(image)

    # 2. Run full AI pipeline with default thresholds
    result = await run_inference_on_image(
        image,
        image_np,
        trash_conf_value=TRASH_CONF_THRESHOLD,
        iou_value=IOU_THRESHOLD,
        general_conf_value=GENERAL_CONF_THRESHOLD,
    )
    analytics  = result["analytics"]
    detections = result["detections"]

    # 3. Map AI results → Smart Bin API metric fields
    crowd_payload, waste_payload = build_api_metrics(analytics, detections)

    # 4. Generate annotated image with bounding boxes
    annotated_image = annotate_image(image, detections)
    buf = io.BytesIO()
    annotated_image.save(buf, format="JPEG")
    annotated_bytes = buf.getvalue()

    # 5. Forward to Smart Bin platform (both requests sent in parallel)
    image_filename = file.filename or "frame.jpg"
    crowd_response, waste_response = await forward_to_smartbin(
        token=token,
        crowd_payload=crowd_payload,
        waste_payload=waste_payload,
        image_bytes=annotated_bytes,
        image_filename=image_filename,
    )

    # 5. Return full summary
    return {
        "status": "ok",
        "camera_token": token,
        "smartbin_base_url": SMARTBIN_BASE_URL,
        "ai_results": {
            "total_trash":       analytics["total_trash"],
            "total_people":      analytics["total_people"],
            "total_animals":     analytics["total_animals"],
            "total_vehicles":    analytics["total_vehicles"],
            "cleanliness_score": analytics["cleanliness_score"],
            "trash_breakdown":   analytics["trash_breakdown"],
        },
        "crowd_density_sent":     crowd_payload,
        "surrounding_waste_sent": waste_payload,
        "smartbin_responses": {
            "crowd_density":     crowd_response,
            "surrounding_waste": waste_response,
        },
    }


if __name__ == "__main__":
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)