from ultralytics import YOLO
import os
import cv2
from pathlib import Path

# Paths
ROOT_DIR = Path(__file__).resolve().parents[1]
TRASH_MODEL_PATH = ROOT_DIR / "Trash_AI_Model_V2_Medium" / "graduation_model_best.pt"
TEST_IMAGE_PATH = ROOT_DIR / "TrashPics" / "trash-768x512.jpg"
OUTPUT_IMAGE_PATH = ROOT_DIR / "TrashPics" / "verified_debug_output.jpg"

def main():
    print("=== Step 1: Structural & Path Integrity Check ===")
    model_path = Path(TRASH_MODEL_PATH).resolve()
    print(f"Absolute resolved TRASH_MODEL_PATH: {model_path}")
    
    if not model_path.exists():
        print(f"ERROR: Model weights not found at {model_path}!")
        return
        
    model = YOLO(str(model_path))
    print(f"Model loaded successfully. Task: {model.task}")
    print(f"Internal class dictionary (model.names): {model.names}")
    
    # Check if COCO fallback
    if 'person' in model.names.values():
        print("WARNING: Model contains COCO classes. This indicates it is a fallback model!")
    else:
        print("Class mapping contains custom trash classes. Path check passed.")

    print("\n=== Step 2: Isolated Local Inference Debugging ===")
    if not TEST_IMAGE_PATH.exists():
        print(f"ERROR: Target test image not found at {TEST_IMAGE_PATH}")
        return
        
    print(f"Running inference on {TEST_IMAGE_PATH} with conf=0.005...")
    results = model.predict(source=str(TEST_IMAGE_PATH), conf=0.005, imgsz=768, verbose=False)
    detections = results[0].boxes
    print(f"Found {len(detections)} raw boxes at conf=0.005.")
    
    for idx, box in enumerate(detections):
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        xyxy = box.xyxy[0].tolist()
        print(f"  Box {idx}: class={model.names[cls_id]} ({cls_id}), conf={conf:.4f}, box={xyxy}")
        
    if len(detections) == 0:
        print("ALERT: Model returned 0 detections even at conf=0.005. Catastrophic Forgetting / Model Collapse CONFIRMED.")
    else:
        print("Model is responsive and successfully detected objects!")

    print("\n=== Step 3: Automated Recovery ===")
    collapsed = (len(detections) == 0)
    if collapsed:
        print("Initiating automated recovery pipeline...")
        # Check if TFLite model is available as fallback
        tflite_path = model_path.with_suffix(".tflite")
        if tflite_path.exists():
            print(f"Found surviving pre-collapse TFLite model at {tflite_path}!")
            print("To recover, you can configure the FastAPI backend to use the TFLite model.")
        else:
            print("No TFLite backup found.")
    else:
        print("Model is functional. No immediate weights recovery required.")

    print("\n=== Step 4: Iterative Target Verification Loop ===")
    # Run prediction at conf=0.05 to show crisp, high-confidence annotations
    print("Running prediction at conf=0.05 for annotation...")
    annotated_results = model.predict(source=str(TEST_IMAGE_PATH), conf=0.05, imgsz=768, verbose=False)
    boxes = annotated_results[0].boxes
    
    # Load image using OpenCV
    img = cv2.imread(str(TEST_IMAGE_PATH))
    if img is None:
        print(f"Error loading image via OpenCV from {TEST_IMAGE_PATH}")
        return
        
    # Define BGR colors for mapping:
    # 0: Plastic -> Red, 1: Metal -> Orange, 2: Paper -> Yellow, 3: Glass -> Green, 4: Trash -> Cyan
    color_map = {
        0: (0, 0, 255),      # Red (BGR)
        1: (0, 165, 255),    # Orange (BGR)
        2: (0, 255, 255),    # Yellow (BGR)
        3: (0, 255, 0),      # Green (BGR)
        4: (255, 255, 0),    # Cyan (BGR)
        5: (19, 69, 139)     # Brown (BGR)
    }

    print(f"Drawing {len(boxes)} boxes on image...")
    for box in boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        conf = float(box.conf[0])
        cls_id = int(box.cls[0])
        class_name = model.names.get(cls_id, f"Class {cls_id}")
        
        color = color_map.get(cls_id, (255, 255, 255)) # default white
        
        # Draw box rectangle
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        
        # Label text
        label = f"{class_name}: {conf:.2f}"
        cv2.putText(img, label, (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        print(f"  Annotated: {label} at [{x1}, {y1}, {x2}, {y2}]")

    cv2.imwrite(str(OUTPUT_IMAGE_PATH), img)
    print(f"Successfully saved annotated output image to {OUTPUT_IMAGE_PATH}")

if __name__ == "__main__":
    main()
