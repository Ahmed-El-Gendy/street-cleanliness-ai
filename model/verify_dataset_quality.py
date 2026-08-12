import os
import cv2
from pathlib import Path

def verify_and_clean_dataset(dataset_dir: Path):
    print("=== Dataset Quality & Integrity Verification ===")
    
    splits = ["train", "val"]
    valid_classes = {0, 1, 2, 3, 4, 5} # Plastic, Metal, Paper, Glass, Trash, Organic
    
    corrupted_images_removed = 0
    invalid_labels_removed = 0
    class_counts = {c: 0 for c in valid_classes}
    total_images = 0
    total_negatives = 0
    total_positives = 0
    
    for split in splits:
        print(f"\nScanning '{split}' split...")
        img_dir = dataset_dir / split / "images"
        lbl_dir = dataset_dir / split / "labels"
        
        if not img_dir.exists() or not lbl_dir.exists():
            print(f"Warning: split folder {split} is missing directory structure.")
            continue
            
        img_extensions = {".jpg", ".jpeg", ".png", ".bmp"}
        images = [f for f in img_dir.iterdir() if f.suffix.lower() in img_extensions]
        
        for img_path in images:
            total_images += 1
            lbl_path = lbl_dir / (img_path.stem + ".txt")
            
            # 1. Verify Image Quality (Load with OpenCV)
            img = cv2.imread(str(img_path))
            if img is None:
                print(f"  [REMOVED] Corrupted Image detected: {img_path}")
                img_path.unlink()
                if lbl_path.exists():
                    lbl_path.unlink()
                corrupted_images_removed += 1
                continue
                
            # Check dimensions
            height, width, channels = img.shape
            if height < 10 or width < 10:
                print(f"  [REMOVED] Too small/invalid Image: {img_path} ({width}x{height})")
                img_path.unlink()
                if lbl_path.exists():
                    lbl_path.unlink()
                corrupted_images_removed += 1
                continue
                
            # 2. Verify Label Quality & Format
            if not lbl_path.exists():
                # Write empty file to treat as negative background sample
                with open(lbl_path, "w") as f:
                    pass
                total_negatives += 1
                continue
                
            # Read label contents
            is_valid = True
            lines_to_keep = []
            
            # Check 0-byte negative files
            if lbl_path.stat().st_size == 0:
                total_negatives += 1
                continue
                
            with open(lbl_path, "r") as f:
                content = f.read().strip()
                
            if not content:
                # empty label file is valid negative
                total_negatives += 1
                continue
                
            for line_idx, line in enumerate(content.split("\n")):
                parts = line.strip().split()
                if len(parts) != 5:
                    print(f"  [WARNING] Invalid label format in {lbl_path} line {line_idx}: '{line}'")
                    is_valid = False
                    break
                
                try:
                    cls_id = int(parts[0])
                    coords = [float(x) for x in parts[1:]]
                except ValueError:
                    print(f"  [WARNING] Value parsing failed in {lbl_path} line {line_idx}")
                    is_valid = False
                    break
                    
                # Validate Class ID
                if cls_id not in valid_classes:
                    print(f"  [WARNING] Invalid class ID {cls_id} in {lbl_path} line {line_idx}")
                    is_valid = False
                    break
                    
                # Validate Coordinates (must be normalized xywh in [0, 1])
                x, y, w, h = coords
                if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 and 0.0 <= w <= 1.0 and 0.0 <= h <= 1.0):
                    print(f"  [WARNING] Coordinates out of bounds in {lbl_path} line {line_idx}: {coords}")
                    is_valid = False
                    break
                    
                class_counts[cls_id] += 1
                lines_to_keep.append(line)
                
            if not is_valid:
                # If label file is invalid, remove both the image and the label file to prevent YOLO training errors
                print(f"  [REMOVED] Removing invalid pair: {img_path} due to faulty labels.")
                img_path.unlink()
                lbl_path.unlink()
                invalid_labels_removed += 1
            else:
                total_positives += 1
                
    print("\n=== Quality Verification Summary ===")
    print(f"Total Images Scanned: {total_images}")
    print(f"Corrupted Images Cleaned: {corrupted_images_removed}")
    print(f"Invalid Labels Cleaned: {invalid_labels_removed}")
    print(f"Healthy Positive Samples: {total_positives}")
    print(f"Healthy Negative (Background) Samples: {total_negatives}")
    print("\nClass Distribution (Objects Labeled):")
    class_names = {0: "Plastic", 1: "Metal", 2: "Paper", 3: "Glass", 4: "Trash", 5: "Organic"}
    for cid, name in class_names.items():
        print(f"  Class '{name}' ({cid}): {class_counts[cid]} boxes")
    print("====================================\n")
    
    if corrupted_images_removed == 0 and invalid_labels_removed == 0:
        print("Success: Dataset is in pristine condition! No files were removed.")
    else:
        print(f"Cleaned up {corrupted_images_removed + invalid_labels_removed} corrupted/invalid files. Dataset is now clean.")

if __name__ == "__main__":
    dataset_path = Path(__file__).resolve().parent.parent / "dataset"
    verify_and_clean_dataset(dataset_path)
