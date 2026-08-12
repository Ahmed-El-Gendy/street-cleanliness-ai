import os
import sys
import shutil
import random
import yaml
from pathlib import Path

# Ensure fiftyone is installed
try:
    import fiftyone as fo
    import fiftyone.zoo as foz
except ImportError:
    print("Installing FiftyOne library...")
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "fiftyone"])
    import fiftyone as fo
    import fiftyone.zoo as foz

def download_and_balance_dataset(dataset_dir: Path, target_size: int = 1000, split_ratio: float = 0.85):
    # Force delete existing open-images datasets in FiftyOne database to prevent stale cache loading
    print("Checking FiftyOne database for stale datasets...")
    for d in fo.list_datasets():
        if "open-images-v7" in d:
            print(f"Deleting stale database dataset: {d}")
            try:
                fo.delete_dataset(d)
            except Exception as e:
                print(f"Warning: Could not delete {d}: {e}")

    script_dir = Path(__file__).resolve().parent
    temp_dir = script_dir / "temp_positives"
    if temp_dir.exists():
        shutil.rmtree(temp_dir)
    temp_dir.mkdir(parents=True, exist_ok=True)
        
    # Create target split directories
    train_img_dir = dataset_dir / "train" / "images"
    train_lbl_dir = dataset_dir / "train" / "labels"
    val_img_dir = dataset_dir / "val" / "images"
    val_lbl_dir = dataset_dir / "val" / "labels"
    
    # Clean up old datasets to avoid mixing old/new data
    print("Cleaning up old dataset folders...")
    for folder in [train_img_dir, train_lbl_dir, val_img_dir, val_lbl_dir]:
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True, exist_ok=True)

    # 1. Fetch Positive Trash Samples (Validation + Test)
    classes = [
        "Bottle", "Beer bottle", "Wine glass",
        "Tin can", "Can",
        "Plastic bag", "Cup",
        "Box", "Newspaper", "Paper bag", "Envelope", "Book",
        "Apple", "Banana", "Orange", "Fruit", "Vegetable", "Food", "Bread",
        "Waste container"
    ]
    
    # We fetch up to target_size from validation and target_size from test splits
    print(f"\n[1/3] Fetching positive trash samples from Open Images V7 validation split...")
    pos_dataset_val = foz.load_zoo_dataset(
        "open-images-v7",
        split="validation",
        label_types=["detections"],
        classes=classes,
        max_samples=target_size,
        shuffle=True,
        seed=42
    )
    
    print(f"\nFetching positive trash samples from Open Images V7 test split...")
    pos_dataset_test = foz.load_zoo_dataset(
        "open-images-v7",
        split="test",
        label_types=["detections"],
        classes=classes,
        max_samples=target_size,
        shuffle=True,
        seed=42
    )

    temp_dir_val = temp_dir / "val_export"
    temp_dir_test = temp_dir / "test_export"

    print("Exporting validation split positives to YOLO...")
    pos_dataset_val.export(
        export_dir=str(temp_dir_val),
        dataset_type=fo.types.YOLOv5Dataset,
        label_field="ground_truth",
        classes=classes
    )

    print("Exporting test split positives to YOLO...")
    pos_dataset_test.export(
        export_dir=str(temp_dir_test),
        dataset_type=fo.types.YOLOv5Dataset,
        label_field="ground_truth",
        classes=classes
    )
    
    # Find all images and labels in the export
    pos_images = []
    for export_dir in [temp_dir_val, temp_dir_test]:
        if not export_dir.exists():
            continue
        exported_img_dir = export_dir / "images"
        exported_lbl_dir = export_dir / "labels"
        
        yaml_files = list(export_dir.glob("*.yaml"))
        if not yaml_files:
            continue
        exported_yaml_path = yaml_files[0]
        
        with open(exported_yaml_path, "r") as f:
            exported_data = yaml.safe_load(f)
            
        exported_names = exported_data.get("names", {})
        # Map class names to target IDs
        target_mapping = {}
        for idx, name in exported_names.items():
            name_lower = name.lower()
            if "beer_bottle" in name_lower or "beer bottle" in name_lower or "wine_glass" in name_lower or "wine glass" in name_lower:
                target_mapping[int(idx)] = 3  # Glass
            elif "tin_can" in name_lower or "tin can" in name_lower or "beverage_can" in name_lower or "beverage can" in name_lower or name_lower == "can":
                target_mapping[int(idx)] = 1  # Metal
            elif "bottle" in name_lower:
                target_mapping[int(idx)] = 0  # Plastic (default for other bottles)
            elif "bag" in name_lower or "plastic" in name_lower or "cup" in name_lower:
                target_mapping[int(idx)] = 0  # Plastic
            elif any(x in name_lower for x in ["box", "newspaper", "envelope", "book"]):
                target_mapping[int(idx)] = 2  # Paper
            elif any(x in name_lower for x in ["apple", "banana", "orange", "fruit", "vegetable", "food", "bread"]):
                target_mapping[int(idx)] = 5  # Organic
            else:
                target_mapping[int(idx)] = 4  # Trash (generic)

        imgs = list(exported_img_dir.rglob("*.jpg")) + list(exported_img_dir.rglob("*.jpeg")) + list(exported_img_dir.rglob("*.png"))
        for img_path in imgs:
            pos_images.append((img_path, exported_lbl_dir, target_mapping, exported_img_dir))

    print(f"Total positive images exported: {len(pos_images)}")
    
    # Shuffle and trim to target_size if we got more than target_size
    random.seed(42)
    random.shuffle(pos_images)
    if len(pos_images) > target_size:
        print(f"Limiting dataset to target size: {target_size} positives")
        pos_images = pos_images[:target_size]
        
    num_positives = len(pos_images)
    
    # 2. Fetch Negative Background Samples (using label_types=["detections"] to avoid MediaTypeError)
    print(f"\n[2/3] Fetching background street scenes from Open Images V7...")
    neg_samples_val = num_positives // 2
    neg_samples_test = num_positives - neg_samples_val
    
    print(f"Loading {neg_samples_val} backgrounds from validation split...")
    neg_dataset_val = foz.load_zoo_dataset(
        "open-images-v7",
        split="validation",
        label_types=["detections"],
        classes=["Building", "Traffic sign"],
        max_samples=neg_samples_val,
        shuffle=True,
        seed=42
    )
    
    print(f"Loading {neg_samples_test} backgrounds from test split...")
    neg_dataset_test = foz.load_zoo_dataset(
        "open-images-v7",
        split="test",
        label_types=["detections"],
        classes=["Building", "Traffic sign"],
        max_samples=neg_samples_test,
        shuffle=True,
        seed=42
    )
    
    neg_images = []
    for sample in neg_dataset_val.iter_samples():
        neg_images.append(Path(sample.filepath))
    for sample in neg_dataset_test.iter_samples():
        neg_images.append(Path(sample.filepath))

    print(f"Successfully loaded {len(neg_images)} background images.")
    random.shuffle(neg_images)
    # Match the counts exactly
    neg_images = neg_images[:num_positives]
    print(f"Balanced background count set to: {len(neg_images)}")

    # 3. Shuffle and split datasets
    print("\n[3/3] Merging and split-distributing dataset...")
    
    # Split positives
    pos_train_count = int(num_positives * split_ratio)
    pos_train = pos_images[:pos_train_count]
    pos_val = pos_images[pos_train_count:]
    
    # Split negatives
    neg_train_count = int(len(neg_images) * split_ratio)
    neg_train = neg_images[:neg_train_count]
    neg_val = neg_images[neg_train_count:]
    
    # Copy positives (and map their labels)
    def copy_positives(image_list, dest_img_folder, dest_lbl_folder, split_name):
        copied = 0
        for img_path, exported_lbl_dir, mapping, exported_img_dir in image_list:
            lbl_name = img_path.stem + ".txt"
            rel_path = img_path.relative_to(exported_img_dir)
            lbl_path = exported_lbl_dir / rel_path.parent / lbl_name
            
            if not lbl_path.exists():
                found = list(exported_lbl_dir.rglob(lbl_name))
                if found:
                    lbl_path = found[0]
                else:
                    continue
                    
            # Map labels
            mapped_lines = []
            with open(lbl_path, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        class_idx = int(parts[0])
                        mapped_idx = mapping.get(class_idx, 4)
                        parts[0] = str(mapped_idx)
                        mapped_lines.append(" ".join(parts))
                        
            # Save mapped label file
            with open(dest_lbl_folder / lbl_name, "w") as f:
                f.write("\n".join(mapped_lines) + "\n")
                
            shutil.copy2(img_path, dest_img_folder / img_path.name)
            copied += 1
        print(f"  Copied {copied} positive images/labels into {split_name} split.")

    # Copy negatives (write empty label files)
    def copy_negatives(image_list, dest_img_folder, dest_lbl_folder, split_name):
        copied = 0
        for img_path in image_list:
            lbl_name = img_path.stem + ".txt"
            # Write 0-byte file
            with open(dest_lbl_folder / lbl_name, "w") as f:
                pass
            shutil.copy2(img_path, dest_img_folder / img_path.name)
            copied += 1
        print(f"  Copied {copied} background images/labels into {split_name} split.")

    print("Processing train split...")
    copy_positives(pos_train, train_img_dir, train_lbl_dir, "train")
    copy_negatives(neg_train, train_img_dir, train_lbl_dir, "train")
    
    print("Processing val split...")
    copy_positives(pos_val, val_img_dir, val_lbl_dir, "val")
    copy_negatives(neg_val, val_img_dir, val_lbl_dir, "val")

    # Clear cache files
    print("Clearing YOLO caches...")
    cache_files = list(dataset_dir.rglob("*.cache"))
    for cache_file in cache_files:
        try:
            cache_file.unlink()
            print(f"Deleted cache file: {cache_file}")
        except Exception as e:
            print(f"Warning: Could not delete cache file {cache_file}: {e}")
            
    # Clean up datasets in DB
    try:
        pos_dataset_val.delete()
        pos_dataset_test.delete()
        neg_dataset_val.delete()
        neg_dataset_test.delete()
    except Exception as e:
        print(f"Notice during FiftyOne DB cleanup: {e}")
        
    if temp_dir.exists():
        shutil.rmtree(temp_dir)
        
    print("\nScaled and balanced dataset ready!")
    print(f"Total train images: {len(pos_train) + len(neg_train)}")
    print(f"Total val images: {len(pos_val) + len(neg_val)}")

if __name__ == "__main__":
    dataset_path = Path(__file__).resolve().parent.parent / "dataset"
    download_and_balance_dataset(dataset_path, target_size=1200)
