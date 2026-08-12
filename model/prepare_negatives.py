import random
import shutil
import argparse
from pathlib import Path

def clear_yolo_caches(dataset_dir: Path):
    print("Searching for YOLO dataset cache files to clear...")
    cache_files = list(dataset_dir.rglob("*.cache"))
    if cache_files:
        for cache_file in cache_files:
            try:
                if cache_file.is_file():
                    cache_file.unlink()
                    print(f"Deleted cache file: {cache_file}")
            except Exception as e:
                print(f"Warning: Could not delete cache file {cache_file}: {e}")
        print("All YOLO dataset cache files cleared successfully.")
    else:
        print("No YOLO cache files found. YOLO will create new ones during training.")

def prepare_and_merge(temp_dir: Path, dataset_dir: Path, split_ratio: float = 0.85):
    if not temp_dir.exists():
        raise FileNotFoundError(f"Temporary backgrounds directory not found: {temp_dir}")
        
    images = list(temp_dir.glob("*.jpg")) + list(temp_dir.glob("*.jpeg")) + list(temp_dir.glob("*.png"))
    if not images:
        raise FileNotFoundError(f"No downloaded images found in {temp_dir}")
        
    print(f"Found {len(images)} background images in temporary folder.")
    
    # Shuffle randomly for an unbiased split
    random.seed(42)
    random.shuffle(images)
    
    train_count = int(len(images) * split_ratio)
    train_images = images[:train_count]
    val_images = images[train_count:]
    
    print(f"Split Ratio: {split_ratio*100:.0f}% train / {(1-split_ratio)*100:.0f}% val")
    print(f"Train images count: {len(train_images)}, Val images count: {len(val_images)}")
    
    # YOLO directory targets
    train_img_dir = dataset_dir / "train" / "images"
    train_lbl_dir = dataset_dir / "train" / "labels"
    val_img_dir = dataset_dir / "val" / "images"
    val_lbl_dir = dataset_dir / "val" / "labels"
    
    # Ensure folders exist
    for folder in [train_img_dir, train_lbl_dir, val_img_dir, val_lbl_dir]:
        folder.mkdir(parents=True, exist_ok=True)
        
    def process_split(image_list, dest_img_folder, dest_lbl_folder, split_name):
        count = 0
        for img_path in image_list:
            # Copy image
            shutil.copy2(img_path, dest_img_folder / img_path.name)
            
            # Create a completely empty (0-byte) matching label file
            lbl_name = img_path.stem + ".txt"
            lbl_path = dest_lbl_folder / lbl_name
            with open(lbl_path, "w") as f:
                pass  # Writing nothing creates a 0-byte file
            
            count += 1
        print(f"Merged {count} images and empty labels into {split_name} splits.")

    process_split(train_images, train_img_dir, train_lbl_dir, "train")
    process_split(val_images, val_img_dir, val_lbl_dir, "val")
    
    # Clear YOLO caches inside train/ and val/ to force YOLO to scan new samples
    clear_yolo_caches(dataset_dir)
    
    # Clean up the temporary folder
    print("Cleaning up temporary downloaded images...")
    shutil.rmtree(temp_dir)
    print("Done!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Zero labels, split, and merge background negative samples")
    parser.add_argument("--dataset", default="../dataset", help="Path to your YOLO dataset")
    args = parser.parse_args()
    
    script_dir = Path(__file__).resolve().parent
    temp_dir = script_dir / "temp_backgrounds"
    dataset_path = Path(args.dataset).resolve()
    
    prepare_and_merge(temp_dir, dataset_path)
