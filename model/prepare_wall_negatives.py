"""
prepare_wall_negatives.py
-------------------------
Downloads ~200 building / facade / wall images from Open Images V7
via FiftyOne and adds them to the existing YOLO dataset as hard
negative samples (images present, labels are empty .txt files).

This teaches the fine-tuned model that walls / facades contain
NOTHING to detect — suppressing false positives learned from
pre-training on MS-COCO.

Usage:
    python model/prepare_wall_negatives.py --count 200 --dataset ./dataset
"""

import sys
import os
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
import argparse
import random
import shutil
from pathlib import Path


def clear_yolo_caches(dataset_dir: Path):
    for f in dataset_dir.rglob("*.cache"):
        try:
            f.unlink()
            print(f"  Deleted cache: {f}")
        except Exception as e:
            print(f"  Warning: {e}")


def prepare_wall_negatives(count: int, dataset_dir: Path):
    import fiftyone as fo
    import fiftyone.zoo as foz

    print(f"\n{'='*60}")
    print(" WALL NEGATIVE SAMPLE PREPARATION")
    print(f"{'='*60}")
    print(f"Target count  : {count} images")
    print(f"Dataset dir   : {dataset_dir}")
    print()

    # ── Download Open Images V7 scenes that are wall/building dominant ──
    # We use a mix of classes that tend to produce street-wall backgrounds.
    wall_classes = [
        "Building",
        "Wall",
        "House",
        "Skyscraper",
        "Tower",
        "Facade",
        "Window",
        "Door",
    ]

    # FiftyOne will pull from Open Images validation / test splits (faster)
    per_class = max(30, count // len(wall_classes) + 1)

    print(f"Downloading <={per_class} images per class from Open Images V7 ...")
    all_downloaded: list[Path] = []

    temp_dir = Path(__file__).resolve().parent / "temp_wall_negatives"
    temp_dir.mkdir(exist_ok=True)

    for cls in wall_classes:
        try:
            ds_name = f"_wall_neg_{cls.lower().replace(' ', '_')}"
            # Remove any stale session dataset
            if fo.dataset_exists(ds_name):
                fo.delete_dataset(ds_name)

            dataset = foz.load_zoo_dataset(
                "open-images-v7",
                split="validation",
                label_types=["detections"],
                classes=[cls],
                max_samples=per_class,
                dataset_name=ds_name,
                shuffle=True,
            )

            for sample in dataset:
                src = Path(sample.filepath)
                dst = temp_dir / src.name
                if not dst.exists():
                    shutil.copy2(src, dst)
                    all_downloaded.append(dst)

            fo.delete_dataset(ds_name)
            print(f"  [{cls}] → {min(per_class, len(dataset))} images")

        except Exception as e:
            print(f"  [{cls}] failed: {e}")

    if not all_downloaded:
        print("\n❌ No images downloaded. Check your internet connection.")
        return

    print(f"\nTotal downloaded: {len(all_downloaded)} images")

    # ── Deduplicate & trim to target count ──
    seen = set()
    unique = []
    for p in all_downloaded:
        if p.name not in seen:
            seen.add(p.name)
            unique.append(p)

    random.seed(42)
    random.shuffle(unique)
    selected = unique[:count]
    print(f"Using {len(selected)} unique images (limit={count})")

    # ── Split 85% train / 15% val ──
    split = int(len(selected) * 0.85)
    train_imgs = selected[:split]
    val_imgs   = selected[split:]

    train_img_dir = dataset_dir / "train" / "images"
    train_lbl_dir = dataset_dir / "train" / "labels"
    val_img_dir   = dataset_dir / "val"   / "images"
    val_lbl_dir   = dataset_dir / "val"   / "labels"

    for d in [train_img_dir, train_lbl_dir, val_img_dir, val_lbl_dir]:
        d.mkdir(parents=True, exist_ok=True)

    def add_split(imgs, img_dir, lbl_dir, name):
        for img in imgs:
            dst = img_dir / img.name
            if not dst.exists():
                shutil.copy2(img, dst)
            # Empty label = background (no detections)
            lbl = lbl_dir / (img.stem + ".txt")
            lbl.touch(exist_ok=True)
        print(f"  {name}: {len(imgs)} negative images added")

    print("\nMerging into YOLO dataset …")
    add_split(train_imgs, train_img_dir, train_lbl_dir, "train")
    add_split(val_imgs,   val_img_dir,   val_lbl_dir,   "val")

    # ── Clear YOLO scan caches ──
    print("\nClearing YOLO dataset caches …")
    clear_yolo_caches(dataset_dir)

    # ── Cleanup temp ──
    print("Cleaning temp directory …")
    shutil.rmtree(temp_dir, ignore_errors=True)

    print(f"\n✅ Done!  {len(train_imgs)} train + {len(val_imgs)} val wall negatives added.")
    print("   Re-run finetune_nano.py to train on the updated dataset.\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Add wall/building negative samples to the YOLO dataset.")
    parser.add_argument("--count",   type=int, default=200,          help="Total number of negative images to add")
    parser.add_argument("--dataset", type=str, default="../dataset", help="Path to the YOLO dataset root")
    args = parser.parse_args()

    script_dir   = Path(__file__).resolve().parent
    dataset_path = (script_dir / args.dataset).resolve()

    prepare_wall_negatives(args.count, dataset_path)
