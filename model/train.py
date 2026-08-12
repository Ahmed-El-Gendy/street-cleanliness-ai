import argparse
import os
import shutil
from pathlib import Path

# Force CUDA launches to be synchronous for detailed error trace
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
# Avoid hard stop on older CPUs that miss advanced SIMD features.
os.environ.setdefault("POLARS_SKIP_CPU_CHECK", "1")

import torch
import yaml

from ultralytics import YOLO


def select_device(preferred: str) -> str:
    if preferred.lower() != "auto":
        return preferred
    return "0" if torch.cuda.is_available() else "cpu"


def verify_dataset_yaml(yaml_path: Path):
    print(f"Verifying dataset YAML integrity: {yaml_path}")
    if not yaml_path.exists():
        raise FileNotFoundError(f"Dataset YAML file does not exist: {yaml_path}")
        
    with open(yaml_path, "r") as f:
        data = yaml.safe_load(f)
        
    if "names" not in data:
        raise ValueError(f"Invalid dataset YAML: 'names' key is missing in {yaml_path}")
        
    names_mapping = data["names"]
    print("Dataset YAML integrity check PASSED.")
    print(f"Active class names mapping: {names_mapping}")
    print("Empty annotations will be safely treated as background (negative samples).")
    return names_mapping


def check_dataset_balance(yaml_path: Path):
    if not yaml_path.exists():
        return
    with open(yaml_path, "r") as f:
        data = yaml.safe_load(f)
    
    dataset_root = Path(data.get("path", yaml_path.parent))
    train_images_dir = dataset_root / data.get("train", "train/images")
    val_images_dir = dataset_root / data.get("val", "val/images")
    
    train_labels_dir = train_images_dir.parent / "labels"
    val_labels_dir = val_images_dir.parent / "labels"
    
    def count_samples(images_dir, labels_dir):
        if not images_dir.exists():
            return 0, 0
        img_extensions = {".jpg", ".jpeg", ".png", ".bmp"}
        images = [f for f in images_dir.iterdir() if f.suffix.lower() in img_extensions]
        
        positives = 0
        negatives = 0
        
        for img in images:
            lbl_path = labels_dir / (img.stem + ".txt")
            if lbl_path.exists() and lbl_path.stat().st_size > 0:
                positives += 1
            else:
                negatives += 1
        return positives, negatives

    print("\n=== Dataset Balance Statistics ===")
    for name, img_dir, lbl_dir in [("Train", train_images_dir, train_labels_dir), 
                                   ("Val", val_images_dir, val_labels_dir)]:
        pos, neg = count_samples(img_dir, lbl_dir)
        total = pos + neg
        pct_pos = (pos / total * 100) if total > 0 else 0
        pct_neg = (neg / total * 100) if total > 0 else 0
        print(f"  {name} Split: Total={total} | Positive={pos} ({pct_pos:.1f}%) | Negative/Background={neg} ({pct_neg:.1f}%)")
        if total > 0 and pos == 0:
            print(f"  WARNING: {name} split contains 0 positive samples! Training will cause catastrophic forgetting (model collapse) without layer freezing.")
    print("==================================\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train street cleanliness YOLO model")
    parser.add_argument("--model", default="yolov8m.pt", help="Base YOLO model")
    parser.add_argument("--data", default="../data/dataset.yaml", help="Path to dataset yaml")
    parser.add_argument("--epochs", type=int, default=30, help="Training epochs")
    parser.add_argument("--imgsz", type=int, default=768, help="Image size")
    parser.add_argument("--batch", type=int, default=8, help="Batch size")
    parser.add_argument("--workers", type=int, default=2, help="Number of dataloader workers")
    parser.add_argument("--device", default="auto", help="auto, cpu, 0, 0,1...")
    parser.add_argument("--name", default="street-cleanliness", help="Run name")
    parser.add_argument("--project", default="../runs", help="Run output directory")
    parser.add_argument("--freeze", type=int, default=10, help="Number of layers to freeze")
    parser.add_argument("--lr0", type=float, default=0.0005, help="Initial learning rate")
    parser.add_argument("--resume", action="store_true", help="Resume training from last checkpoint")
    args = parser.parse_args()

    dataset_path = Path(args.data).resolve()
    
    # Dataset YAML integrity check
    verify_dataset_yaml(dataset_path)
    
    # Dataset Balance Check
    check_dataset_balance(dataset_path)

    device = select_device(args.device)
    if args.device == "auto" and device == "cpu":
        print("CUDA not available. Falling back to CPU training.")

    print(f"Using dataset: {dataset_path}")
    print(f"Using device: {device}")

    # Resolve resume checkpoint path if requested
    checkpoint_path = None
    model_loaded_for_resume = False
    if args.resume:
        checkpoint_candidates = [
            Path(__file__).resolve().parent.parent / "runs" / "runs" / args.name / "weights" / "last.pt",
            Path("runs/runs/street-cleanliness/weights/last.pt").resolve(),
            (Path(args.project) / "runs" / args.name / "weights" / "last.pt").resolve(),
        ]
        for cand in checkpoint_candidates:
            if cand.exists():
                checkpoint_path = cand
                break
        
        if checkpoint_path is not None:
            print(f"Resuming training from checkpoint: {checkpoint_path}")
            model = YOLO(str(checkpoint_path))
            model_loaded_for_resume = True
        else:
            print("Warning: '--resume' specified but checkpoint 'last.pt' was not found in candidates. Starting fresh.")
            model = YOLO(args.model)
    else:
        model = YOLO(args.model)

    if model_loaded_for_resume:
        results = model.train(
            resume=True,
            batch=args.batch,  # Allow overriding batch size (e.g. reduce batch size to avoid VRAM crash)
            device=device,
            amp=False,         # Disable AMP to prevent CUDA illegal memory access on Quadro M2200
            workers=args.workers, # Set explicit dataloader workers
        )
    else:
        results = model.train(
            data=str(dataset_path),
            epochs=args.epochs,
            imgsz=args.imgsz,
            device=device,
            batch=args.batch,
            workers=args.workers,
            project=args.project,
            name=args.name,
            exist_ok=True,
            lr0=args.lr0,
            freeze=args.freeze,
            hsv_h=0.015,
            hsv_s=0.7,
            hsv_v=0.4,
            degrees=10.0,
            translate=0.1,
            scale=0.5,
            shear=2.0,
            fliplr=0.5,
            mosaic=0.2,
            flipud=0.0,
            amp=False,         # Disable AMP to prevent CUDA illegal memory access on Quadro M2200
        )

    save_dir = Path(results.save_dir)
    best_weights = save_dir / "weights" / "best.pt"
    print(f"Training finished. Best weights: {best_weights}")

    # Automated Deployment Post-Training
    deploy_dir = Path(__file__).resolve().parent.parent / "Trash_AI_Model_V2_Medium"
    deploy_path = deploy_dir / "graduation_model_best.pt"
    deploy_dir.mkdir(parents=True, exist_ok=True)
    
    if best_weights.exists():
        print(f"Deploying best model weights to: {deploy_path}")
        shutil.copy2(best_weights, deploy_path)
        print("Model deployment completed successfully.")
    else:
        print(f"Warning: Best weights file not found at {best_weights}. Deployment skipped.")

    # Validation Reporting on custom classes
    print("Running validation using the newly deployed weights...")
    try:
        val_model = YOLO(str(deploy_path if deploy_path.exists() else best_weights))
        val_results = val_model.val(data=str(dataset_path), device=device, verbose=False)
        print("\n=== Custom Trash Class Metrics Report ===")
        if hasattr(val_results, 'box'):
            box_metrics = val_results.box
            import numpy as np
            for i, class_name in val_model.names.items():
                ap50 = box_metrics.maps[i] if i < len(box_metrics.maps) else 0.0
                p = box_metrics.p[i] if i < len(box_metrics.p) else 0.0
                r = box_metrics.r[i] if i < len(box_metrics.r) else 0.0
                
                f1_val = 0.0
                if hasattr(box_metrics, 'f1') and box_metrics.f1 is not None:
                    f1 = box_metrics.f1
                    if isinstance(f1, (list, np.ndarray)) and np.ndim(f1) > 0:
                        if i < len(f1):
                            curve = f1[i]
                            if isinstance(curve, (list, np.ndarray)) and np.ndim(curve) > 0:
                                f1_val = float(np.max(curve)) if len(curve) > 0 else 0.0
                            else:
                                f1_val = float(curve)
                    else:
                        f1_val = float(f1)
                
                print(f"  Class '{class_name}' ({i}):")
                print(f"    Precision: {p:.4f}")
                print(f"    Recall:    {r:.4f}")
                print(f"    Max F1:    {f1_val:.4f}")
                print(f"    AP@50:     {ap50:.4f}")
        print("==========================================\n")
    except Exception as val_exc:
        print(f"Validation step failed/skipped: {val_exc}")

    # Export formats
    export_model = YOLO(str(deploy_path if deploy_path.exists() else best_weights))

    print("Exporting ONNX...")
    export_model.export(format="onnx")

    print("Exporting TFLite...")
    try:
        export_model.export(format="tflite")
    except Exception as exc:
        print(f"TFLite export skipped: {exc}")


if __name__ == "__main__":
    main()