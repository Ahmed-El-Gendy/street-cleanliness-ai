"""
finetune_nano.py
Fine-tunes the street-trained YOLOv8 Nano model on our 6-class trash
dataset + wall-negative hard negatives, using a frozen backbone to
preserve pretrained street features while adapting the detection head.

Strategy:
  Start from  : model/runs/runs/street-cleanliness-check/weights/best.pt
  freeze=10   : Lock backbone layers 0-9 (edge / shape detectors kept)
  epochs=30   : Fine-tuning converges fast
  lr0=0.0002  : Low LR for gentle weight updates (avoid forgetting)
  amp=False   : Required on Maxwell-era GPUs (Quadro M2200)
  Output      : runs/runs/street-cleanliness-v3/weights/best.pt

Usage:
    cd "D:/Study/Colege project"
    backend/.venv/Scripts/python.exe model/finetune_nano.py
"""

import sys
import time
from pathlib import Path

# ── Patch ultralytics NMS to avoid Maxwell GPU crash ────────────────
def patch_nms():
    try:
        import ultralytics.utils.nms as _nms_mod
        import torch

        if getattr(_nms_mod, "_original_nms", None) is not None:
            return  # already patched

        _orig = _nms_mod.non_max_suppression

        def patched_nms(prediction, *args, **kwargs):
            device = None
            if isinstance(prediction, torch.Tensor):
                device = prediction.device
                prediction = prediction.cpu()
            result = _orig(prediction, *args, **kwargs)
            if device is not None:
                result = [r.to(device) if isinstance(r, torch.Tensor) else r for r in result]
            return result

        _nms_mod._original_nms = _orig
        _nms_mod.non_max_suppression = patched_nms

        import ultralytics.models.yolo.detect.predict as pred_mod
        if hasattr(pred_mod, "non_max_suppression"):
            pred_mod.non_max_suppression = patched_nms
        import ultralytics.engine.predictor as ep
        if hasattr(ep, "non_max_suppression"):
            ep.non_max_suppression = patched_nms

        print("[NMS Patch] Applied Maxwell GPU fix")
    except Exception as e:
        print(f"[NMS Patch] Warning: {e}")


# ── Paths ─────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
WEIGHTS      = PROJECT_ROOT / "model" / "runs" / "runs" / "street-cleanliness-check" / "weights" / "best.pt"
DATA_YAML    = PROJECT_ROOT / "data" / "dataset.yaml"
OUTPUT_DIR   = PROJECT_ROOT / "runs" / "runs"
RUN_NAME     = "street-cleanliness-v3"


# ── REQUIRED on Windows: all training logic inside __main__ ──────────
if __name__ == "__main__":
    patch_nms()

    from ultralytics import YOLO

    # Sanity checks
    if not WEIGHTS.exists():
        print(f"\nERROR: Weights not found: {WEIGHTS}")
        print("   Make sure the original Nano model is present.")
        sys.exit(1)

    if not DATA_YAML.exists():
        print(f"\nERROR: dataset.yaml not found: {DATA_YAML}")
        sys.exit(1)

    print(f"\n{'='*60}")
    print(" YOLOV8 NANO FINE-TUNING - STREET CLEANLINESS V3")
    print(f"{'='*60}")
    print(f"  Base weights : {WEIGHTS}")
    print(f"  Dataset      : {DATA_YAML}")
    print(f"  Output       : {OUTPUT_DIR / RUN_NAME}")
    print(f"{'='*60}\n")

    model = YOLO(str(WEIGHTS))

    t0 = time.time()
    results = model.train(
        data       = str(DATA_YAML),

        # Transfer learning
        freeze     = 10,          # Freeze backbone (layers 0-9), train neck+head
        pretrained = True,

        # Training schedule
        epochs     = 30,
        patience   = 15,
        batch      = 4,

        # Learning rate
        optimizer  = "Adam",
        lr0        = 0.0002,
        lrf        = 0.01,
        momentum   = 0.937,
        weight_decay = 0.0005,
        warmup_epochs = 2.0,

        # Image size & GPU
        imgsz      = 640,
        device     = "0",
        workers    = 2,
        amp        = False,       # REQUIRED: Maxwell GPU NMS patch only works with amp=False

        # Augmentation (moderate — data is already street-domain)
        mosaic     = 0.3,
        mixup      = 0.0,
        copy_paste = 0.0,
        hsv_h      = 0.015,
        hsv_s      = 0.5,
        hsv_v      = 0.3,
        degrees    = 5.0,
        translate  = 0.1,
        scale      = 0.4,
        shear      = 1.0,
        flipud     = 0.0,
        fliplr     = 0.5,
        erasing    = 0.3,

        # Output
        project    = str(OUTPUT_DIR),
        name       = RUN_NAME,
        exist_ok   = True,
        save       = True,
        plots      = True,
        verbose    = True,

        # Validation
        val        = True,
        iou        = 0.7,
    )

    elapsed = time.time() - t0
    print(f"\n{'='*60}")
    print(f" Training complete in {elapsed/60:.1f} minutes")
    print(f"{'='*60}")

    best_pt = OUTPUT_DIR / RUN_NAME / "weights" / "best.pt"
    if best_pt.exists():
        print(f"\nFine-tuned model saved to:\n   {best_pt}")
        print("\nTo use it in the backend, update app.py:")
        print(f"   TRASH_MODEL_PATH = Path(r\"{best_pt}\")")
    else:
        print("\nWARNING: best.pt not found - check training logs above.")

    print()
