import fiftyone as fo
import fiftyone.zoo as foz

print("Loading test COCO dataset...")
try:
    dataset = foz.load_zoo_dataset(
        "coco-2017",
        split="validation",
        label_types=["detections"],
        classes=["car", "stop sign", "traffic light"],
        max_samples=10
    )
    print(f"Success! Loaded {len(dataset)} samples from COCO.")
except Exception as e:
    print(f"Error loading COCO: {e}")
