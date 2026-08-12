import fiftyone as fo
import fiftyone.zoo as foz
from pathlib import Path

classes = ["Bottle", "Tin can", "Plastic bag", "Cup", "Box"]

print("Checking validation split...")
val_dataset = foz.load_zoo_dataset(
    "open-images-v7",
    split="validation",
    label_types=["detections"],
    classes=classes,
    max_samples=400,
    shuffle=True,
    seed=42
)
print(f"Validation split sample count: {len(val_dataset)}")

print("Checking test split...")
test_dataset = foz.load_zoo_dataset(
    "open-images-v7",
    split="test",
    label_types=["detections"],
    classes=classes,
    max_samples=400,
    shuffle=True,
    seed=42
)
print(f"Test split sample count: {len(test_dataset)}")
