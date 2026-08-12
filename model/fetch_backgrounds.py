import os
import sys
import shutil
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

def download_backgrounds(output_dir: Path, max_samples: int = 150):
    print(f"Fetching {max_samples} background street scenes from Open Images V7...")
    
    # We fetch from the 'validation' split as it contains sufficient street scenes 
    # and has a much smaller metadata index, speeding up initialization.
    dataset = foz.load_zoo_dataset(
        "open-images-v7",
        split="validation",
        label_types=[],  # Empty list downloads only images, no annotations!
        classes=["Building", "Traffic sign", "Road"],
        max_samples=max_samples,
        shuffle=True,
        seed=42
    )
    
    print(f"Copying downloaded images to local directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    copied_count = 0
    for sample in dataset.iter_samples():
        src_path = Path(sample.filepath)
        dst_path = output_dir / src_path.name
        shutil.copy2(src_path, dst_path)
        copied_count += 1
        
    print(f"Successfully saved {copied_count} background images to {output_dir}.")
    
    # Clean up the local FiftyOne database record
    dataset.delete()

if __name__ == "__main__":
    script_dir = Path(__file__).resolve().parent
    temp_output = script_dir / "temp_backgrounds"
    download_backgrounds(temp_output, max_samples=150)
