# run_full_pipeline.ps1

$ErrorActionPreference = "Stop"

function Run-Step {
	param(
		[string]$Title,
		[scriptblock]$Action
	)

	Write-Host "`n$Title"
	& $Action
	if ($LASTEXITCODE -ne 0) {
		throw "Step failed with exit code $LASTEXITCODE: $Title"
	}
}

try {
	$root = Split-Path -Parent $MyInvocation.MyCommand.Path
	Set-Location $root

	$pythonExe = Join-Path $root ".venv\Scripts\python.exe"
	if (-not (Test-Path $pythonExe)) {
		throw "Python virtual environment not found at $pythonExe"
	}

	Run-Step "Step 1: Downloading/Resuming TACO images" {
		Set-Location (Join-Path $root "data\TACO")
		& $pythonExe download.py
		Set-Location $root
	}

	Run-Step "Step 2: Building YOLO dataset (COCO -> YOLO labels)" {
		Set-Location (Join-Path $root "data")
		& $pythonExe prepare_yolo_dataset.py
		Set-Location $root
	}

	Run-Step "Step 3: Training model (auto device: GPU if available else CPU)" {
		Set-Location (Join-Path $root "model")
		& $pythonExe train.py --device auto --epochs 100 --data ../data/dataset.yaml
		Set-Location $root
	}

	Write-Host "`n============================="
	Write-Host "TRAINING PIPELINE COMPLETE"
	Write-Host "Artifacts are under runs/street-cleanliness and model export folders."
	Write-Host "============================="
	exit 0
}
catch {
	Write-Error $_
	Write-Host "`nPipeline failed. Fix the above error and re-run run_full_pipeline.ps1"
	exit 1
}
