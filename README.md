# Auto US QA: U-Net dropout research

Train a physics-informed U-Net to locate persistent ultrasound probe dropout and estimate its width, depth and displayed intensity deficit.

## Run locally (Windows PowerShell)

Install Python 3.10–3.13 and Git first. For a new checkout:

```powershell
git clone https://github.com/SamJButler94/auto-us-qa.git
cd auto-us-qa
winget install --id UB-Mannheim.TesseractOCR --exact
$env:Path += ";C:\Program Files\Tesseract-OCR"
tesseract --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install torch
```

For an NVIDIA GPU, use the CUDA installation command from the [PyTorch selector](https://pytorch.org/get-started/locally/) instead of the last line (replace `pip` with `.\.venv\Scripts\python.exe -m pip`). Verify CUDA:

```powershell
.\.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available())"
```

Run the full dataset preparation, training and evaluation:

```powershell
.\.venv\Scripts\python.exe -m development.run --accept-noncommercial
```

Rerun the same command to resume. If opening a new terminal, repeat the PATH command. Results: `../unet-model`.

## When training has finished

Wait for the training command to finish successfully. Check that `development/medians/Complete.json` and the following files in `../unet-model` exist: `model.pt`, `checkpoint.pt`, `trace.json`, `cases.csv`, `metrics.json`.

From the `auto-us-qa` folder in PowerShell, insert a USB memory stick (replace `E:` with its actual drive letter):

```powershell
$destination = "E:\Auto-US-QA-results"
New-Item -ItemType Directory -Force -Path $destination
Copy-Item ..\unet-model -Destination $destination -Recurse
Copy-Item .\development\medians -Destination $destination -Recurse
Copy-Item .\settings.json -Destination $destination
git rev-parse HEAD | Set-Content "$destination\commit.txt"
```

Check the copied files before safely ejecting the drive. Return this folder to Sam. Do not copy the raw DICOM files, `monai-cache` or `.venv`. The checkpoint allows training to resume with the original median data and settings. Keep the original files until the transfer is verified.

For initial review, share `metrics.json`, `cases.csv`, `trace.json`, `medians/Complete.json` and `commit.txt`. Keep the full trained model, checkpoint and medians for subsequent analysis. Review median images and metadata (which may contain scanner/probe identifiers) before sharing outside the research team; do not commit them or the model files to the public repository. Retain the MONAI attribution and noncommercial-use restrictions.

## Method and outputs

The preparation stage visits every indexed MONAI study archive without sampling quotas or size caps. It downloads one archive into RAM and processes individual DICOMs using the existing geometry checks. Only eligible single-frame B-mode linear/curved images contribute; rejected files and cine objects are counted. The temporary processed-array SQLite cache is outside the repository in `../monai-cache`; rerunning resumes completed studies. Allow several GB of disk space for this cache and sufficient RAM for the largest archive. After successful export it can be removed manually.

Medians are generated from non-overlapping batches of 100 compatible images per scanner/probe group, using the dominant compatible aperture and physical depth calibration. The output (`development/medians`) comprises PNG previews, numerical NPZ arrays preserving missing values and geometry JSON with hashed study provenance. The full source dataset is processed, but incomplete batches and rejected images do not contribute. Review all median exports before sharing. MONAI Development Team, [dataset source](https://registry.opendata.aws/clinical-ultrasound-image-data/), CC BY-NC 4.0. Do not upload source DICOMs or the cache.

To run stages separately: `python -m development.prepare_monai --accept-noncommercial` followed by `python -m development.train_dropout`.

Training defaults to 12,500 steps × 4 examples (50,000 dynamically generated examples). Independent scanner-model and study groups are reserved for validation and testing, with no scanner identity supplied to the network. Broad and edge defects are oversampled; true synthetic negatives include distal shadows. Unlabelled regions of real backgrounds are not treated as normal. Separate tracing parameters are tuned on validation cases only. Outputs in `../unet-model`: model.pt, checkpoint.pt, trace.json, cases.csv and metrics.json (including width, depth, intensity deficit, paired recovery and edge/broad strata).

Rerun the same training command to resume from the last checkpoint; increasing --steps extends training. Use --device cpu or --device cuda to explicitly select hardware. 

This is research software. Simulations model displayed B-mode intensity loss, not acoustic attenuation. Native fault status is unknown; clinical specificity requires independently verified probe condition.
