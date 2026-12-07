# Auto US QA: U-Net dropout research

Train a physics-informed U-Net to locate persistent ultrasound probe dropout and estimate its width, depth and displayed intensity deficit.

## Run locally (Windows Command Prompt)

Install 64-bit Python 3.12, Git and the latest NVIDIA graphics driver first. For a new checkout:

```cmd
git clone https://github.com/SamJButler94/auto-us-qa.git
cd auto-us-qa
winget install --id UB-Mannheim.TesseractOCR --exact
set "PATH=%PATH%;C:\Program Files\Tesseract-OCR"
tesseract --version
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### NVIDIA GPU (CUDA)

Install the CUDA 12.8 build of PyTorch ([official PyTorch instructions](https://pytorch.org/get-started/previous-versions/)). A separate CUDA Toolkit installation is not required.

```cmd
nvidia-smi
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
```

Verify GPU convolution and backpropagation before downloading the dataset:

```cmd
.\.venv\Scripts\python.exe -c "import torch; assert torch.version.cuda and torch.cuda.is_available(); print(torch.cuda.get_device_name(0)); m=torch.nn.Conv2d(1,8,3).cuda(); m(torch.rand(2,1,80,256,device='cuda')).mean().backward(); torch.cuda.synchronize(); print('GPU test passed')"
```

If installation or the GPU test fails, stop and report the error. An older NVIDIA GPU may require a different PyTorch/CUDA build.

Run the full dataset preparation, training and evaluation:

```cmd
.\.venv\Scripts\python.exe -m development.run --accept-noncommercial --device cuda
```

Rerun the same command to resume. If opening a new terminal, repeat the PATH command. Results: `../unet-model`.

## When training has finished

Once training has finished successfully, use Windows File Explorer to copy the following to a USB memory stick:

- The entire `unet-model` folder (next to the `auto-us-qa` folder).
- The entire `medians` folder (inside `auto-us-qa/development`).
- `settings.json` (inside `auto-us-qa`).

Check that `unet-model` contains `model.pt`, `checkpoint.pt`, `trace.json`, `cases.csv` and `metrics.json`, and that `medians` contains `Complete.json`. Safely eject the USB stick and return it to Sam. Keep the originals until the transfer has been checked.

Do not copy `monai-cache`, `.venv` or raw DICOM files. Do not upload results to the public repository; review median images and metadata before sharing outside the research team. The [MONAI dataset](https://registry.opendata.aws/clinical-ultrasound-image-data/) is licensed under CC BY-NC 4.0.
