# Indian ID Validator — Setup, Error Analysis & Fix Report

**Environment:** Windows, Virtual Environment `indianId` (`Python 3.13.11`)  
**Verified Command:** `D:\indian-id-validator\indianId\Scripts\python.exe inference.py samples/aadhaar_front.jpg --output-json detected_aadhaar.json` (Exit Code: `0`)

---

## 1. Summary of Problems Found

When setting up and running the project in the `indianId` virtual environment (`Python 3.13.11`), two categories of issues occurred:

1. **Dependency Installation Failure (`requirements.txt`)**: `numpy==1.24.4` has no pre-built wheel for Python 3.13 (`cp313`), causing `pip` to attempt a source build that failed with `BackendUnavailable: Cannot import 'setuptools.build_meta'`.
2. **PaddleOCR 3.x & PaddlePaddle 3.3.1 Runtime Incompatibilities (`inference.py`)**: Uncapped `paddleocr>=2.6.0` and `paddlepaddle>=2.6.0` installed `paddleocr 3.8.0` and `paddlepaddle 3.3.1`, whose initialization arguments, inference method, output schema, and CPU oneDNN/PIR execution differed from the legacy PaddleOCR 2.x code in `inference.py`.

---

## 2. Detailed Changes: What Was Done, Why, and What Breaks Without It

### Change 1: Update Python 3.13 Dependency Constraints in `requirements.txt`

- **What was changed:**
  - `numpy==1.24.4` → `numpy>=2.0.0`
  - `pandas==2.2.2` → `pandas>=2.2.3`
- **Why:**
  - The `indianId` virtual environment runs **Python 3.13.11**. `numpy 1.24.4` only provides pre-built wheels up to Python 3.11. Because no `cp313` wheel existed, `pip` downloaded `numpy-1.24.4.tar.gz` and tried to build it from source, which failed with `BackendUnavailable: Cannot import 'setuptools.build_meta'` (and NumPy 1.24.4 does not support Python 3.13's C-API/removed `distutils` anyway).
  - Updating the constraints allowed `pip` to resolve pre-built Python 3.13 wheels (`numpy-2.3.5` and `pandas-3.1.2`) alongside `ultralytics-8.4.231`, `paddleocr-3.8.0`, `paddlepaddle-3.3.1`, `opencv-python-5.1.0.95`, `torch-2.15.0`, and `matplotlib-3.11.2`.
- **What breaks if not done:**
  - `pip install -r requirements.txt` crashes during dependency resolution / metadata preparation and refuses to install any packages into `indianId`.

---

### Change 2: Update `PaddleOCR` Initialization in `inference.py` (Line 27)

- **What was changed:**
  ```python
  # Before
  OCR = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)

  # After
  OCR = PaddleOCR(use_textline_orientation=True, lang="en", enable_mkldnn=False)
  ```
- **Why:**
  1. `show_log` was removed in `paddleocr 3.x`.
  2. `use_angle_cls` is deprecated in `paddleocr 3.8.0` in favor of `use_textline_orientation`.
  3. `enable_mkldnn=False` disables oneDNN/MKL-DNN execution on CPU in `paddlepaddle 3.3.1`.
- **What breaks if not done:**
  - Keeping `show_log=False` raises **`ValueError: Unknown argument: show_log`** immediately when `inference.py` starts.
  - Keeping `use_angle_cls=True` triggers a **`DeprecationWarning`** and will fail in future PaddleOCR releases.
  - Omitting `enable_mkldnn=False` causes `PP-OCRv6_medium_det` to crash on CPU with:
    `NotImplementedError: (Unimplemented) ConvertPirAttribute2RuntimeAttribute not support [pir::ArrayAttribute<pir::DoubleAttribute>] (at ..\paddle\fluid\framework\new_executor\instruction\onednn\onednn_instruction.cc:118)`.

---

### Change 3: Update `OCR.predict()` Call & Result Parsing in `inference.py` (Lines 174–211)

- **What was changed:**
  - Replaced `OCR.ocr(black_canvas, cls=True)` with `OCR.predict(black_canvas)`.
  - Updated result parsing to read PaddleOCR 3.x `OCRResult` dict-like objects (`rec_texts` for recognized strings and `rec_boxes` for `[x1, y1, x2, y2]` bounding boxes), while keeping a fallback branch for legacy PaddleOCR 2.x nested-list output.
- **Why:**
  - In `paddleocr 3.8.0`, `PaddleOCR.ocr()` is deprecated and wraps `self.predict(img, **kwargs)`.
  - `predict()` does not accept `cls=True`, and it returns a list of `OCRResult` objects (containing keys such as `rec_texts`, `rec_scores`, `rec_boxes`, `rec_polys`) instead of the old PaddleOCR 2.x `[[[box, (text, score)], ...]]` nested-list format.
- **What breaks if not done:**
  - Passing `cls=True` to `OCR.ocr(black_canvas, cls=True)` forwards `cls=True` to `predict()`, which fails with **`TypeError`** (unexpected keyword argument `'cls'`).
  - Even without `cls=True`, iterating `OCRResult` with `for word_info in line: word_info[1][0]` iterates over dictionary string keys (e.g. `'input_path'`, `'page_index'`) instead of extracted text, producing corrupted text and `IndexError`/`TypeError` when drawing bounding boxes.

---

## 3. End-to-End Verification Results

### 3.1 Dependency Installation
Command:
```powershell
& "D:\indian-id-validator\indianId\Scripts\python.exe" -m pip install -r requirements.txt
```
- **Result:** Exited with code `0` — all packages installed cleanly into `indianId`.

### 3.2 Inference Execution
Command:
```powershell
& "D:\indian-id-validator\indianId\Scripts\python.exe" inference.py samples/aadhaar_front.jpg --output-json detected_aadhaar.json
```
- **Result:** Exited with code `0`.
- **Classification:** `aadhar_front` (`confidence: 1.00`)
- **Detected Fields & Extracted Text (`detected_aadhaar.json`):**
  ```json
  {
      "Aadhaar": "XXXX XXXX XXXX",
      "Gender": "MALE",
      "Name": "John Doe",
      "DOB": "DD/MM/YYYY"
  }
  ```

---

## 4. How to Run in `indianId` Going Forward

Activate the `indianId` virtual environment (or call its Python executable directly):

```powershell
# Activate venv (PowerShell)
.\indianId\Scripts\Activate.ps1

# Run inference on a sample image
python inference.py samples/aadhaar_front.jpg --output-json detected_aadhaar.json

# Optional: run with matplotlib visualization windows
python inference.py samples/aadhaar_front.jpg --verbose --output-json detected_aadhaar.json
```
