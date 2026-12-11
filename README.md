# Retina DR Screening Support

A Python desktop application for fundus-image quality assessment and five-class
diabetic retinopathy screening. It is intended as a clinician-reviewed aid, not
as an autonomous diagnostic system.

## Project layout

```text
aptos_model.onnx
aptos_model.onnx.data       # Only needed if the ONNX export uses external weights
best_aptos_efficientnet.pth # PyTorch EfficientNet-B0 weights for Grad-CAM
model_config.json
requirements.txt
src/dr_app/
  __main__.py               # Desktop application entry point
  inference.py              # ONNX Runtime loading, preprocessing, and grading
  inference_engine.py       # Offline API helpers and APTOS label verification
  explainability.py         # EfficientNet-B0 Grad-CAM generation
  quality.py                # Quality checks and borderline enhancement
  reporting.py              # HTML and text screening summaries
  gui/main_window.py        # PyQt6 desktop workflow
tests/test_backend.py
```

## Run

Use Python 3.10 or newer. From the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:PYTHONPATH = "src"
python -m dr_app
```

The app loads `aptos_model.onnx` and `model_config.json` from the project root.
The `output_index_to_grade` setting in `model_config.json` maps ONNX output
indices to clinical grades; this project is configured for reversed output order
(`4, 3, 2, 1, 0`). Confirm this mapping against labeled validation examples for
the exact exported model before clinical use.
After each screening, it uses `best_aptos_efficientnet.pth` to generate an
optional Grad-CAM overlay for the predicted class. The checkpoint must be the
same trained model as the ONNX export; the app withholds the overlay if the
checkpoint predicts a different class. PyTorch and torchvision are required for
Grad-CAM, while ONNX screening remains available if explanation generation
fails.
If the ONNX file references external tensor weights, place the corresponding
sidecar (commonly `aptos_model.onnx.data`) beside the model. The UI remains
available when model loading fails, reports the error, and disables grading.
Image quality checks and report export remain available.

## Workflow

1. Select a fundus image; the app displays the scan and performs quality checks.
2. Rejected scans are not staged and show recapture feedback. Borderline scans
   are enhanced for inference, while the original is retained for preview.
3. Run screening to show the predicted DR stage and stage probabilities.
   The five stages are No DR, Mild NPDR, Moderate NPDR, Severe NPDR, and
   Proliferative DR. The report lists each model-estimated stage probability
   from highest to lowest.
4. Referable DR means Stage 2 or worse: Moderate NPDR, Severe NPDR, or
   Proliferative DR. The app reports the combined probability of those stages.
5. Review the displayed Grad-CAM overlay for approximate regions
   influencing the predicted class.
6. Generate an HTML or PDF report for clinician review. Both formats include
   the original image and any available CLAHE and Grad-CAM visuals.

## Safety and validation

The default image-quality thresholds are starting values only. Validate them
against the intended camera, patient population, and acquisition workflow.
Validate the ONNX preprocessing, output semantics, and model performance in the
intended deployment environment before any clinical use. Report language is
informational and does not replace local clinical governance or clinician
judgment. Grad-CAM is an approximate model visualization, not a causal
explanation or diagnostic finding. Do not enter identifiable patient data unless the workstation and
workflow are approved for handling it.

Run backend tests from the project root:

```powershell
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -v
```

Use `dr_app.inference_engine.verify_prediction(image_path, csv_path="train.csv")`
to compare an APTOS image's CSV diagnosis against local inference and print each
class probability. It matches the image's filename stem to the CSV `id_code`.
