"""Convenience entry points for offline DR inference and prediction checks."""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from .inference import InferenceEngine, Prediction, UngradableImageError
from .quality import load_fundus_image

__all__ = [
    "InferenceEngine",
    "Prediction",
    "UngradableImageError",
    "create_gradcam_overlay",
    "verify_prediction",
]


def create_gradcam_overlay(
    image_bgr: NDArray[np.uint8],
    heatmap: NDArray[np.float32],
    heatmap_weight: float = 0.45,
) -> NDArray[np.uint8]:
    """Blend a normalized Grad-CAM map over its corresponding BGR fundus image."""
    if (
        not isinstance(image_bgr, np.ndarray)
        or image_bgr.dtype != np.uint8
        or image_bgr.ndim != 3
        or image_bgr.shape[2] != 3
        or image_bgr.size == 0
    ):
        raise ValueError("Expected a non-empty uint8 BGR image with shape (height, width, 3).")
    if (
        not isinstance(heatmap, np.ndarray)
        or heatmap.ndim != 2
        or heatmap.shape != image_bgr.shape[:2]
        or not np.all(np.isfinite(heatmap))
    ):
        raise ValueError("Expected a finite 2D heatmap matching the input image dimensions.")
    if not 0.0 <= heatmap_weight <= 1.0:
        raise ValueError("heatmap_weight must be between 0 and 1.")

    color_map = cv2.applyColorMap(
        np.rint(np.clip(heatmap, 0.0, 1.0) * 255).astype(np.uint8),
        cv2.COLORMAP_JET,
    )
    return cv2.addWeighted(image_bgr, 1.0 - heatmap_weight, color_map, heatmap_weight, 0)


def verify_prediction(
    image_path: str | Path,
    csv_path: str | Path = "train.csv",
) -> Prediction:
    """Compare an image's APTOS CSV label with local inference and print scores."""
    image_file = Path(image_path)
    csv_file = Path(csv_path)
    image_id = image_file.stem

    with csv_file.open("r", encoding="utf-8-sig", newline="") as csv_file_handle:
        reader = csv.DictReader(csv_file_handle)
        if reader.fieldnames is None or not {"id_code", "diagnosis"}.issubset(
            reader.fieldnames
        ):
            raise ValueError("CSV must contain 'id_code' and 'diagnosis' columns.")

        true_grade: int | None = None
        for row in reader:
            row_id = (row.get("id_code") or "").strip()
            if row_id and Path(row_id).stem == image_id:
                if true_grade is not None:
                    raise ValueError(f"CSV contains multiple rows for image ID {image_id!r}.")
                try:
                    true_grade = int(row["diagnosis"])
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(
                        f"CSV has an invalid diagnosis for image ID {image_id!r}."
                    ) from exc

    if true_grade is None:
        raise LookupError(f"Image ID {image_id!r} was not found in {csv_file}.")
    if not 0 <= true_grade <= 4:
        raise ValueError(f"CSV diagnosis for image ID {image_id!r} must be in the range 0-4.")

    image_bgr = load_fundus_image(image_file)
    engine = InferenceEngine()
    prediction = engine.predict(image_bgr)
    if len(prediction.probabilities) != 5:
        raise ValueError("Inference must return exactly five grade probabilities.")

    print(f"True Label      : Grade {true_grade} ({engine.class_labels[true_grade]})")
    print(
        f"Predicted Label : Grade {prediction.grade_index} "
        f"({prediction.grade_label})"
    )
    print(
        "Referable specialist care: "
        f"{'YES' if prediction.referable_dr else 'NO'}"
    )
    print("Raw probabilities by model index:")
    for index, (label, probability) in enumerate(
        zip(engine.class_labels, prediction.probabilities)
    ):
        print(f"  Index {index} / Grade {index} ({label}): {probability!r}")

    return prediction
