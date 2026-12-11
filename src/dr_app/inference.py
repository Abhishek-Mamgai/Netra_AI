"""ONNX Runtime inference for the exported five-class DR model."""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
from numpy.typing import NDArray

from .explainability import GradCAMExplainer
from .quality import (
    QualityAssessment,
    QualityStatus,
    QualityThresholds,
    assess_and_prepare,
)

Image = NDArray[np.uint8]


@dataclass(frozen=True)
class Prediction:
    grade_index: int
    grade_label: str
    probabilities: tuple[float, ...]
    referable_dr: bool
    referable_probability: float
    confidence: float
    quality: QualityAssessment | None = None


class UngradableImageError(ValueError):
    """Raised when quality control says not to grade the supplied image."""

    def __init__(self, assessment: QualityAssessment):
        self.assessment = assessment
        super().__init__("Image rejected by quality assessment: " + " ".join(assessment.feedback))


class InferenceEngine:
    """Load a configured ONNX model and produce five-class DR predictions.

    The model is expected to accept RGB images normalized with the values in
    model_config.json, and to return class logits unless output_is_logits is
    explicitly false in that configuration.
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        config_path: str | Path | None = None,
        providers: Sequence[str] | None = None,
        checkpoint_path: str | Path | None = None,
    ) -> None:
        project_root = Path(__file__).resolve().parents[2]
        self.model_path = Path(model_path) if model_path else project_root / "aptos_model.onnx"
        self.config_path = Path(config_path) if config_path else project_root / "model_config.json"
        self.checkpoint_path = (
            Path(checkpoint_path)
            if checkpoint_path
            else project_root / "best_aptos_efficientnet.pth"
        )
        self._config = self._load_config(self.config_path)
        self._gradcam_explainer: GradCAMExplainer | None = None
        self._gradcam_lock = threading.Lock()

        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError(
                "onnxruntime is required. Install project dependencies from requirements.txt."
            ) from exc

        if not self.model_path.is_file():
            raise FileNotFoundError(f"ONNX model not found: {self.model_path}")
        session_options = ort.SessionOptions()
        self._session = ort.InferenceSession(
            str(self.model_path),
            sess_options=session_options,
            providers=list(providers) if providers else ["CPUExecutionProvider"],
        )
        inputs = self._session.get_inputs()
        if len(inputs) != 1:
            raise ValueError(f"Expected one model input, found {len(inputs)}.")
        self._input = inputs[0]
        self._input_layout, self._fixed_batch_size = self._validate_model_input(self._input.shape)
        self._output_is_logits = bool(self._config.get("output_is_logits", True))

    @property
    def class_labels(self) -> tuple[str, ...]:
        return self._class_labels

    @property
    def referable_threshold(self) -> int:
        return int(self._config["_referable_threshold"])

    @staticmethod
    def _load_config(path: Path) -> dict[str, Any]:
        if not path.is_file():
            raise FileNotFoundError(f"Model configuration not found: {path}")
        try:
            with path.open("r", encoding="utf-8") as config_file:
                config = json.load(config_file)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in model configuration: {path}") from exc

        try:
            image_size = config["image_size"]
            if isinstance(image_size, int):
                image_height, image_width = image_size, image_size
            elif (
                isinstance(image_size, list)
                and len(image_size) == 2
                and all(isinstance(value, int) for value in image_size)
            ):
                image_height, image_width = image_size
            else:
                raise ValueError("image_size must be an integer or [height, width].")
            if image_height <= 0 or image_width <= 0:
                raise ValueError("image_size values must be positive.")

            normalization = config["normalization"]
            mean = np.asarray(normalization["mean"], dtype=np.float32)
            std = np.asarray(normalization["std"], dtype=np.float32)
            if mean.shape != (3,) or std.shape != (3,) or np.any(std <= 0):
                raise ValueError("normalization mean/std must each contain three valid values.")

            raw_classes = config["classes"]
            classes = {int(index): str(label) for index, label in raw_classes.items()}
            if sorted(classes) != list(range(5)):
                raise ValueError("classes must map model indices 0 through 4 in grade order.")
            threshold = int(config["referable_threshold"])
            if not 0 <= threshold < len(classes):
                raise ValueError("referable_threshold must identify a configured class.")
            raw_output_mapping = config.get("output_index_to_grade", list(range(5)))
            if (
                not isinstance(raw_output_mapping, list)
                or len(raw_output_mapping) != 5
                or any(
                    not isinstance(grade, int) or isinstance(grade, bool)
                    for grade in raw_output_mapping
                )
                or sorted(raw_output_mapping) != list(range(5))
            ):
                raise ValueError(
                    "output_index_to_grade must be a permutation of grades 0 through 4."
                )
        except (KeyError, TypeError) as exc:
            raise ValueError(f"Missing or invalid model configuration field in {path}.") from exc

        config["_image_height"] = image_height
        config["_image_width"] = image_width
        config["_mean"] = mean
        config["_std"] = std
        config["_classes"] = classes
        config["_referable_threshold"] = threshold
        config["_output_index_to_grade"] = raw_output_mapping
        return config

    def _validate_model_input(self, shape: Sequence[Any]) -> tuple[str, int | None]:
        if len(shape) != 4:
            raise ValueError(f"Expected a rank-4 image input, got shape {shape}.")

        if shape[1] == 3:
            layout = "NCHW"
            spatial_shape = shape[2:4]
        elif shape[3] == 3:
            layout = "NHWC"
            spatial_shape = shape[1:3]
        else:
            raise ValueError(f"Could not identify three-channel layout from model input {shape}.")

        expected_spatial = (self._config["_image_height"], self._config["_image_width"])
        if all(isinstance(value, int) for value in spatial_shape):
            if tuple(spatial_shape) != expected_spatial:
                raise ValueError(
                    f"Model input spatial dimensions {tuple(spatial_shape)} do not match "
                    f"configuration {expected_spatial}."
                )
        batch_size = shape[0] if isinstance(shape[0], int) else None
        if batch_size is not None and batch_size <= 0:
            raise ValueError(f"Invalid fixed model batch size: {batch_size}.")
        self._class_labels = tuple(
            self._config["_classes"][index] for index in range(len(self._config["_classes"]))
        )
        return layout, batch_size

    def predict(self, image_bgr: Image) -> Prediction:
        """Run inference on one uint8 BGR image without quality gating."""
        return self.predict_batch([image_bgr])[0]

    def gradcam(self, image_bgr: Image, target_class: int) -> NDArray[np.float32]:
        """Return a normalized Grad-CAM map resized to the supplied image."""
        if not 0 <= target_class < len(self._class_labels):
            raise ValueError(f"Target class {target_class} is outside configured class range.")
        normalized = self._preprocess(image_bgr)[None, ...]

        with self._gradcam_lock:
            if self._gradcam_explainer is None:
                self._gradcam_explainer = GradCAMExplainer(
                    self.checkpoint_path,
                    len(self._class_labels),
                )
            checkpoint_class = self._config["_output_index_to_grade"].index(target_class)
            heatmap = self._gradcam_explainer.generate(normalized, checkpoint_class)

        height, width = image_bgr.shape[:2]
        resized = cv2.resize(heatmap, (width, height), interpolation=cv2.INTER_LINEAR)
        return np.clip(resized, 0.0, 1.0).astype(np.float32, copy=False)

    def grade_with_quality(
        self,
        image_bgr: Image,
        thresholds: QualityThresholds | None = None,
    ) -> Prediction:
        """Assess, optionally enhance, and grade an image; reject ungradable scans."""
        assessment = assess_and_prepare(image_bgr, thresholds)
        if assessment.status is QualityStatus.REJECT:
            raise UngradableImageError(assessment)
        prediction = self.predict(assessment.image_for_inference)
        return replace(prediction, quality=assessment)

    def predict_batch(self, images_bgr: Sequence[Image]) -> list[Prediction]:
        """Run inference on a batch of uint8 BGR images."""
        if not images_bgr:
            raise ValueError("At least one image is required.")
        if self._fixed_batch_size is not None and len(images_bgr) != self._fixed_batch_size:
            raise ValueError(
                f"Model requires a batch of {self._fixed_batch_size}; got {len(images_bgr)}."
            )

        batch = np.stack([self._preprocess(image) for image in images_bgr], axis=0)
        if self._input_layout == "NHWC":
            batch = np.transpose(batch, (0, 2, 3, 1))
        outputs = self._session.run(None, {self._input.name: batch})
        if not outputs:
            raise RuntimeError("ONNX model returned no outputs.")
        raw_scores = np.asarray(outputs[0], dtype=np.float32)
        class_count = len(self._class_labels)
        if raw_scores.size != len(images_bgr) * class_count:
            raise ValueError(
                f"Expected {len(images_bgr)}x{class_count} model scores, "
                f"received output shape {raw_scores.shape}."
            )
        scores = raw_scores.reshape(len(images_bgr), class_count)
        output_probabilities = self._to_probabilities(scores)
        probabilities = np.empty_like(output_probabilities)
        for output_index, grade_index in enumerate(
            self._config["_output_index_to_grade"]
        ):
            probabilities[:, grade_index] = output_probabilities[:, output_index]
        threshold = self._config["_referable_threshold"]
        return [
            self._make_prediction(row, threshold)
            for row in probabilities
        ]

    def _preprocess(self, image_bgr: Image) -> NDArray[np.float32]:
        if (
            not isinstance(image_bgr, np.ndarray)
            or image_bgr.dtype != np.uint8
            or image_bgr.ndim != 3
            or image_bgr.shape[2] != 3
            or image_bgr.size == 0
        ):
            raise ValueError("Expected a non-empty uint8 BGR image with shape (height, width, 3).")
        resized = cv2.resize(
            image_bgr,
            (self._config["_image_width"], self._config["_image_height"]),
            interpolation=cv2.INTER_AREA,
        )
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        normalized = (rgb - self._config["_mean"]) / self._config["_std"]
        return np.transpose(normalized, (2, 0, 1)).astype(np.float32, copy=False)

    def _to_probabilities(self, scores: NDArray[np.float32]) -> NDArray[np.float32]:
        if not np.all(np.isfinite(scores)):
            raise ValueError("Model output contains NaN or infinite values.")
        if self._output_is_logits:
            shifted = scores - np.max(scores, axis=1, keepdims=True)
            exponentials = np.exp(shifted)
            return exponentials / np.sum(exponentials, axis=1, keepdims=True)

        if np.any(scores < 0):
            raise ValueError("Configured probability output contains negative values.")
        totals = np.sum(scores, axis=1, keepdims=True)
        if np.any(totals <= 0):
            raise ValueError("Configured probability output has a non-positive sum.")
        return scores / totals

    def _make_prediction(
        self,
        probabilities: NDArray[np.float32],
        referable_threshold: int,
    ) -> Prediction:
        grade_index = int(np.argmax(probabilities))
        referable_probability = float(np.sum(probabilities[referable_threshold:]))
        return Prediction(
            grade_index=grade_index,
            grade_label=self._class_labels[grade_index],
            probabilities=tuple(float(value) for value in probabilities),
            referable_dr=grade_index >= referable_threshold,
            referable_probability=referable_probability,
            confidence=float(probabilities[grade_index]),
        )
