"""Fundus image quality checks and conservative borderline enhancement.

The default thresholds are starting points, not clinically validated cutoffs.
Validate them against the intended camera/device and workflow before deployment.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

Image = NDArray[np.uint8]


class QualityStatus(str, Enum):
    PASS = "pass"
    BORDERLINE = "borderline"
    REJECT = "reject"


@dataclass(frozen=True)
class QualityThresholds:
    min_laplacian_variance: float = 50.0
    reject_laplacian_variance: float = 20.0
    min_mean_brightness: float = 35.0
    max_mean_brightness: float = 220.0
    reject_min_brightness: float = 20.0
    reject_max_brightness: float = 235.0
    min_field_fraction: float = 0.10

    def __post_init__(self) -> None:
        if self.reject_laplacian_variance > self.min_laplacian_variance:
            raise ValueError("Reject blur threshold must not exceed the pass threshold.")
        if self.reject_min_brightness > self.min_mean_brightness:
            raise ValueError("Reject minimum brightness must not exceed the pass threshold.")
        if self.reject_max_brightness < self.max_mean_brightness:
            raise ValueError("Reject maximum brightness must not be below the pass threshold.")
        if not 0.0 < self.min_field_fraction <= 1.0:
            raise ValueError("min_field_fraction must be in the interval (0, 1].")


@dataclass(frozen=True)
class QualityAssessment:
    status: QualityStatus
    laplacian_variance: float
    mean_brightness: float
    field_fraction: float
    feedback: tuple[str, ...]
    enhanced: bool
    image_for_inference: Image = field(repr=False, compare=False)


class ImageReadError(ValueError):
    """Raised when an image cannot be decoded from disk."""


def load_fundus_image(path: str | Path) -> Image:
    """Read an image as an 8-bit, three-channel BGR array for OpenCV."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ImageReadError(f"Could not read image: {path}")
    return image


def assess_and_prepare(
    image_bgr: Image,
    thresholds: QualityThresholds | None = None,
) -> QualityAssessment:
    """Assess quality and enhance borderline images without modifying the input.

    REJECT scans should not be sent for automated grading. The input and metrics
    are not changed by enhancement; only image_for_inference is enhanced.
    """
    policy = thresholds or QualityThresholds()
    if (
        not isinstance(image_bgr, np.ndarray)
        or image_bgr.dtype != np.uint8
        or image_bgr.ndim != 3
        or image_bgr.shape[2] != 3
        or image_bgr.size == 0
    ):
        raise ValueError("Expected a non-empty uint8 BGR image with shape (height, width, 3).")

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    field_mask = gray > 10
    field_fraction = float(np.count_nonzero(field_mask) / field_mask.size)
    if np.any(field_mask):
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        laplacian_variance = float(np.var(laplacian[field_mask]))
        mean_brightness = float(np.mean(gray[field_mask]))
    else:
        laplacian_variance = 0.0
        mean_brightness = 0.0

    reject_reasons: list[str] = []
    borderline_reasons: list[str] = []
    if field_fraction < policy.min_field_fraction:
        reject_reasons.append("Too little visible fundus area. Reposition the camera and recapture.")
    if laplacian_variance < policy.reject_laplacian_variance:
        reject_reasons.append("Image is severely blurred. Clean the lens, refocus, and recapture.")
    elif laplacian_variance < policy.min_laplacian_variance:
        borderline_reasons.append("Possible blur; refocus and recapture if possible.")

    if (
        mean_brightness < policy.reject_min_brightness
        or mean_brightness > policy.reject_max_brightness
    ):
        reject_reasons.append("Image is too dark or too bright. Adjust illumination and recapture.")
    elif (
        mean_brightness < policy.min_mean_brightness
        or mean_brightness > policy.max_mean_brightness
    ):
        borderline_reasons.append("Uneven exposure; adjust illumination if possible.")

    if reject_reasons:
        status = QualityStatus.REJECT
        feedback = tuple(dict.fromkeys(reject_reasons))
        prepared = image_bgr.copy()
        enhanced = False
    elif borderline_reasons:
        status = QualityStatus.BORDERLINE
        feedback = tuple(dict.fromkeys(borderline_reasons))
        prepared = _enhance_borderline(image_bgr, field_mask)
        enhanced = True
    else:
        status = QualityStatus.PASS
        feedback = ("Image quality checks passed.",)
        prepared = image_bgr.copy()
        enhanced = False

    return QualityAssessment(
        status=status,
        laplacian_variance=laplacian_variance,
        mean_brightness=mean_brightness,
        field_fraction=field_fraction,
        feedback=feedback,
        enhanced=enhanced,
        image_for_inference=prepared,
    )


def _enhance_borderline(image_bgr: Image, field_mask: NDArray[np.bool_]) -> Image:
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    lightness, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced_lightness = clahe.apply(lightness)

    field_values = enhanced_lightness[field_mask]
    if field_values.size:
        low, high = np.percentile(field_values, (2.0, 98.0))
        if high > low:
            normalized = np.clip(
                (enhanced_lightness.astype(np.float32) - low) * (255.0 / (high - low)),
                0.0,
                255.0,
            ).astype(np.uint8)
            enhanced_lightness[field_mask] = normalized[field_mask]

    enhanced_lab = cv2.merge((enhanced_lightness, a_channel, b_channel))
    return cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)
