"""Backend components for the DR screening desktop application."""

from .inference import InferenceEngine, Prediction, UngradableImageError
from .quality import (
    ImageReadError,
    QualityAssessment,
    QualityStatus,
    QualityThresholds,
    assess_and_prepare,
    load_fundus_image,
)
from .reporting import build_report_html, build_report_text, save_report

__all__ = [
    "ImageReadError",
    "InferenceEngine",
    "Prediction",
    "QualityAssessment",
    "QualityStatus",
    "QualityThresholds",
    "UngradableImageError",
    "assess_and_prepare",
    "build_report_html",
    "build_report_text",
    "load_fundus_image",
    "save_report",
]
