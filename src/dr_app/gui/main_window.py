"""Main desktop workflow for DR screening support."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PyQt6.QtCore import QObject, QRunnable, Qt, QThreadPool, pyqtSignal
from PyQt6.QtGui import QCloseEvent, QImage, QPixmap
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ..inference import InferenceEngine, Prediction
from ..inference_engine import create_gradcam_overlay
from ..quality import (
    ImageReadError,
    QualityAssessment,
    QualityStatus,
    assess_and_prepare,
    load_fundus_image,
)
from ..reporting import build_report_text, save_report


@dataclass(frozen=True)
class _ScreeningResult:
    prediction: Prediction
    gradcam: np.ndarray | None
    gradcam_error: str | None


class _TaskSignals(QObject):
    succeeded = pyqtSignal(object)
    failed = pyqtSignal(str)


class _InferenceTask(QRunnable):
    def __init__(self, engine: InferenceEngine, image: np.ndarray) -> None:
        super().__init__()
        self.engine = engine
        self.image = image.copy()
        self.signals = _TaskSignals()

    def run(self) -> None:
        try:
            prediction = self.engine.grade_with_quality(self.image)
        except Exception as exc:
            self.signals.failed.emit(f"{type(exc).__name__}: {exc}")
            return

        try:
            assert prediction.quality is not None
            gradcam = self.engine.gradcam(
                prediction.quality.image_for_inference,
                prediction.grade_index,
            )
            gradcam_error = None
        except Exception as exc:
            gradcam = None
            gradcam_error = f"{type(exc).__name__}: {exc}"
        self.signals.succeeded.emit(_ScreeningResult(prediction, gradcam, gradcam_error))


class MainWindow(QMainWindow):
    def __init__(self, engine: InferenceEngine | None, model_error: str = "") -> None:
        super().__init__()
        self.engine = engine
        self.model_error = model_error
        self.image_path: Path | None = None
        self.image_bgr: np.ndarray | None = None
        self.quality: QualityAssessment | None = None
        self.prediction: Prediction | None = None
        self.gradcam_heatmap: np.ndarray | None = None
        self._pool = QThreadPool.globalInstance()

        self.setWindowTitle("Retina | DR Screening Support")
        self.setMinimumSize(980, 720)
        self.resize(1180, 820)
        self._build_ui()
        self._update_model_status()
        self._update_actions()

    def _build_ui(self) -> None:
        page = QWidget()
        page.setObjectName("page")
        root = QVBoxLayout(page)
        root.setContentsMargins(28, 22, 28, 24)
        root.setSpacing(18)

        header = QHBoxLayout()
        brand = QVBoxLayout()
        title = QLabel("RETINA")
        title.setObjectName("brand")
        subtitle = QLabel("DIABETIC RETINOPATHY SCREENING SUPPORT")
        subtitle.setObjectName("eyebrow")
        brand.addWidget(title)
        brand.addWidget(subtitle)
        header.addLayout(brand)
        header.addStretch(1)
        self.model_status_label = QLabel()
        self.model_status_label.setObjectName("statusPill")
        self.model_status_label.setWordWrap(True)
        self.model_status_label.setMaximumWidth(360)
        header.addWidget(self.model_status_label)
        root.addLayout(header)

        disclaimer = QLabel(
            "For clinician review only · This screening aid does not provide a diagnosis "
            "or replace comprehensive eye examination."
        )
        disclaimer.setObjectName("disclaimer")
        disclaimer.setWordWrap(True)
        root.addWidget(disclaimer)

        patient_card = self._card()
        patient_layout = QGridLayout(patient_card)
        patient_layout.setContentsMargins(18, 14, 18, 16)
        patient_layout.setHorizontalSpacing(14)
        patient_layout.setVerticalSpacing(8)
        patient_layout.addWidget(self._section_title("PATIENT & IMAGE"), 0, 0, 1, 4)
        patient_layout.addWidget(self._field_label("Patient name"), 1, 0)
        self.name_input = QLineEdit()
        self.name_input.setPlaceholderText("Optional")
        patient_layout.addWidget(self.name_input, 2, 0)
        patient_layout.addWidget(self._field_label("Patient / record ID"), 1, 1)
        self.patient_id_input = QLineEdit()
        self.patient_id_input.setPlaceholderText("Optional")
        patient_layout.addWidget(self.patient_id_input, 2, 1)
        patient_layout.addWidget(self._field_label("Eye"), 1, 2)
        self.laterality_input = QComboBox()
        self.laterality_input.addItems(["Not specified", "Right", "Left"])
        patient_layout.addWidget(self.laterality_input, 2, 2)
        self.upload_button = QPushButton("Choose fundus image")
        self.upload_button.setObjectName("secondaryButton")
        self.upload_button.clicked.connect(self._choose_image)
        patient_layout.addWidget(self.upload_button, 2, 3)
        patient_layout.setColumnStretch(0, 2)
        patient_layout.setColumnStretch(1, 2)
        patient_layout.setColumnStretch(2, 1)
        patient_layout.setColumnStretch(3, 1)
        root.addWidget(patient_card)

        content = QHBoxLayout()
        content.setSpacing(18)
        image_card = self._card()
        image_layout = QVBoxLayout(image_card)
        image_layout.setContentsMargins(18, 16, 18, 18)
        image_layout.setSpacing(12)
        image_layout.addWidget(self._section_title("FUNDUS IMAGE"))
        preview_layout = QGridLayout()
        preview_layout.setHorizontalSpacing(8)
        preview_layout.setVerticalSpacing(6)
        self.image_previews: dict[str, QLabel] = {}
        preview_titles = (
            ("original", "Original"),
            ("enhanced", "CLAHE result"),
            ("gradcam", "Grad-CAM overlay"),
        )
        for column, (key, title) in enumerate(preview_titles):
            title_label = self._section_title(title)
            title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            placeholder = {
                "original": "Choose an image to begin",
                "enhanced": "Not applied",
                "gradcam": "Available after screening",
            }[key]
            preview = QLabel(placeholder)
            preview.setObjectName("imagePreview")
            preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
            preview.setMinimumSize(110, 220)
            preview.setSizePolicy(
                QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
            )
            self.image_previews[key] = preview
            preview_layout.addWidget(title_label, 0, column)
            preview_layout.addWidget(preview, 1, column)
            preview_layout.setColumnStretch(column, 1)
        image_layout.addLayout(preview_layout, 1)
        self.image_preview_note = QLabel(
            "CLAHE is applied only to borderline images. Grad-CAM is generated after screening."
        )
        self.image_preview_note.setObjectName("muted")
        self.image_preview_note.setWordWrap(True)
        image_layout.addWidget(self.image_preview_note)
        self.image_filename = QLabel("No image selected")
        self.image_filename.setObjectName("muted")
        self.image_filename.setWordWrap(True)
        image_layout.addWidget(self.image_filename)

        result_card = self._card()
        result_layout = QVBoxLayout(result_card)
        result_layout.setContentsMargins(18, 16, 18, 18)
        result_layout.setSpacing(10)
        result_layout.addWidget(self._section_title("IMAGE QUALITY"))
        self.quality_heading = QLabel("Awaiting image")
        self.quality_heading.setObjectName("resultHeading")
        result_layout.addWidget(self.quality_heading)
        self.quality_metrics = QLabel("Sharpness —    Brightness —    Field —")
        self.quality_metrics.setObjectName("muted")
        result_layout.addWidget(self.quality_metrics)
        self.quality_feedback = QLabel("Select a fundus image to assess image quality.")
        self.quality_feedback.setObjectName("feedback")
        self.quality_feedback.setWordWrap(True)
        result_layout.addWidget(self.quality_feedback)
        result_layout.addSpacing(8)
        result_layout.addWidget(self._section_title("MODEL RESULT"))
        self.stage_result = QLabel("Not analyzed")
        self.stage_result.setObjectName("resultHeading")
        self.stage_result.setWordWrap(True)
        result_layout.addWidget(self.stage_result)
        self.referable_result = QLabel("Referable DR: —")
        self.referable_result.setObjectName("referable")
        result_layout.addWidget(self.referable_result)
        referable_threshold = self.engine.referable_threshold if self.engine is not None else 2
        threshold_label = (
            self.engine.class_labels[referable_threshold]
            if self.engine is not None and referable_threshold < len(self.engine.class_labels)
            else "moderate NPDR"
        )
        self.referable_definition = QLabel(
            f"Referable means Stage {referable_threshold} or worse "
            f"({threshold_label} and more severe stages)."
        )
        self.referable_definition.setObjectName("muted")
        self.referable_definition.setWordWrap(True)
        result_layout.addWidget(self.referable_definition)
        self.referable_probability = QLabel("Referable probability: —")
        self.referable_probability.setObjectName("muted")
        result_layout.addWidget(self.referable_probability)
        self.probability_bars: list[QProgressBar] = []
        self.probability_labels: list[QLabel] = []
        self.probability_rows: list[tuple[int, QHBoxLayout, QLabel, QProgressBar]] = []
        result_layout.addWidget(self._section_title("STAGE PROBABILITIES"))
        self.stage_probability_layout = QVBoxLayout()
        for stage in range(5):
            row = QHBoxLayout()
            stage_name = (
                self.engine.class_labels[stage]
                if self.engine is not None and stage < len(self.engine.class_labels)
                else f"DR stage {stage}"
            )
            stage_label = QLabel(f"Stage {stage} · {stage_name}")
            stage_label.setMinimumWidth(145)
            stage_label.setObjectName("probabilityLabel")
            self.probability_labels.append(stage_label)
            bar = QProgressBar()
            bar.setRange(0, 1000)
            bar.setValue(0)
            bar.setFormat("%p%")
            bar.setTextVisible(True)
            self.probability_bars.append(bar)
            row.addWidget(stage_label)
            row.addWidget(bar, 1)
            self.probability_rows.append((stage, row, stage_label, bar))
            self.stage_probability_layout.addLayout(row)
        result_layout.addLayout(self.stage_probability_layout)
        content.addWidget(image_card, 6)
        content.addWidget(result_card, 5)
        root.addLayout(content, 1)

        footer = QHBoxLayout()
        self.workflow_status = QLabel("Select an image to start.")
        self.workflow_status.setObjectName("muted")
        self.workflow_status.setWordWrap(True)
        footer.addWidget(self.workflow_status, 1)
        self.export_button = QPushButton("Generate report")
        self.export_button.setObjectName("secondaryButton")
        self.export_button.clicked.connect(self._generate_report)
        footer.addWidget(self.export_button)
        self.analyze_button = QPushButton("Run screening")
        self.analyze_button.setObjectName("primaryButton")
        self.analyze_button.clicked.connect(self._run_screening)
        footer.addWidget(self.analyze_button)
        root.addLayout(footer)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidget(page)
        self.setCentralWidget(scroll)
        self.setStyleSheet(_STYLESHEET)

    @staticmethod
    def _card() -> QFrame:
        frame = QFrame()
        frame.setObjectName("card")
        frame.setFrameShape(QFrame.Shape.StyledPanel)
        return frame

    @staticmethod
    def _section_title(text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("sectionTitle")
        return label

    @staticmethod
    def _field_label(text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("fieldLabel")
        return label

    def _update_model_status(self) -> None:
        if self.engine is None:
            self.model_status_label.setText("MODEL UNAVAILABLE · " + self.model_error)
            self.model_status_label.setObjectName("statusError")
            self.model_status_label.setToolTip(self.model_error)
        else:
            self.model_status_label.setText("MODEL READY · ONNX Runtime")
            self.model_status_label.setObjectName("statusReady")
        self.model_status_label.style().unpolish(self.model_status_label)
        self.model_status_label.style().polish(self.model_status_label)

    def _choose_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select fundus image",
            "",
            "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff);;All files (*)",
        )
        if path:
            self._load_image(Path(path))

    def _load_image(self, path: Path) -> None:
        try:
            image = load_fundus_image(path)
            assessment = assess_and_prepare(image)
        except (ImageReadError, OSError, ValueError) as exc:
            QMessageBox.warning(self, "Unable to load image", str(exc))
            return

        self.image_path = path
        self.image_bgr = image
        self.quality = assessment
        self.prediction = None
        self.gradcam_heatmap = None
        self.image_preview_note.setText(
            "CLAHE is applied only to borderline images. Grad-CAM is generated after screening."
        )
        self.image_filename.setText(path.name)
        self._refresh_previews()
        self._show_quality(assessment)
        self._clear_prediction()
        self.workflow_status.setText(
            "Image quality checked. " + (
                "Recapture required before grading."
                if assessment.status is QualityStatus.REJECT
                else "Ready for screening."
            )
        )
        self._update_actions()

    def _gradcam_overlay(self) -> np.ndarray | None:
        if self.gradcam_heatmap is None or self.quality is None:
            return None
        return create_gradcam_overlay(
            self.quality.image_for_inference,
            self.gradcam_heatmap,
        )

    def _refresh_previews(self) -> None:
        if self.image_bgr is None:
            return
        enhanced = (
            self.quality.image_for_inference
            if self.quality is not None and self.quality.enhanced
            else None
        )
        self._set_preview(self.image_previews["original"], self.image_bgr, "No image")
        self._set_preview(self.image_previews["enhanced"], enhanced, "Not applied")
        gradcam_placeholder = (
            "Unavailable" if self.prediction is not None else "Available after screening"
        )
        self._set_preview(
            self.image_previews["gradcam"],
            self._gradcam_overlay(),
            gradcam_placeholder,
        )

    @staticmethod
    def _set_preview(
        label: QLabel,
        image_bgr: np.ndarray | None,
        placeholder: str,
    ) -> None:
        if image_bgr is None:
            label.setPixmap(QPixmap())
            label.setText(placeholder)
            return
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        height, width, _ = rgb.shape
        qimage = QImage(
            rgb.data,
            width,
            height,
            int(rgb.strides[0]),
            QImage.Format.Format_RGB888,
        ).copy()
        pixmap = QPixmap.fromImage(qimage)
        label.setText("")
        label.setPixmap(
            pixmap.scaled(
                label.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )

    def _show_quality(self, quality: QualityAssessment) -> None:
        status_text = {
            QualityStatus.PASS: "QUALITY PASSED",
            QualityStatus.BORDERLINE: "BORDERLINE · ENHANCED",
            QualityStatus.REJECT: "UNGRADABLE · RECAPTURE",
        }[quality.status]
        self.quality_heading.setText(status_text)
        self.quality_heading.setProperty("qualityStatus", quality.status.value)
        self.quality_heading.style().unpolish(self.quality_heading)
        self.quality_heading.style().polish(self.quality_heading)
        self.quality_metrics.setText(
            f"Sharpness {quality.laplacian_variance:.1f}   ·   "
            f"Brightness {quality.mean_brightness:.1f}/255   ·   "
            f"Field {quality.field_fraction:.0%}"
        )
        self.quality_feedback.setText("\n".join(f"• {line}" for line in quality.feedback))

    def _clear_prediction(self) -> None:
        self.stage_result.setText("Not analyzed")
        self.referable_result.setText("Referable DR: —")
        self.referable_probability.setText("Referable probability: —")
        for bar in self.probability_bars:
            bar.setValue(0)
            bar.setFormat("—")
        self._sort_probability_rows(tuple(0.0 for _ in self.probability_rows))

    def _sort_probability_rows(self, probabilities: tuple[float, ...]) -> None:
        rows = sorted(
            self.probability_rows,
            key=lambda row: (
                probabilities[row[0]] if row[0] < len(probabilities) else 0.0,
                -row[0],
            ),
            reverse=True,
        )
        while self.stage_probability_layout.count():
            self.stage_probability_layout.takeAt(0)
        for row_data in rows:
            self.stage_probability_layout.addLayout(row_data[1])

    def _run_screening(self) -> None:
        if self.engine is None or self.image_bgr is None or self.quality is None:
            return
        if self.quality.status is QualityStatus.REJECT:
            return
        self.analyze_button.setEnabled(False)
        self.upload_button.setEnabled(False)
        self.workflow_status.setText("Running model inference…")
        task = _InferenceTask(self.engine, self.image_bgr)
        task.signals.succeeded.connect(self._on_prediction)
        task.signals.failed.connect(self._on_inference_error)
        task.signals.succeeded.connect(lambda _result, current=task: self._release_task(current))
        task.signals.failed.connect(lambda _error, current=task: self._release_task(current))
        self._pool.start(task)
        self._active_task = task

    def _release_task(self, task: _InferenceTask) -> None:
        if getattr(self, "_active_task", None) is task:
            self._active_task = None
        self.upload_button.setEnabled(True)
        self._update_actions()

    def _on_prediction(self, result: _ScreeningResult) -> None:
        prediction = result.prediction
        self.prediction = prediction
        self.stage_result.setText(
            f"Stage {prediction.grade_index} · {prediction.grade_label}"
        )
        self.referable_result.setText(
            "Referable DR: "
            + ("YES · clinician review per local protocol" if prediction.referable_dr else "NO")
        )
        self.referable_probability.setText(
            f"Referable probability: {prediction.referable_probability:.1%}   ·   "
            f"Top-stage probability: {prediction.confidence:.1%}"
        )
        for bar, probability in zip(self.probability_bars, prediction.probabilities):
            bar.setValue(round(probability * 1000))
            bar.setFormat(f"{probability:.1%}")
        self._sort_probability_rows(prediction.probabilities)
        if prediction.quality is not None:
            self._show_quality(prediction.quality)
        self.gradcam_heatmap = result.gradcam
        if result.gradcam is not None:
            self.image_preview_note.setText(
                "Grad-CAM shows approximate regions influencing the predicted stage; "
                "it is not a diagnosis."
            )
        else:
            self.image_preview_note.setText(f"Grad-CAM unavailable: {result.gradcam_error}")
        status = "Screening complete. Result requires qualified clinician review."
        if result.gradcam_error:
            status += f" Grad-CAM unavailable: {result.gradcam_error}"
        self.workflow_status.setText(status)
        self._refresh_previews()
        self._update_actions()

    def _on_inference_error(self, message: str) -> None:
        self.workflow_status.setText(f"Inference failed: {message}")
        QMessageBox.critical(
            self,
            "Screening could not be completed",
            f"The model did not return a result.\n\n{message}",
        )
        self._update_actions()

    def _patient_data(self) -> dict[str, str]:
        laterality = self.laterality_input.currentText()
        return {
            "name": self.name_input.text(),
            "patient_id": self.patient_id_input.text(),
            "laterality": laterality if laterality != "Not specified" else "",
        }

    def _generate_report(self) -> None:
        if self.quality is None or self.image_path is None:
            return
        default_name = f"{self.image_path.stem}_dr_screening_report.html"
        path, selected_filter = QFileDialog.getSaveFileName(
            self,
            "Generate screening report",
            str(self.image_path.with_name(default_name)),
            "HTML report (*.html);;PDF report (*.pdf)",
        )
        if not path:
            return
        destination = Path(path)
        if not destination.suffix:
            destination = destination.with_suffix(
                ".pdf" if "PDF report" in selected_filter else ".html"
            )
        text = build_report_text(
            patient=self._patient_data(),
            image_name=self.image_path.name,
            quality=self.quality,
            prediction=self.prediction,
            class_labels=self.engine.class_labels if self.engine is not None else None,
            model_status=self.model_error or "Available; screening not run",
            heatmap_available=self.gradcam_heatmap is not None,
            referable_threshold=(
                self.engine.referable_threshold if self.engine is not None else 2
            ),
        )
        try:
            save_report(destination, text, images=self._report_images())
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Report generation failed", str(exc))
            return
        self.workflow_status.setText(f"Report generated: {destination.name}")

    def _report_images(self) -> dict[str, str]:
        if self.image_bgr is None or self.quality is None:
            return {}
        images = {"Original image": self.image_bgr}
        if self.quality.enhanced:
            images["CLAHE enhanced image"] = self.quality.image_for_inference
        overlay = self._gradcam_overlay()
        if overlay is not None:
            images["Grad-CAM overlay"] = overlay
        encoded_images: dict[str, str] = {}
        for title, image in images.items():
            success, encoded = cv2.imencode(".png", image)
            if not success:
                raise ValueError(f"Could not encode {title.lower()} for the report.")
            image_data = base64.b64encode(encoded.tobytes()).decode("ascii")
            encoded_images[title] = f"data:image/png;base64,{image_data}"
        return encoded_images

    def _update_actions(self) -> None:
        has_image = self.image_bgr is not None and self.quality is not None
        accepted = has_image and self.quality.status is not QualityStatus.REJECT
        running = getattr(self, "_active_task", None) is not None
        self.analyze_button.setEnabled(bool(accepted and self.engine is not None and not running))
        self.export_button.setEnabled(bool(has_image and not running))
        self.upload_button.setEnabled(not running)

    def resizeEvent(self, event: object) -> None:
        super().resizeEvent(event)
        if self.image_bgr is not None:
            self._refresh_previews()

    def closeEvent(self, event: QCloseEvent) -> None:
        if getattr(self, "_active_task", None) is not None:
            QMessageBox.information(
                self,
                "Screening in progress",
                "Wait for the current model operation to finish before closing.",
            )
            event.ignore()
            return
        event.accept()


_STYLESHEET = """
QMainWindow, QWidget#page { background: #f3f6fb; color: #17233b; }
QWidget { font-family: "Segoe UI", Arial, sans-serif; font-size: 13px; }
QFrame#card { background: #ffffff; border: 1px solid #dce4ef; border-radius: 14px; }
QLabel#brand { color: #102446; font-size: 25px; font-weight: 800; letter-spacing: 2px; }
QLabel#eyebrow, QLabel#sectionTitle {
    color: #57708f; font-size: 10px; font-weight: 700; letter-spacing: 1.1px;
}
QLabel#disclaimer {
    color: #815d16; background: #fff7df; border: 1px solid #f0dfab;
    border-radius: 9px; padding: 10px 12px;
}
QLabel#statusPill, QLabel#statusReady, QLabel#statusError {
    border-radius: 9px; padding: 9px 12px; font-size: 11px; font-weight: 700;
}
QLabel#statusReady { color: #146b50; background: #e6f5ef; }
QLabel#statusError { color: #9c3434; background: #fff0ef; }
QLabel#fieldLabel, QLabel#probabilityLabel { color: #49617e; font-size: 12px; }
QLineEdit, QComboBox {
    color: #17233b; background: #ffffff; border: 1px solid #cbd6e5;
    border-radius: 8px; padding: 9px 10px; min-height: 20px;
}
QLineEdit:focus, QComboBox:focus { border: 1px solid #2684ce; }
QLabel#imagePreview {
    color: #71819a; background: #f6f8fc; border: 1px dashed #b9c8da;
    border-radius: 10px; padding: 8px;
}
QLabel#muted { color: #64758e; }
QLabel#resultHeading { color: #142b4d; font-size: 18px; font-weight: 700; }
QLabel#resultHeading[qualityStatus="pass"] { color: #147251; }
QLabel#resultHeading[qualityStatus="borderline"] { color: #936408; }
QLabel#resultHeading[qualityStatus="reject"] { color: #aa3535; }
QLabel#feedback { color: #354b68; background: #f5f8fc; border-radius: 8px; padding: 9px; }
QLabel#referable { color: #173c69; font-weight: 700; }
QProgressBar {
    color: #344b67; background: #edf2f8; border: 0; border-radius: 5px;
    height: 14px; text-align: center; font-size: 10px;
}
QProgressBar::chunk { background: #3a84c5; border-radius: 5px; }
QPushButton {
    border: 0; border-radius: 9px; padding: 11px 16px; font-weight: 700;
}
QPushButton#primaryButton { color: white; background: #1768a6; }
QPushButton#primaryButton:hover { background: #115987; }
QPushButton#secondaryButton { color: #1a5380; background: #e8f1f8; }
QPushButton#secondaryButton:hover { background: #dceaf5; }
QPushButton:disabled { color: #8795a7; background: #e3e8ef; }
"""
