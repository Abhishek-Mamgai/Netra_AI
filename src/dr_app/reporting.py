"""Exportable, ophthalmologist-oriented screening summaries."""

from __future__ import annotations

from datetime import datetime
from html import escape
from pathlib import Path
from typing import Mapping, Sequence

from PyQt6.QtGui import QTextDocument
from PyQt6.QtPrintSupport import QPrinter

from .inference import Prediction
from .quality import QualityAssessment, QualityStatus


def build_report_text(
    *,
    patient: Mapping[str, str],
    image_name: str,
    quality: QualityAssessment,
    prediction: Prediction | None,
    class_labels: Sequence[str] | None = None,
    model_status: str = "Available",
    heatmap_available: bool = False,
    referable_threshold: int = 2,
    generated_at: datetime | None = None,
) -> str:
    """Create a concise report that distinguishes screening output from diagnosis."""
    timestamp = generated_at or datetime.now().astimezone()
    patient_name = patient.get("name", "").strip() or "Not provided"
    patient_id = patient.get("patient_id", "").strip() or "Not provided"
    laterality = patient.get("laterality", "").strip() or "Not specified"
    lines = [
        "DIABETIC RETINOPATHY SCREENING REPORT",
        "=" * 44,
        f"Generated: {timestamp.strftime('%Y-%m-%d %H:%M %Z')}",
        "",
        "PATIENT & IMAGE",
        f"Patient: {patient_name}",
        f"Patient / record ID: {patient_id}",
        f"Eye: {laterality}",
        f"Image: {image_name}",
        "",
        "IMAGE QUALITY",
        f"Status: {quality.status.value.upper()}",
        f"Sharpness (Laplacian variance): {quality.laplacian_variance:.1f}",
        f"Mean brightness: {quality.mean_brightness:.1f} / 255",
        f"Visible field fraction: {quality.field_fraction:.1%}",
        "",
        "VISUAL REVIEW",
        f"CLAHE enhancement: {'Applied' if quality.enhanced else 'Not applied'}",
        f"Grad-CAM overlay: {'Available' if heatmap_available else 'Not available'}",
        "HTML and PDF reports embed the original image and any available CLAHE and "
        "Grad-CAM images.",
    ]
    lines.extend(f"- {feedback}" for feedback in quality.feedback)

    referable_stages = [
        f"Stage {index} ({_stage_name(index, class_labels)})"
        for index in range(referable_threshold, len(class_labels or ()))
    ]
    if not referable_stages:
        referable_stages = [f"Stage {index}" for index in range(referable_threshold, 5)]
    lines.extend(
        [
            "",
            "REFERABLE DR",
            f"Referable stages: {', '.join(referable_stages)}.",
            "Referable probability is the combined probability of these stages.",
        ]
    )

    lines.extend(["", "MODEL SCREENING RESULT"])
    if quality.status is QualityStatus.REJECT:
        lines.extend(
            [
                "Predicted DR stage: NOT CLASSIFIED",
                "Reason: Image quality checks rejected this scan.",
            ]
        )
    elif prediction is None:
        lines.extend(
            [
                "Predicted DR stage: NOT AVAILABLE",
                f"Model status: {model_status}",
            ]
        )
    else:
        lines.extend(
            [
                f"Predicted DR stage: Stage {prediction.grade_index} "
                f"({prediction.grade_label})",
                f"Predicted-stage probability: {prediction.confidence:.1%}",
                f"Referable DR result: {'YES' if prediction.referable_dr else 'NO'}",
                f"Referable probability (sum of referable stages): "
                f"{prediction.referable_probability:.1%}",
                "",
            ]
        )
        lines.append("DR STAGE PROBABILITIES (HIGHEST TO LOWEST)")
        lines.append("These are model-estimated probabilities, not diagnostic certainty.")
        ranked_stages = sorted(
            enumerate(prediction.probabilities),
            key=lambda stage: stage[1],
            reverse=True,
        )
        lines.extend(
            f"Stage {index} ({_stage_name(index, class_labels)}): {probability:.1%}"
            for index, probability in ranked_stages
        )

    lines.extend(
        [
            "",
            "IMPORTANT: This is an automated screening aid, not a diagnosis. "
            "A qualified clinician must review the image and result. A negative "
            "screening result does not rule out diabetic retinopathy or replace "
            "comprehensive eye examinations. Confirm image quality, model "
            "validation, and follow-up decisions under local clinical governance.",
        ]
    )
    return "\n".join(lines)


def _stage_name(index: int, class_labels: Sequence[str] | None) -> str:
    if class_labels is not None and 0 <= index < len(class_labels):
        return class_labels[index]
    return f"DR stage {index}"


def build_report_html(text: str, images: Mapping[str, str] | None = None) -> str:
    """Build a readable, self-contained report with optional embedded visuals."""
    headings = {
        "PATIENT & IMAGE",
        "IMAGE QUALITY",
        "VISUAL REVIEW",
        "REFERABLE DR",
        "MODEL SCREENING RESULT",
        "DR STAGE PROBABILITIES (HIGHEST TO LOWEST)",
    }
    report_lines: list[str] = []
    lines = text.splitlines()
    title = lines[0] if lines else "DR Screening Report"
    body_lines = lines[1:]
    report_lines.append(f"<h1>{escape(title)}</h1>")
    for line in body_lines:
        line = line.strip()
        if not line or set(line) == {"="}:
            continue
        if line in headings:
            report_lines.append(f"<h2>{escape(line.title())}</h2>")
        elif line.startswith("IMPORTANT:"):
            report_lines.append(f"<p class=\"important\">{escape(line)}</p>")
        elif line.startswith("Stage "):
            report_lines.append(f"<p class=\"stage-probability\">{escape(line)}</p>")
        elif ": " in line:
            label, value = line.split(": ", 1)
            report_lines.append(
                f"<p class=\"detail\"><strong>{escape(label)}:</strong> "
                f"{escape(value)}</p>"
            )
        else:
            report_lines.append(f"<p>{escape(line)}</p>")

    image_section = ""
    if images:
        figures = "".join(
            "<td><figure><img width=\"220\" src=\""
            f"{escape(data_uri, quote=True)}"
            "\" alt=\""
            f"{escape(title, quote=True)}"
            "\"><figcaption>"
            f"{escape(title)}"
            "</figcaption></figure></td>"
            for title, data_uri in images.items()
        )
        image_section = (
            "<section class=\"visuals\"><h2>IMAGE COMPARISON</h2>"
            f"<table class=\"gallery\"><tr>{figures}</tr></table></section>"
        )
    return (
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
        "<title>DR Screening Report</title><style>"
        "body{font-family:Arial,sans-serif;font-size:13pt;line-height:1.5;"
        "color:#17233b;margin:28px}"
        "h1{font-size:24pt;margin:0 0 18px;color:#102446}"
        "h2{font-size:16pt;margin:22px 0 8px;color:#1a5380;"
        "border-bottom:1px solid #dce4ef;padding-bottom:4px}"
        "p{font-size:12pt;margin:6px 0}.detail{font-size:12pt}"
        ".stage-probability{font-size:13pt;font-weight:700;margin:7px 0}"
        ".important{font-size:11pt;background:#fff7df;padding:12px}"
        ".gallery{width:100%;border-spacing:10px 0;table-layout:fixed}"
        ".gallery td{width:33%;vertical-align:top}"
        ".gallery figure{margin:0;padding:8px;border:1px solid #dce4ef;"
        "background:#f4f7fb}.gallery img{display:block;width:100%;height:auto}"
        ".gallery figcaption{font-size:10pt;font-weight:600;margin-top:6px}"
        "</style></head><body><main class=\"report\">"
        f"{''.join(report_lines)}{image_section}"
        "</main></body></html>"
    )


def save_report(
    path: str | Path,
    text: str,
    images: Mapping[str, str] | None = None,
) -> Path:
    """Save HTML, PDF, or text reports, embedding visuals in HTML and PDF."""
    destination = Path(path)
    if destination.suffix.lower() in {".html", ".htm"}:
        content = build_report_html(text, images)
        destination.write_text(content, encoding="utf-8")
    elif destination.suffix.lower() == ".pdf":
        document = QTextDocument()
        document.setHtml(build_report_html(text, images))
        printer = QPrinter(QPrinter.PrinterMode.HighResolution)
        printer.setOutputFormat(QPrinter.OutputFormat.PdfFormat)
        printer.setOutputFileName(str(destination))
        document.print(printer)
        if not destination.is_file() or destination.stat().st_size == 0:
            raise OSError(f"Could not generate PDF report: {destination}")
    elif destination.suffix.lower() == ".txt":
        destination.write_text(text, encoding="utf-8")
    else:
        raise ValueError(f"Unsupported report format: {destination.suffix or '(no extension)'}")
    return destination
