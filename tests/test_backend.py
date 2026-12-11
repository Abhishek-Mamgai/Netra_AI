import base64
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import cv2
import numpy as np

from dr_app import InferenceEngine, Prediction, QualityStatus, assess_and_prepare
from dr_app.gui.main_window import MainWindow, _ScreeningResult
from dr_app.inference_engine import create_gradcam_overlay, verify_prediction
from dr_app.reporting import build_report_html, build_report_text, save_report


ROOT = Path(__file__).resolve().parents[1]


def _checkerboard(low: int, high: int) -> np.ndarray:
    rows, columns = np.indices((256, 256))
    values = np.where(((rows // 8 + columns // 8) % 2) == 0, low, high)
    return np.repeat(values[:, :, None], 3, axis=2).astype(np.uint8)


class QualityAssessmentTests(unittest.TestCase):
    def test_clear_textured_image_passes_without_modification(self) -> None:
        image = _checkerboard(70, 180)
        result = assess_and_prepare(image)

        self.assertIs(result.status, QualityStatus.PASS)
        self.assertFalse(result.enhanced)
        np.testing.assert_array_equal(result.image_for_inference, image)

    def test_borderline_exposure_is_enhanced(self) -> None:
        result = assess_and_prepare(_checkerboard(24, 32))

        self.assertIs(result.status, QualityStatus.BORDERLINE)
        self.assertTrue(result.enhanced)

    def test_empty_fundus_field_is_rejected(self) -> None:
        result = assess_and_prepare(np.zeros((128, 128, 3), dtype=np.uint8))

        self.assertIs(result.status, QualityStatus.REJECT)
        self.assertTrue(any("visible fundus" in item for item in result.feedback))


class _FakeInput:
    name = "images"
    shape = [None, 3, 224, 224]


class _FakeSession:
    def __init__(self) -> None:
        self.batch: np.ndarray | None = None

    def get_inputs(self) -> list[_FakeInput]:
        return [_FakeInput()]

    def run(self, _output_names: object, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        self.batch = feed["images"]
        return [np.asarray([[0.0, 1.0, 2.0, 3.0, 4.0]], dtype=np.float32)]


class InferenceTests(unittest.TestCase):
    def test_gradcam_overlay_blends_heatmap_with_bgr_image(self) -> None:
        image = np.full((32, 48, 3), 100, dtype=np.uint8)
        heatmap = np.full((32, 48), 0.5, dtype=np.float32)

        overlay = create_gradcam_overlay(image, heatmap)

        self.assertEqual(overlay.shape, image.shape)
        self.assertEqual(overlay.dtype, np.uint8)
        self.assertFalse(np.array_equal(overlay, image))

    def test_verify_prediction_matches_csv_id_code_and_prints_scores(self) -> None:
        import contextlib
        import io

        class FakeEngine:
            class_labels = ("No DR", "Mild NPDR", "Moderate NPDR", "Severe NPDR", "PDR")

            def predict(self, _image: np.ndarray) -> Prediction:
                return Prediction(
                    2,
                    "Moderate NPDR",
                    (0.01, 0.04, 0.8, 0.1, 0.05),
                    True,
                    0.95,
                    0.8,
                )

        with TemporaryDirectory() as directory:
            root = Path(directory)
            image_path = root / "aptos-image.jpg"
            csv_path = root / "train.csv"
            image = np.full((24, 24, 3), 127, dtype=np.uint8)
            self.assertTrue(cv2.imwrite(str(image_path), image))
            csv_path.write_text(
                "id_code,diagnosis\naptos-image,2\n",
                encoding="utf-8",
            )
            output = io.StringIO()
            with (
                patch("dr_app.inference_engine.InferenceEngine", return_value=FakeEngine()),
                contextlib.redirect_stdout(output),
            ):
                prediction = verify_prediction(image_path, csv_path)

        self.assertEqual(prediction.grade_index, 2)
        self.assertIn("True Label      : Grade 2 (Moderate NPDR)", output.getvalue())
        self.assertIn("Predicted Label : Grade 2 (Moderate NPDR)", output.getvalue())
        self.assertIn("Index 4 / Grade 4", output.getvalue())

    def test_ui_uses_stage_names_and_sorts_stage_probabilities(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PyQt6.QtWidgets import QApplication

        app = QApplication.instance() or QApplication([])
        engine = SimpleNamespace(
            class_labels=(
                "No DR",
                "Mild NPDR",
                "Moderate NPDR",
                "Severe NPDR",
                "Proliferative DR",
            ),
            referable_threshold=2,
        )
        window = MainWindow(engine)
        prediction = Prediction(
            grade_index=1,
            grade_label="Mild NPDR",
            probabilities=(0.10, 0.40, 0.20, 0.05, 0.25),
            referable_dr=True,
            referable_probability=0.50,
            confidence=0.40,
        )

        window._on_prediction(_ScreeningResult(prediction, None, "not generated"))

        displayed_stages = [
            window.stage_probability_layout.itemAt(index)
            .layout()
            .itemAt(0)
            .widget()
            .text()
            for index in range(window.stage_probability_layout.count())
        ]
        self.assertEqual(
            displayed_stages,
            [
                "Stage 1 · Mild NPDR",
                "Stage 4 · Proliferative DR",
                "Stage 2 · Moderate NPDR",
                "Stage 0 · No DR",
                "Stage 3 · Severe NPDR",
            ],
        )
        self.assertIn("Stage 2 or worse", window.referable_definition.text())
        self.assertIs(app, QApplication.instance())

    def test_preprocessing_and_prediction_shape(self) -> None:
        import onnxruntime

        fake_session = _FakeSession()
        with patch.object(onnxruntime, "InferenceSession", return_value=fake_session):
            engine = InferenceEngine(
                model_path=ROOT / "aptos_model.onnx",
                config_path=ROOT / "model_config.json",
            )
            image_bgr = np.empty((224, 224, 3), dtype=np.uint8)
            image_bgr[:] = (10, 20, 30)
            result = engine.predict(image_bgr)

        self.assertEqual(fake_session.batch.shape, (1, 3, 224, 224))
        self.assertEqual(result.grade_index, 0)
        self.assertEqual(result.grade_label, "No DR")
        self.assertFalse(result.referable_dr)
        self.assertAlmostEqual(sum(result.probabilities), 1.0)
        self.assertAlmostEqual(result.referable_probability, sum(result.probabilities[2:]))
        self.assertEqual(result.probabilities[0], max(result.probabilities))
        expected_rgb = np.asarray((30, 20, 10), dtype=np.float32) / 255.0
        expected_normalized = (expected_rgb - np.asarray((0.485, 0.456, 0.406))) / np.asarray(
            (0.229, 0.224, 0.225)
        )
        np.testing.assert_allclose(fake_session.batch[0, :, 0, 0], expected_normalized)

    def test_gradcam_is_resized_to_the_input_image(self) -> None:
        import onnxruntime

        fake_session = _FakeSession()
        fake_explainer = Mock()
        fake_explainer.generate.return_value = np.full((7, 7), 0.5, dtype=np.float32)
        image = np.full((256, 320, 3), 127, dtype=np.uint8)
        with (
            patch.object(onnxruntime, "InferenceSession", return_value=fake_session),
            patch("dr_app.inference.GradCAMExplainer", return_value=fake_explainer) as loader,
        ):
            engine = InferenceEngine(
                model_path=ROOT / "aptos_model.onnx",
                config_path=ROOT / "model_config.json",
            )
            heatmap = engine.gradcam(image, target_class=4)

        loader.assert_called_once_with(ROOT / "best_aptos_efficientnet.pth", 5)
        fake_explainer.generate.assert_called_once()
        self.assertEqual(fake_explainer.generate.call_args.args[0].shape, (1, 3, 224, 224))
        self.assertEqual(fake_explainer.generate.call_args.args[1], 0)
        self.assertEqual(heatmap.shape, image.shape[:2])
        np.testing.assert_allclose(heatmap, 0.5)

    def test_report_contains_results_and_clinical_caveat(self) -> None:
        import onnxruntime

        with patch.object(onnxruntime, "InferenceSession", return_value=_FakeSession()):
            engine = InferenceEngine(
                model_path=ROOT / "aptos_model.onnx",
                config_path=ROOT / "model_config.json",
            )
            image = _checkerboard(70, 180)
            quality = assess_and_prepare(image)
            prediction = engine.predict(image)
        report = build_report_text(
            patient={"name": "Test Patient", "patient_id": "T-1", "laterality": "Right"},
            image_name="fundus.png",
            quality=quality,
            prediction=prediction,
            class_labels=engine.class_labels,
        )

        self.assertIn("Predicted DR stage: Stage 0 (No DR)", report)
        self.assertIn(
            "Referable stages: Stage 2 (Moderate NPDR), "
            "Stage 3 (Severe NPDR), Stage 4 (Proliferative DR).",
            report,
        )
        self.assertIn("Referable DR result: NO", report)
        self.assertIn("DR STAGE PROBABILITIES (HIGHEST TO LOWEST)", report)
        probability_report = report.split(
            "DR STAGE PROBABILITIES (HIGHEST TO LOWEST)", 1
        )[1]
        self.assertLess(
            probability_report.index("Stage 0 (No DR):"),
            probability_report.index("Stage 1 (Mild NPDR):"),
        )
        self.assertLess(
            probability_report.index("Stage 1 (Mild NPDR):"),
            probability_report.index("Stage 2 (Moderate NPDR):"),
        )
        self.assertNotIn("Suggested review", report)
        self.assertIn("not a diagnosis", report)
        self.assertIn("CLAHE enhancement: Not applied", report)
        self.assertIn("Grad-CAM overlay: Not available", report)

    def test_html_report_embeds_visuals_with_escaped_captions(self) -> None:
        html = build_report_html(
            "Screening summary",
            {"Original <image>": "data:image/png;base64,abc"},
        )

        self.assertIn('src="data:image/png;base64,abc"', html)
        self.assertIn("Original &lt;image&gt;", html)
        self.assertIn("IMAGE COMPARISON", html)
        self.assertIn("font-size:13pt", html)
        self.assertNotIn("<pre>", html)

    def test_text_report_does_not_embed_visuals(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "summary.txt"
            save_report(
                path,
                "Visual review",
                {"Original image": "data:image/png;base64,abc"},
            )

            self.assertEqual(path.read_text(encoding="utf-8"), "Visual review")

    def test_pdf_report_is_generated_with_embedded_images(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PyQt6.QtWidgets import QApplication

        app = QApplication.instance() or QApplication([])
        self.assertIs(app, QApplication.instance())
        image = np.full((32, 32, 3), 127, dtype=np.uint8)
        success, encoded = cv2.imencode(".png", image)
        self.assertTrue(success)
        image_uri = "data:image/png;base64," + base64.b64encode(encoded.tobytes()).decode(
            "ascii"
        )

        with TemporaryDirectory() as directory:
            path = Path(directory) / "summary.pdf"
            save_report(path, "Visual review", {"Original image": image_uri})
            pdf_data = path.read_bytes()

            self.assertTrue(pdf_data.startswith(b"%PDF-"))
            self.assertIn(b"/Subtype /Image", pdf_data)
            self.assertGreater(path.stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
