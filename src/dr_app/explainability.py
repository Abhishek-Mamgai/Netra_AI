"""Grad-CAM explanations for the EfficientNet-B0 DR checkpoint."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray


class GradCAMExplainer:
    """Generate Grad-CAM maps using the final feature block of EfficientNet-B0."""

    def __init__(self, checkpoint_path: Path, class_count: int) -> None:
        try:
            import torch
            from torchvision.models import efficientnet_b0
        except ImportError as exc:
            raise RuntimeError(
                "Grad-CAM requires PyTorch and torchvision. Install requirements.txt."
            ) from exc

        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Grad-CAM checkpoint not found: {checkpoint_path}")

        self._torch = torch
        self._model: Any = efficientnet_b0(weights=None, num_classes=class_count)
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )
        if not isinstance(checkpoint, dict):
            raise ValueError("Grad-CAM checkpoint must contain a model state dictionary.")
        state_dict = checkpoint.get(
            "state_dict",
            checkpoint.get("model_state_dict", checkpoint),
        )
        if not isinstance(state_dict, dict):
            raise ValueError("Grad-CAM checkpoint does not contain a valid model state dictionary.")
        self._model.load_state_dict(state_dict, strict=True)
        self._model.eval()
        self._target_layer = self._model.features[-1]

    def generate(
        self,
        normalized_image: NDArray[np.float32],
        target_class: int,
    ) -> NDArray[np.float32]:
        torch = self._torch
        activations: Any = None
        gradients: Any = None

        def capture_gradient(gradient: Any) -> None:
            nonlocal gradients
            gradients = gradient

        def capture_activation(*hook_arguments: Any) -> None:
            nonlocal activations
            activations = hook_arguments[2]
            activations.register_hook(capture_gradient)

        hook = self._target_layer.register_forward_hook(capture_activation)
        try:
            tensor = torch.from_numpy(normalized_image).to(dtype=torch.float32)
            tensor.requires_grad_(True)
            self._model.zero_grad(set_to_none=True)
            scores = self._model(tensor)
            if scores.ndim != 2 or scores.shape[0] != 1:
                raise ValueError(f"Expected one row of class scores, got {tuple(scores.shape)}.")
            if not 0 <= target_class < scores.shape[1]:
                raise ValueError(f"Target class {target_class} is outside model output range.")

            checkpoint_class = int(torch.argmax(scores[0]).item())
            if checkpoint_class != target_class:
                raise ValueError(
                    "The checkpoint predicts a different stage than the screening model "
                    f"(checkpoint: {checkpoint_class}, screening model: {target_class}); "
                    "Grad-CAM was not displayed."
                )
            scores[0, target_class].backward()
        finally:
            hook.remove()

        if activations is None or gradients is None:
            raise RuntimeError("Grad-CAM could not capture EfficientNet feature gradients.")

        channel_weights = gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((channel_weights * activations).sum(dim=1, keepdim=True))
        maximum = cam.max()
        if not bool(torch.isfinite(maximum).item()):
            raise ValueError("Grad-CAM produced non-finite values.")
        if float(maximum.item()) > 0.0:
            cam = cam / maximum
        return cam[0, 0].detach().cpu().numpy().astype(np.float32, copy=False)
