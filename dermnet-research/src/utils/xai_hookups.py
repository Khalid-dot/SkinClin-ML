"""
src/utils/xai_hooks.py
──────────────────────
Explainability hooks for ConvNeXt V2-Large.

Provides:
  • GradCAM     – gradient-weighted class activation maps (last conv stage)
  • GradCAM++   – improved gradient attribution
  • Feature visualisation via forward hooks (intermediate activations)

Usage:
    from src.utils.xai_hooks import GradCAM, visualise_gradcam

    cam = GradCAM(model, target_layer="backbone.stages.3")
    heatmap = cam(image_tensor, class_idx=5)
    visualise_gradcam(original_image, heatmap, save_path="outputs/cam.png")
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


# ──────────────────────────────────────────────────────────────────────────────
# Hook containers
# ──────────────────────────────────────────────────────────────────────────────
class _ForwardHook:
    """Captures output activation of a target layer."""

    def __init__(self) -> None:
        self.activation: Optional[torch.Tensor] = None
        self._handle = None

    def register(self, layer: nn.Module) -> None:
        self._handle = layer.register_forward_hook(self._hook_fn)

    def _hook_fn(self, module, input, output) -> None:
        self.activation = output

    def remove(self) -> None:
        if self._handle:
            self._handle.remove()


class _BackwardHook:
    """Captures gradient flowing back through a target layer."""

    def __init__(self) -> None:
        self.gradient: Optional[torch.Tensor] = None
        self._handle = None

    def register(self, layer: nn.Module) -> None:
        self._handle = layer.register_full_backward_hook(self._hook_fn)

    def _hook_fn(self, module, grad_input, grad_output) -> None:
        self.gradient = grad_output[0]

    def remove(self) -> None:
        if self._handle:
            self._handle.remove()


# ──────────────────────────────────────────────────────────────────────────────
# Helper: resolve a dotted layer path to nn.Module
# ──────────────────────────────────────────────────────────────────────────────
def _get_layer(model: nn.Module, layer_path: str) -> nn.Module:
    parts  = layer_path.split(".")
    module = model
    for part in parts:
        module = getattr(module, part)
    return module


# ──────────────────────────────────────────────────────────────────────────────
# GradCAM
# ──────────────────────────────────────────────────────────────────────────────
class GradCAM:
    """
    Gradient-weighted Class Activation Maps for ConvNeXt V2.

    For ConvNeXt V2-Large, the recommended target layer is the last
    convolutional block of stage 3:
        "backbone.stages.3"

    Args:
        model:        ConvNeXtV2Classifier instance.
        target_layer: Dotted path to the target layer (str).
    """

    def __init__(self, model: nn.Module, target_layer: str = "backbone.stages.3") -> None:
        self.model = model
        self.layer = _get_layer(model, target_layer)

        self._fwd_hook = _ForwardHook()
        self._bwd_hook = _BackwardHook()
        self._fwd_hook.register(self.layer)
        self._bwd_hook.register(self.layer)

    def __call__(
        self,
        x: torch.Tensor,
        class_idx: Optional[int] = None,
    ) -> np.ndarray:
        """
        Generate a GradCAM heatmap.

        Args:
            x:          Input tensor (1, 3, H, W), normalised.
            class_idx:  Target class index. If None, uses argmax of predictions.

        Returns:
            heatmap: np.ndarray of shape (H, W), values in [0, 1].
        """
        self.model.eval()
        x = x.requires_grad_(True)

        # ── Forward pass ──────────────────────────────────────────────────
        logits = self.model(x)

        if class_idx is None:
            class_idx = logits.argmax(dim=1).item()

        # ── Backward for target class ──────────────────────────────────────
        self.model.zero_grad()
        score = logits[0, class_idx]
        score.backward()

        # ── Compute weighted activation map ───────────────────────────────
        gradients  = self._bwd_hook.gradient   # (1, C, H, W)
        activations = self._fwd_hook.activation # (1, C, H, W)

        if gradients is None or activations is None:
            raise RuntimeError("Hooks did not capture gradients/activations. "
                               "Ensure the target layer is in the forward path.")

        # ConvNeXt V2 uses (B, H, W, C) layout internally; transpose if needed
        if gradients.dim() == 4 and gradients.shape[1] != gradients.shape[-1]:
            # Standard (B, C, H, W)
            weights = gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
        else:
            # (B, H, W, C) — transpose to (B, C, H, W)
            gradients  = gradients.permute(0, 3, 1, 2)
            activations = activations.permute(0, 3, 1, 2)
            weights = gradients.mean(dim=(2, 3), keepdim=True)

        cam = (weights * activations).sum(dim=1, keepdim=True)  # (1, 1, h, w)
        cam = F.relu(cam)

        # Resize to input resolution
        cam = F.interpolate(cam, size=(x.shape[2], x.shape[3]),
                            mode="bilinear", align_corners=False)
        cam = cam.squeeze().detach().cpu().numpy()

        # Normalise to [0, 1]
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min)

        return cam

    def remove_hooks(self) -> None:
        self._fwd_hook.remove()
        self._bwd_hook.remove()


# ──────────────────────────────────────────────────────────────────────────────
# GradCAM++ (improved multi-scale attribution)
# ──────────────────────────────────────────────────────────────────────────────
class GradCAMPlusPlus(GradCAM):
    """
    GradCAM++ computes second-order gradient weights for better localisation
    of multiple instances of the same class.
    """

    def __call__(
        self,
        x: torch.Tensor,
        class_idx: Optional[int] = None,
    ) -> np.ndarray:
        self.model.eval()
        x = x.requires_grad_(True)

        logits = self.model(x)
        if class_idx is None:
            class_idx = logits.argmax(dim=1).item()

        self.model.zero_grad()
        score = logits[0, class_idx]
        score.backward()

        grads       = self._bwd_hook.gradient          # (1, C, H, W)
        activations = self._fwd_hook.activation        # (1, C, H, W)

        if grads.dim() == 4 and grads.shape[1] == grads.shape[-1]:
            grads       = grads.permute(0, 3, 1, 2)
            activations = activations.permute(0, 3, 1, 2)

        # GradCAM++ alpha weights
        grads_power2 = grads ** 2
        grads_power3 = grads ** 3
        sum_activations = activations.sum(dim=(2, 3), keepdim=True)
        eps   = 1e-6
        alpha = grads_power2 / (2 * grads_power2 + sum_activations * grads_power3 + eps)
        weights = (alpha * F.relu(grads)).mean(dim=(2, 3), keepdim=True)

        cam = (weights * activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=(x.shape[2], x.shape[3]),
                            mode="bilinear", align_corners=False)
        cam = cam.squeeze().detach().cpu().numpy()
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min)
        return cam


# ──────────────────────────────────────────────────────────────────────────────
# Visualisation utility
# ──────────────────────────────────────────────────────────────────────────────
def visualise_gradcam(
    original_image: np.ndarray,  # (H, W, 3) uint8 RGB
    heatmap: np.ndarray,         # (H, W) float [0,1]
    class_name: str = "",
    save_path: Optional[str] = None,
    alpha: float = 0.4,
) -> np.ndarray:
    """
    Overlay a GradCAM heatmap on the original image using a Jet colour map.

    Args:
        original_image: Raw RGB image as np.uint8.
        heatmap:        GradCAM float heatmap [0, 1].
        class_name:     Optional class label to print on image.
        save_path:      If given, save the overlay to this path.
        alpha:          Heatmap overlay transparency.

    Returns:
        overlay: np.ndarray (H, W, 3) uint8 RGB.
    """
    # Resize heatmap to image dimensions
    h, w = original_image.shape[:2]
    hm_resized = cv2.resize(heatmap, (w, h))

    # Apply Jet colourmap
    hm_uint8  = np.uint8(255 * hm_resized)
    hm_colour = cv2.applyColorMap(hm_uint8, cv2.COLORMAP_JET)
    hm_colour = cv2.cvtColor(hm_colour, cv2.COLOR_BGR2RGB)

    # Blend
    overlay = (alpha * hm_colour + (1 - alpha) * original_image).astype(np.uint8)

    # Annotate class name
    if class_name:
        cv2.putText(
            overlay, class_name, (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA
        )

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(overlay).save(save_path)

    return overlay


# ──────────────────────────────────────────────────────────────────────────────
# Batch GradCAM (for evaluation / generating explanation grids)
# ──────────────────────────────────────────────────────────────────────────────
def batch_gradcam(
    model: nn.Module,
    images: list[np.ndarray],   # list of (H, W, 3) uint8 RGB images
    tensors: torch.Tensor,       # (N, 3, H, W) normalised batch
    class_indices: list[int],
    class_names: list[str],
    output_dir: str = "./results/gradcam",
    target_layer: str = "backbone.stages.3",
) -> None:
    """
    Generate and save GradCAM overlays for a batch of images.
    Useful for building a visual explanation report after evaluation.
    """
    cam = GradCAMPlusPlus(model, target_layer=target_layer)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for i, (img, tensor, cls_idx) in enumerate(zip(images, tensors, class_indices)):
        heatmap  = cam(tensor.unsqueeze(0), class_idx=cls_idx)
        cls_name = class_names[cls_idx] if cls_idx < len(class_names) else str(cls_idx)
        save_path = output_dir / f"sample_{i:04d}_{cls_name[:20].replace(' ', '_')}.png"
        visualise_gradcam(img, heatmap, class_name=cls_name, save_path=str(save_path))

    cam.remove_hooks()
    print(f"Saved {len(images)} GradCAM overlays to {output_dir}")