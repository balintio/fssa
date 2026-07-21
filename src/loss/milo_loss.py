"""MILO weighted L1 loss.

Copy this file and ``MILO.pth`` into a Torch project, then instantiate
:class:`MILOLoss` as a scalar reconstruction loss.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional, Tuple, Union

import torch
from torch import Tensor, nn
import torch.nn.functional as F


__all__ = ["MILOLoss"]


class _MaskFinder(nn.Module):
    """Mask-prediction network used by MILO."""

    def __init__(self, input_channels: int = 7) -> None:
        super().__init__()
        # Keep this name to match the keys in the checkpoint.
        self.netBasic = nn.Sequential(
            nn.Conv2d(input_channels, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 1, 3, padding=1),
        )

    def forward(self, inputs: Tensor) -> Tensor:
        return torch.sigmoid(self.netBasic(inputs))


class MILOLoss(nn.Module):
    """MILO weighted L1 loss.

    Parameters
    ----------
    weights_path:
        Path to the released ``MILO.pth`` checkpoint. By default, the file is
        loaded from the same directory as this module.
    max_weight_ratio:
        Maximum ratio between the largest and smallest normalized spatial
        weights. The bound is applied smoothly in log space with ``tanh``.
    target_weight_ratio:
        One-standard-deviation span of the normalized mask.
    eps:
        Numerical stability constant used for logarithms and normalization.

    Notes
    -----
    ``prediction`` and ``target`` are not interchangeable. The mask predictor
    is asymmetric and expects the reconstructed or distorted image first and
    the reference image second.

    Both inputs must be floating-point RGB images in the ``[0, 1]`` range and
    have shapes ending in ``(3, H, W)``. Any number of leading dimensions is
    supported. Spatial dimensions must be at least 16 pixels.
    """

    def __init__(
        self,
        weights_path: Optional[Union[str, Path]] = None,
        *,
        max_weight_ratio: float = math.exp(2.3),
        target_weight_ratio: float = math.exp(1.15),
        eps: float = 1e-4,
    ) -> None:
        super().__init__()

        if max_weight_ratio <= 1.0:
            raise ValueError("max_weight_ratio must be greater than 1.")
        if target_weight_ratio <= 1.0:
            raise ValueError("target_weight_ratio must be greater than 1.")
        if target_weight_ratio > max_weight_ratio:
            raise ValueError(
                "target_weight_ratio cannot exceed max_weight_ratio."
            )
        if eps <= 0.0:
            raise ValueError("eps must be positive.")

        self.max_weight_ratio = float(max_weight_ratio)
        self.target_weight_ratio = float(target_weight_ratio)
        self.eps = float(eps)

        self.mask_finder = _MaskFinder(input_channels=7)
        self._load_mask_weights(weights_path)
        self.mask_finder.requires_grad_(False)
        self.mask_finder.eval()

    def _load_mask_weights(
        self, weights_path: Optional[Union[str, Path]]
    ) -> None:
        path = (
            Path(weights_path)
            if weights_path is not None
            else Path(__file__).with_name("MILO.pth")
        )
        if not path.is_file():
            raise FileNotFoundError(
                f"MILO checkpoint not found at {path}. Place MILO.pth next "
                "to this module or pass weights_path explicitly."
            )

        try:
            checkpoint = torch.load(
                path, map_location="cpu", weights_only=True
            )
        except TypeError:
            # Compatibility with Torch versions that predate weights_only.
            checkpoint = torch.load(path, map_location="cpu")

        prefix = "mask_finder_1."
        mask_state = {
            key[len(prefix) :]: value
            for key, value in checkpoint.items()
            if key.startswith(prefix)
        }

        self.mask_finder.load_state_dict(mask_state, strict=True)

    @staticmethod
    def _broadcast_and_flatten(
        prediction: Tensor, target: Tensor
    ) -> Tuple[Tensor, Tensor, torch.Size]:
        if prediction.ndim < 3 or target.ndim < 3:
            raise ValueError(
                "prediction and target must have shapes ending in (3, H, W)."
            )
        if prediction.shape[-3] != 3 or target.shape[-3] != 3:
            raise ValueError(
                "prediction and target must each have exactly 3 RGB channels."
            )
        if not torch.is_floating_point(prediction) or not torch.is_floating_point(target):
            raise TypeError("prediction and target must be floating-point tensors.")
        if prediction.device != target.device:
            raise ValueError("prediction and target must be on the same device.")

        try:
            prediction, target = torch.broadcast_tensors(prediction, target)
        except RuntimeError as error:
            raise ValueError(
                "prediction and target shapes are not broadcast-compatible: "
                f"{tuple(prediction.shape)} and {tuple(target.shape)}."
            ) from error

        height, width = prediction.shape[-2:]
        if height < 16 or width < 16:
            raise ValueError(
                "MILO requires spatial dimensions of at least 16x16; got "
                f"{height}x{width}."
            )

        leading_shape = prediction.shape[:-3]
        batch_size = math.prod(leading_shape) if leading_shape else 1
        flat_shape = (batch_size, 3, height, width)
        return (
            prediction.reshape(flat_shape),
            target.reshape(flat_shape),
            leading_shape,
        )

    def _raw_mask(self, prediction: Tensor, target: Tensor) -> Tensor:
        """Generate the unnormalized four-scale MILO mask for NCHW inputs."""
        target_s3, prediction_s3 = target, prediction
        target_s2 = F.avg_pool2d(target_s3, 2, count_include_pad=False)
        prediction_s2 = F.avg_pool2d(prediction_s3, 2, count_include_pad=False)
        target_s1 = F.avg_pool2d(target_s2, 2, count_include_pad=False)
        prediction_s1 = F.avg_pool2d(prediction_s2, 2, count_include_pad=False)
        target_s0 = F.avg_pool2d(target_s1, 2, count_include_pad=False)
        prediction_s0 = F.avg_pool2d(prediction_s1, 2, count_include_pad=False)

        batch_size = prediction.shape[0]
        mask = prediction.new_zeros(
            batch_size,
            1,
            target_s0.shape[-2] // 2,
            target_s0.shape[-1] // 2,
        )

        for target_scale, prediction_scale in (
            (target_s0, prediction_s0),
            (target_s1, prediction_s1),
            (target_s2, prediction_s2),
            (target_s3, prediction_s3),
        ):
            mask = self._process_scale(mask, target_scale, prediction_scale)

        return mask

    def _process_scale(
        self, mask: Tensor, target: Tensor, prediction: Tensor
    ) -> Tensor:
        mask = F.interpolate(
            mask,
            size=target.shape[-2:],
            mode="bilinear",
            align_corners=True,
        )
        inputs = torch.cat((target, prediction, mask), dim=1)
        return self.mask_finder(inputs) + mask

    def _normalize_mask(self, mask: Tensor) -> Tensor:
        """Normalize and smoothly clip mask values."""
        log_mask = torch.log(mask + self.eps)

        std, mean = torch.std_mean(log_mask.flatten(1, 3), dim=1)
        std = std[:, None, None, None]
        mean = mean[:, None, None, None]
        standardized = (log_mask - mean) / (std + self.eps)

        log_range = math.log(self.max_weight_ratio)
        clipping_scale = log_range / math.log(self.target_weight_ratio)

        clipped = torch.tanh(standardized / clipping_scale) * clipping_scale
        clipped = clipped * (log_range / 2.0 / clipping_scale)
        return torch.exp(clipped)

    def normalized_mask(self, prediction: Tensor, target: Tensor) -> Tensor:
        """Return the normalized MILO spatial mask.

        Backpropagate through the mask with caution. Our implementation detaches 
        the mask from the loss computation to prevent the reconstruction model 
        from cheating the loss and producing artifacts.

        ``prediction`` and ``target`` are not interchangeable. The mask predictor
        is asymmetric and expects the reconstructed or distorted image first and
        the reference image second.

        Both inputs must be floating-point RGB images in the ``[0, 1]`` range and
        have shapes ending in ``(3, H, W)``. Any number of leading dimensions is
        supported. Spatial dimensions must be at least 16 pixels.
        """
        prediction_4d, target_4d, leading_shape = self._broadcast_and_flatten(
            prediction, target
        )
        mask = self._normalize_mask(self._raw_mask(prediction_4d, target_4d))
        height, width = prediction_4d.shape[-2:]
        return mask.reshape(*leading_shape, 1, height, width)

    def forward(self, prediction: Tensor, target: Tensor) -> Tensor:
        """Return the scalar MILO weighted L1 loss.

        ``prediction`` and ``target`` are not interchangeable. The mask predictor
        is asymmetric and expects the reconstructed or distorted image first and
        the reference image second.

        Both inputs must be floating-point RGB images in the ``[0, 1]`` range and
        have shapes ending in ``(3, H, W)``. Any number of leading dimensions is
        supported. Spatial dimensions must be at least 16 pixels.
        """
        prediction_4d, target_4d, _ = self._broadcast_and_flatten(
            prediction, target
        )

        with torch.no_grad():
            mask = self._normalize_mask(self._raw_mask(prediction_4d, target_4d))

        return (prediction_4d - target_4d).abs().mul(mask).mean()
