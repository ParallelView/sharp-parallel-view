"""Contains utility code for gsplat renderer.

For licensing see accompanying LICENSE file.
Copyright (C) 2025 Apple Inc. All Rights Reserved.
"""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import gsplat
import torch
from torch import nn

from sharp.utils import color_space as cs_utils
from sharp.utils import io, vis
from sharp.utils.gaussians import BackgroundColor, Gaussians3D, GaussiansWithCovariances


class RenderingOutputs(NamedTuple):
    """Outputs of 3D Gaussians renderer."""

    color: torch.Tensor
    depth: torch.Tensor
    alpha: torch.Tensor


def write_renderings(rendering: RenderingOutputs, output_folder: Path, filename: str):
    """Write rendered color/depth/alpha to files."""
    batch_size = len(rendering.color)
    if batch_size != 1:
        raise RuntimeError("We only support saving rendering of batch size = 1")

    def _save_image_tensor(tensor: torch.Tensor, suffix: str):
        np_array = tensor.permute(1, 2, 0).numpy()
        io.save_image(np_array, (output_folder / filename).with_suffix(suffix))

    color = (rendering.color[0].cpu() * 255.0).to(dtype=torch.uint8)
    colorized_depth = vis.colorize_depth(rendering.depth[0], val_max=100.0)
    colorized_alpha = vis.colorize_alpha(rendering.alpha[0])

    _save_image_tensor(color, ".color.png")
    _save_image_tensor(colorized_depth, ".depth.png")
    _save_image_tensor(colorized_alpha, ".alpha.png")


class GSplatRenderer(nn.Module):
    """Module to render 3D Gaussians to images using gsplat."""

    color_space: cs_utils.ColorSpace
    background_color: BackgroundColor

    def __init__(
        self,
        color_space: cs_utils.ColorSpace = "sRGB",
        background_color: BackgroundColor = "black",
        low_pass_filter_eps: float = 0.0,
    ) -> None:
        """Initialize gsplat renderer.

        Args:
            color_space: The color space to use for rendering.
            background_color: The background color to use for rendering.
            low_pass_filter_eps: The epsilon value for the low pass filter.
        """
        super().__init__()
        self.color_space = color_space
        self.background_color = background_color
        self.low_pass_filter_eps = low_pass_filter_eps

    def forward(
        self,
        gaussians: Gaussians3D | GaussiansWithCovariances,
        extrinsics: torch.Tensor,
        intrinsics: torch.Tensor,
        image_width: int,
        image_height: int,
    ) -> RenderingOutputs:
        """Predict images from gaussians.

        Args:
            gaussians: The Gaussians to render.
            extrinsics: The extrinsics of the camera to render to in OpenCV format.
            intrinsics: The intriniscs of the camera to render to in OpenCV format.
            image_width: The desired output image width.
            image_height: The desired output image height.
        """
        batch_size = len(gaussians.mean_vectors)
        outputs_list: list[RenderingOutputs] = []

        for ib in range(batch_size):
            colors, alphas = self._rasterize_scene(
                gaussians, ib, extrinsics[ib : ib + 1], intrinsics[ib : ib + 1],
                image_width, image_height, "RGB+D",
            )
            rendered_alpha = alphas.permute(0, 3, 1, 2)
            rendered_color = self._display_color(colors[..., :3], rendered_alpha)
            rendered_depth_unnormalized = colors[..., 3:4].permute(0, 3, 1, 2)

            # Normalize the depth by alpha.
            rendered_depth = rendered_depth_unnormalized / torch.clip(rendered_alpha, min=1e-8)

            outputs = RenderingOutputs(
                color=rendered_color,
                depth=rendered_depth,
                alpha=rendered_alpha,
            )
            outputs_list.append(outputs)

        return RenderingOutputs(
            color=torch.cat([item.color for item in outputs_list], dim=0).contiguous(),
            depth=torch.cat([item.depth for item in outputs_list], dim=0).contiguous(),
            alpha=torch.cat([item.alpha for item in outputs_list], dim=0).contiguous(),
        )

    def _rasterize_scene(
        self, gaussians, index, extrinsics, intrinsics, width, height, render_mode
    ):
        if isinstance(gaussians, GaussiansWithCovariances):
            geometry = {"quats": None, "scales": None, "covars": gaussians.covariances[index]}
        else:
            geometry = {"quats": gaussians.quaternions[index], "scales": gaussians.singular_values[index]}
        colors, alphas, _ = gsplat.rendering.rasterization(
            means=gaussians.mean_vectors[index],
            opacities=gaussians.opacities[index],
            colors=gaussians.colors[index],
            viewmats=extrinsics,
            Ks=intrinsics[:, :3, :3],
            width=width,
            height=height,
            render_mode=render_mode,
            rasterize_mode="classic",
            absgrad=False,
            packed=False,
            eps2d=self.low_pass_filter_eps,
            **geometry,
        )
        return colors, alphas

    def _display_color(self, colors, alpha):
        rgb = self.compose_with_background(colors.permute(0, 3, 1, 2), alpha, self.background_color)
        if self.color_space == "linearRGB":
            return cs_utils.linearRGB2sRGB(rgb)
        return rgb

    def render_color_views(self, gaussians, extrinsics, intrinsics, width, height):
        """Render several cameras of one scene without a depth image."""
        try:
            return self._render_rgb(gaussians, extrinsics, intrinsics, width, height)
        except torch.cuda.OutOfMemoryError:
            if len(extrinsics) == 1:
                raise

        # Fall back to one eye at a time under memory pressure.
        torch.cuda.empty_cache()
        views = [
            self._render_rgb(gaussians, extrinsics[eye : eye + 1], intrinsics[eye : eye + 1], width, height)
            for eye in range(len(extrinsics))
        ]
        return torch.cat(views, dim=0)

    def _render_rgb(self, gaussians, extrinsics, intrinsics, width, height):
        colors, alphas = self._rasterize_scene(
            gaussians, 0, extrinsics, intrinsics, width, height, "RGB"
        )
        return self._display_color(colors, alphas.permute(0, 3, 1, 2))

    @staticmethod
    def compose_with_background(
        rendered_rgb: torch.Tensor,
        rendered_alpha: torch.Tensor,
        background_color: BackgroundColor,
    ) -> torch.Tensor:
        """Compose rendered RGB with background color."""
        if background_color == "black":
            return rendered_rgb
        elif background_color == "white":
            return rendered_rgb + (1.0 - rendered_alpha)
        elif background_color == "random_color":
            return (
                rendered_rgb
                + (1.0 - rendered_alpha)
                * torch.rand(3, dtype=rendered_rgb.dtype, device=rendered_rgb.device)[
                    None, :, None, None
                ]
            )
        elif background_color == "random_pixel":
            return rendered_rgb + (1.0 - rendered_alpha) * torch.rand_like(rendered_rgb)
        else:
            raise ValueError("Unsupported BackgroundColor type.")
