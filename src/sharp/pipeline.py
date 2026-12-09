"""Shared SHARP prediction and rendering for the web app and ComfyUI."""

import re
from contextlib import nullcontext
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from sharp.utils.gaussians import (
    Gaussians3D, GaussiansWithCovariances, SceneMetaData, apply_transform,
    transform_covariances,
)

DEFAULT_MODEL_URL = "https://ml-site.cdn-apple.com/models/sharp/sharp_2572gikvuh.pt"
STEREO_SWEEP_PERCENTAGES = (100, 300, 600, 900, 1200, 1600)
VIDEO_PREDICTION_MODES = {
    "standard": (1536, True, 35),
    "mixed": (1536, True, 35),
    "fewer_tiles": (1536, False, 21),
    "compact": (768, False, 6),
    "draft": (384, False, 3),
}


@torch.no_grad()
def predict_images(
    model, images: np.ndarray, f_px: float, device: torch.device, direct_covariances=False,
    *, use_bf16=False, fewer_tiles=False, prediction_size=1536,
) -> Gaussians3D | GaussiansWithCovariances:
    """Predict a batch with shared source dimensions and focal length."""
    internal_shape = (prediction_size, prediction_size)
    image_pt = torch.from_numpy(images).to(device).permute(0, 3, 1, 2).float() / 255.0
    count, _, height, width = image_pt.shape
    disparity_factor = image_pt.new_full((count,), f_px / width)

    image_resized = F.interpolate(
        image_pt, size=internal_shape, mode="bilinear", align_corners=True
    )
    precision = torch.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else nullcontext()
    if fewer_tiles:
        encoder = model.monodepth_model.monodepth_predictor.encoder
        previous_overlap = encoder.use_patch_overlap
        previous_reduction = encoder.pyramid_reduction
        encoder.use_patch_overlap = False
        encoder.pyramid_reduction = model.internal_resolution() // prediction_size
    try:
        with precision:
            gaussians_ndc = model(image_resized, disparity_factor)
    finally:
        if fewer_tiles:
            encoder.use_patch_overlap = previous_overlap
            encoder.pyramid_reduction = previous_reduction

    if use_bf16:
        gaussians_ndc = Gaussians3D(*(value.float() for value in gaussians_ndc))

    # Centered intrinsics and an identity camera give a diagonal unprojection.
    # Its analytic inverse avoids a CUDA synchronization for a 4x4 matrix solve.
    transform = image_pt.new_tensor([
        [width / (2 * f_px), 0, 0, 0],
        [0, height / (2 * f_px), 0, 0],
        [0, 0, 1, 0],
    ])
    if direct_covariances:
        return transform_covariances(gaussians_ndc, transform)
    return apply_transform(gaussians_ndc, transform)


def predict_image(model, image: np.ndarray, f_px: float, device: torch.device) -> Gaussians3D:
    return predict_images(model, image[None].copy(), f_px, device)


@torch.no_grad()
def render_novel_views(
    gaussians: Gaussians3D | GaussiansWithCovariances,
    metadata: SceneMetaData,
    depth_strength: float,
    stereo: bool,
    renderer,
    *, color_only=False,
):
    """Render one shifted camera, or a left-eye-first stereo pair."""

    width, height = metadata.resolution_px
    focal = metadata.focal_length_px
    points = gaussians.mean_vectors
    depth = points[0, ::64, 2]
    depth = depth[torch.isfinite(depth) & (depth > 0)]
    if depth.numel() == 0:
        raise ValueError("The scene has no visible depth for stereo rendering.")

    # Shift the principal points to align the views at the median scene depth.
    eye_shift_px = 0.005 * width * depth_strength
    half_baseline = depth.median() * eye_shift_px / focal
    intrinsics = points.new_tensor([
        [focal, 0, (width - 1) / 2, 0],
        [0, focal, (height - 1) / 2, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
    ])
    cameras = []
    for eye in ((-1, 1) if stereo else (1,)):
        extrinsics = torch.eye(4, device=points.device, dtype=points.dtype)
        extrinsics[0, 3] = -eye * half_baseline
        eye_intrinsics = intrinsics.clone()
        eye_intrinsics[0, 2] += eye * eye_shift_px
        cameras.append((extrinsics, eye_intrinsics))

    if color_only:
        extrinsics, intrinsics = zip(*cameras)
        colors = renderer.render_color_views(
            gaussians, torch.stack(extrinsics), torch.stack(intrinsics), width, height
        )
    else:
        colors = (
            renderer(gaussians, extrinsics[None], intrinsics[None], width, height).color[0]
            for extrinsics, intrinsics in cameras
        )
    views = [(color.permute(1, 2, 0).clamp(0, 1) * 255).to(torch.uint8) for color in colors]

    combined = torch.cat(views, dim=1) if stereo else views[0]
    return combined.cpu().numpy()


def parse_sweep_depths(value):
    """Return unique decimal percentage labels in the order requested."""
    if value is None:
        return tuple(map(str, STEREO_SWEEP_PERCENTAGES))
    depths = []
    for part in value.split(","):
        label = part.strip().removesuffix("%").strip()
        if len(label) > 128 or not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", label):
            raise ValueError("Enter comma-separated nonnegative percentages, such as 75,350.5,2000.")
        if float(label) > 3.4e38:
            raise ValueError("Depth is too large for the stereo renderer.")
        whole, dot, fraction = label.partition(".")
        label = (whole.lstrip("0") or "0") + (dot + fraction.rstrip("0") if fraction.rstrip("0") else "")
        depths.append(label)
    return tuple(dict.fromkeys(depths))


def mark_stereo_percentage(image: Image.Image, percentage: str, font):
    """Place identical screen-plane labels on both eyes of an SBS image."""
    draw = ImageDraw.Draw(image)
    text = f"{percentage}%"
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    padding = max(2, min(image.width // 2, image.height) // 80)
    for eye_x in (0, image.width // 2):
        x, y = eye_x + padding, padding
        draw.rectangle((x, y, x + right - left + 2 * padding, y + bottom - top + 2 * padding),
                       fill="black")
        draw.text((x + padding - left, y + padding - top), text, font=font, fill="white")


def write_stereo_sweep(gaussians, metadata, depths, output, progress=None):
    """Save a ZIP of labeled, left-eye-first stereo images."""
    from sharp.utils.gsplat import GSplatRenderer

    renderer = GSplatRenderer(color_space=metadata.color_space)
    font = ImageFont.load_default(size=max(8, round(min(metadata.resolution_px) * 0.05)))
    with ZipFile(output, "w") as archive:
        for index, percentage in enumerate(depths):
            if progress is not None:
                progress(index, len(depths))
            views = render_novel_views(gaussians, metadata, float(percentage) / 100, True, renderer)
            image = Image.fromarray(views)
            mark_stereo_percentage(image, percentage, font)
            with BytesIO() as encoded:
                image.save(encoded, format="PNG")
                archive.writestr(f"{percentage}% - Stereo.png", encoded.getvalue())
    if progress is not None:
        progress(len(depths), len(depths))


@torch.no_grad()
def write_orbit_video(
    gaussians: Gaussians3D, metadata: SceneMetaData, output_path: Path, progress=None,
):
    """Render the web app's 30 fps camera trajectory to MP4."""
    import imageio.v2 as iio

    from sharp.utils import camera, gsplat

    width, height = metadata.resolution_px
    focal = metadata.focal_length_px
    device = gaussians.mean_vectors.device
    intrinsics = torch.tensor([
        [focal, 0, (width - 1) / 2.0, 0],
        [0, focal, (height - 1) / 2.0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
    ], device=device, dtype=torch.float32)
    camera_model = camera.create_camera_model(gaussians, intrinsics, resolution_px=(width, height))
    trajectory = camera.create_eye_trajectory(
        gaussians, camera.TrajectoryParams(), resolution_px=(width, height), f_px=focal,
    )
    renderer = gsplat.GSplatRenderer(color_space=metadata.color_space)

    output_path.parent.mkdir(exist_ok=True, parents=True)
    with iio.get_writer(str(output_path), fps=30) as writer:
        for index, eye_position in enumerate(trajectory):
            if progress is not None:
                progress(index, len(trajectory))
            info = camera_model.compute(eye_position)
            rendering = renderer(
                gaussians, info.extrinsics[None].to(device), info.intrinsics[None].to(device),
                info.width, info.height,
            )
            color = (rendering.color[0].permute(1, 2, 0) * 255).to(torch.uint8)
            writer.append_data(color.cpu().numpy())
    if progress is not None:
        progress(len(trajectory), len(trajectory))
