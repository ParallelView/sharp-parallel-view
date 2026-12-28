"""ComfyUI nodes for Apple SHARP monocular view synthesis."""

import math
import shutil
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

import folder_paths
import numpy as np
import torch
from comfy import model_management
from comfy.model_patcher import ModelPatcher
from comfy.utils import ProgressBar

from sharp.models import PredictorParams, create_predictor
from sharp.pipeline import (
    DEFAULT_MODEL_URL,
    STEREO_SWEEP_PERCENTAGES,
    VIDEO_PREDICTION_MODES,
    parse_sweep_depths,
    predict_images,
    render_novel_views,
    write_orbit_video,
    write_stereo_sweep,
)
from sharp.utils import io as sharp_io
from sharp.utils.gaussians import Gaussians3D, SceneMetaData, save_ply
from sharp.video_processing import VIDEO_EXTENSIONS, extract_video_frame, process_video

CATEGORY = "SHARP"
CHECKPOINT_FOLDER = "sharp"
DEFAULT_CHECKPOINT = "Download Apple's SHARP checkpoint"
VIEWS = ["side-by-side stereo", "shifted view"]
folder_paths.add_model_folder_path(
    CHECKPOINT_FOLDER, str(Path(folder_paths.models_dir) / CHECKPOINT_FOLDER)
)


class Scene(NamedTuple):
    gaussians: Gaussians3D
    metadata: SceneMetaData


def input_choices(extensions):
    files, _ = folder_paths.recursive_search(folder_paths.get_input_directory())
    return [""] + sorted(name for name in files if Path(name).suffix.lower() in extensions)


def input_path(filename):
    directory = Path(folder_paths.get_input_directory()).resolve()
    path = (directory / filename).resolve()
    if not path.is_relative_to(directory) or not path.is_file():
        raise ValueError("Choose a file in the ComfyUI input directory.")
    return path


def file_version(path):
    info = path.stat()
    return str(path), info.st_mtime_ns, info.st_size


def image_tensor(pixels):
    return torch.tensor(pixels, dtype=torch.float32).div_(255).unsqueeze(0)


def load_predictor(patcher):
    model_management.load_models_gpu([patcher], force_full_load=True)
    return patcher.model, patcher.load_device


def render_device():
    device = model_management.get_torch_device()
    if device.type != "cuda" or torch.version.hip is not None or not torch.cuda.is_available():
        raise RuntimeError("SHARP rendering requires an NVIDIA CUDA GPU in ComfyUI.")
    return device


def require_media_tools(*commands):
    missing = [command for command in commands if shutil.which(command) is None]
    if missing:
        names = ", ".join(missing)
        raise RuntimeError(f"Install these tools and add them to ComfyUI's PATH: {names}.")


def prefix(default):
    return ("STRING", {"default": f"SHARP/{default}"})


def depth():
    return ("FLOAT", {"default": 2.0, "min": 0.0, "max": 8.0, "step": 0.01})


def progress_callback():
    bar = ProgressBar(1)

    def progress(done, total):
        model_management.throw_exception_if_processing_interrupted()
        bar.update_absolute(done, total if total is not None else done + 1)

    return progress


@contextmanager
def output_file(filename_prefix, extension, resolution=(0, 0)):
    directory, name, counter, subfolder, _ = folder_paths.get_save_image_path(
        filename_prefix, folder_paths.get_output_directory(), *resolution
    )
    filename = f"{name}_{counter:05d}.{extension}"
    record = {"filename": filename, "subfolder": subfolder, "type": "output"}
    with TemporaryDirectory(prefix=".sharp-", dir=directory) as temporary:
        staged = Path(temporary) / filename
        yield staged, record
        staged.replace(Path(directory) / filename)


def saved_file(record):
    relative_path = Path(record["subfolder"]) / record["filename"]
    return {"ui": {"text": [str(relative_path)], "files": [record]}}


def video_preview(record):
    return {"ui": {"images": [record], "animated": [True]}}


class LoadSHARP:
    CATEGORY = CATEGORY
    RETURN_TYPES = ("SHARP_MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load"

    @classmethod
    def INPUT_TYPES(cls):
        checkpoints = set()
        for directory in folder_paths.get_folder_paths(CHECKPOINT_FOLDER):
            files, _ = folder_paths.recursive_search(directory)
            checkpoints.update(name for name in files if Path(name).suffix.lower() == ".pt")
        return {"required": {"checkpoint": ([DEFAULT_CHECKPOINT, *sorted(checkpoints)],)}}

    @classmethod
    def IS_CHANGED(cls, checkpoint):
        if checkpoint == DEFAULT_CHECKPOINT:
            return checkpoint
        return file_version(Path(folder_paths.get_full_path_or_raise(CHECKPOINT_FOLDER, checkpoint)))

    def load(self, checkpoint):
        if checkpoint == DEFAULT_CHECKPOINT:
            weights = torch.hub.load_state_dict_from_url(
                DEFAULT_MODEL_URL, map_location="cpu", weights_only=True,
            )
        else:
            path = folder_paths.get_full_path_or_raise(CHECKPOINT_FOLDER, checkpoint)
            weights = torch.load(path, map_location="cpu", weights_only=True)
        model = create_predictor(PredictorParams())
        model.load_state_dict(weights)
        return (ModelPatcher(model.eval(), model_management.get_torch_device(), torch.device("cpu")),)


class LoadSHARPPhoto:
    CATEGORY = CATEGORY
    RETURN_TYPES = ("IMAGE", "FLOAT")
    RETURN_NAMES = ("image", "focal_length_px")
    FUNCTION = "load"

    @classmethod
    def INPUT_TYPES(cls):
        extensions = {ext.lower() for ext in sharp_io.get_supported_image_extensions()} - {".gif"}
        return {"required": {"photo": (input_choices(extensions), {"image_upload": True})}}

    @classmethod
    def IS_CHANGED(cls, photo):
        return file_version(input_path(photo))

    def load(self, photo):
        pixels, _, focal = sharp_io.load_rgb(input_path(photo))
        return image_tensor(pixels), float(focal)


class LoadSHARPVideo:
    CATEGORY = CATEGORY
    RETURN_TYPES = ("SHARP_VIDEO_FILE",)
    RETURN_NAMES = ("video_file",)
    FUNCTION = "load"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"video": (input_choices(VIDEO_EXTENSIONS), {"video_upload": True})}}

    @classmethod
    def IS_CHANGED(cls, video):
        return file_version(input_path(video))

    def load(self, video):
        return (input_path(video),)


class ExtractSHARPVideoFrame:
    CATEGORY = CATEGORY
    RETURN_TYPES = ("IMAGE", "FLOAT")
    RETURN_NAMES = ("image", "focal_length_px")
    FUNCTION = "extract"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "video_file": ("SHARP_VIDEO_FILE",),
            "seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "step": 0.01}),
        }}

    def extract(self, video_file, seconds):
        require_media_tools("ffmpeg")
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("Choose a nonnegative video frame time.")
        with TemporaryDirectory(prefix="sharp-frame-") as directory:
            frame = Path(directory) / "frame.png"
            extract_video_frame(video_file, frame, seconds)
            pixels, _, focal = sharp_io.load_rgb(frame)
        return image_tensor(pixels), float(focal)


class PredictSHARPScene:
    CATEGORY = CATEGORY
    RETURN_TYPES = ("SHARP_SCENE",)
    RETURN_NAMES = ("scene",)
    FUNCTION = "predict"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("SHARP_MODEL",),
            "image": ("IMAGE",),
            "focal_length_px": ("FLOAT", {
                "default": 0.0, "min": 0.0,
                "tooltip": "Use 0 to estimate focal length when the input has no EXIF metadata.",
            }),
        }}

    def predict(self, model, image, focal_length_px):
        if image.ndim != 4 or image.shape[0] != 1 or image.shape[-1] != 3:
            raise ValueError("SHARP Scene expects one RGB image.")
        _, height, width, _ = image.shape
        focal = focal_length_px or sharp_io.convert_focallength(width, height)
        if not math.isfinite(focal) or focal <= 0:
            raise ValueError("Focal length must be positive.")
        predictor, device = load_predictor(model)
        pixels = image.mul(255).clamp(0, 255).round().to(device="cpu", dtype=torch.uint8).numpy()
        gaussians = predict_images(predictor, pixels, focal, device)
        metadata = SceneMetaData(focal, (width, height), "linearRGB")
        return (Scene(gaussians.to(torch.device("cpu")), metadata),)


class SaveSHARPPly:
    CATEGORY = CATEGORY
    RETURN_TYPES = ()
    OUTPUT_NODE = True
    FUNCTION = "save"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"scene": ("SHARP_SCENE",), "filename_prefix": prefix("scene")}}

    def save(self, scene, filename_prefix):
        width, height = scene.metadata.resolution_px
        with output_file(filename_prefix, "ply", (width, height)) as (path, record):
            save_ply(scene.gaussians, scene.metadata.focal_length_px, (height, width), path)
        return saved_file(record)


class RenderSHARPViews:
    CATEGORY = CATEGORY
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "render"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "scene": ("SHARP_SCENE",),
            "view": (VIEWS,),
            "depth_strength": depth(),
        }}

    def render(self, scene, view, depth_strength):
        device = render_device()
        from sharp.utils.gsplat import GSplatRenderer

        renderer = GSplatRenderer(color_space=scene.metadata.color_space)
        pixels = render_novel_views(
            scene.gaussians.to(device), scene.metadata, depth_strength, view == VIEWS[0], renderer
        )
        return (image_tensor(pixels),)


class RenderSHARPOrbit:
    CATEGORY = CATEGORY
    RETURN_TYPES = ()
    OUTPUT_NODE = True
    FUNCTION = "render"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"scene": ("SHARP_SCENE",), "filename_prefix": prefix("orbit")}}

    def render(self, scene, filename_prefix):
        device = render_device()
        with output_file(filename_prefix, "mp4", scene.metadata.resolution_px) as (path, record):
            write_orbit_video(
                scene.gaussians.to(device), scene.metadata, path, progress_callback()
            )
        return video_preview(record)


class SaveSHARPStereoSweep:
    CATEGORY = CATEGORY
    RETURN_TYPES = ()
    OUTPUT_NODE = True
    FUNCTION = "save"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "scene": ("SHARP_SCENE",),
            "percentages": ("STRING", {"default": ", ".join(map(str, STEREO_SWEEP_PERCENTAGES))}),
            "filename_prefix": prefix("stereo_depths"),
        }}

    def save(self, scene, percentages, filename_prefix):
        device = render_device()
        depths = parse_sweep_depths(percentages)
        with output_file(filename_prefix, "zip", scene.metadata.resolution_px) as (path, record):
            write_stereo_sweep(
                scene.gaussians.to(device), scene.metadata, depths, path, progress_callback()
            )
        return saved_file(record)


class ConvertSHARPVideo:
    CATEGORY = CATEGORY
    RETURN_TYPES = ()
    OUTPUT_NODE = True
    FUNCTION = "convert"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("SHARP_MODEL",),
            "video_file": ("SHARP_VIDEO_FILE",),
            "view": (VIEWS,),
            "depth_strength": depth(),
            "output_fps": ("INT", {"default": 12, "min": 0, "max": 120,
                                   "tooltip": "Use 0 to keep the source frame rate."}),
            "prediction_mode": (list(VIDEO_PREDICTION_MODES),),
            "batch_size": ("INT", {"default": 1, "min": 1, "max": 24}),
            "gpu_fast_mode": ("BOOLEAN", {"default": False}),
            "filename_prefix": prefix("converted"),
        }}

    def convert(
        self, model, video_file, view, depth_strength, output_fps, prediction_mode, batch_size,
        gpu_fast_mode, filename_prefix,
    ):
        render_device()
        require_media_tools("ffmpeg", "ffprobe")
        from sharp.utils.gsplat import GSplatRenderer

        predictor, device = load_predictor(model)
        stereo = view == VIEWS[0]
        if not stereo:
            depth_strength = 1.0  # Match the web app's shifted-view video.
        output_format = "gif" if video_file.suffix.lower() == ".gif" else "mp4"
        size, overlap, _ = VIDEO_PREDICTION_MODES[prediction_mode]
        bf16 = prediction_mode != "standard" and torch.cuda.is_bf16_supported(including_emulation=False)
        renderer = GSplatRenderer(color_space="linearRGB")

        def render_chunk(frames, width, height):
            images = np.stack([np.frombuffer(frame, dtype=np.uint8) for frame in frames])
            focal = sharp_io.convert_focallength(width, height)
            scenes = predict_images(
                predictor, images.reshape(len(frames), height, width, 3), focal,
                device, gpu_fast_mode, use_bf16=bf16, fewer_tiles=not overlap, prediction_size=size,
            )
            metadata = SceneMetaData(focal, (width, height), "linearRGB")
            rendered = []
            for i in range(len(frames)):
                model_management.throw_exception_if_processing_interrupted()
                scene = type(scenes)(*(value[i:i + 1] for value in scenes))
                rendered.append(
                    render_novel_views(scene, metadata, depth_strength, stereo, renderer).tobytes()
                )
            return rendered

        def render_batch(frames, width, height):
            nonlocal batch_size, gpu_fast_mode
            results = []
            while len(results) < len(frames):
                offset = len(results)
                chunk = frames[offset:offset + batch_size]
                model_management.throw_exception_if_processing_interrupted()
                try:
                    results.extend(render_chunk(chunk, width, height))
                    continue
                except torch.cuda.OutOfMemoryError:
                    if len(chunk) > 1:
                        batch_size = len(chunk) - 1
                    elif gpu_fast_mode:
                        gpu_fast_mode = False
                    else:
                        raise
                torch.cuda.empty_cache()
            return results

        with output_file(filename_prefix, output_format) as (path, record):
            process_video(
                video_file, path, output_fps or None, stereo, render_batch, progress_callback(),
                torch.cuda.empty_cache, lambda: batch_size, lambda: False, output_format,
            )
        return video_preview(record)


NODE_CLASS_MAPPINGS = {
    "SHARPLoadModel": LoadSHARP,
    "SHARPLoadPhoto": LoadSHARPPhoto,
    "SHARPLoadVideo": LoadSHARPVideo,
    "SHARPExtractVideoFrame": ExtractSHARPVideoFrame,
    "SHARPPredictScene": PredictSHARPScene,
    "SHARPSavePLY": SaveSHARPPly,
    "SHARPRenderViews": RenderSHARPViews,
    "SHARPRenderOrbit": RenderSHARPOrbit,
    "SHARPSaveStereoSweep": SaveSHARPStereoSweep,
    "SHARPConvertVideo": ConvertSHARPVideo,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SHARPLoadModel": "Load SHARP Model",
    "SHARPLoadPhoto": "Load SHARP Photo",
    "SHARPLoadVideo": "Load SHARP Video or GIF",
    "SHARPExtractVideoFrame": "Extract SHARP Video Frame",
    "SHARPPredictScene": "Predict SHARP Scene",
    "SHARPSavePLY": "Save SHARP Gaussian PLY",
    "SHARPRenderViews": "Render SHARP Views",
    "SHARPRenderOrbit": "Save SHARP Orbit Video",
    "SHARPSaveStereoSweep": "Save SHARP Stereo Depth Sweep",
    "SHARPConvertVideo": "Convert Video with SHARP",
}
