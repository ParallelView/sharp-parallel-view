# SHARP in ComfyUI

The custom nodes use the same Apple SHARP predictor, stereo cameras, and video pipeline as this project. They run inside ComfyUI and use its model and output directories.

## Install

With ComfyUI's Python environment activated, run the following from the root of the SHARP checkout. Set `COMFYUI_DIR` to your ComfyUI directory.

```bash
COMFYUI_DIR=/path/to/ComfyUI
python -m pip install -e "$PWD"
ln -s "$PWD/comfyui" "$COMFYUI_DIR/custom_nodes/ComfyUI-SHARP"
```

On Windows, copy the `comfyui` directory to `ComfyUI/custom_nodes/ComfyUI-SHARP` if you prefer to avoid creating a directory symlink. Restart ComfyUI after installing.

The **Load SHARP Model** node downloads [Apple's checkpoint](https://ml-site.cdn-apple.com/models/sharp/sharp_2572gikvuh.pt) on first use. To use a local copy, place its `.pt` file in `ComfyUI/models/sharp/` and select it in the node.

PLY prediction can run with ComfyUI's CPU mode. The rendering nodes require NVIDIA CUDA and a working `gsplat` installation for ComfyUI's PyTorch build. Frame extraction requires `ffmpeg`. Full video conversion also requires `ffprobe` on the server PATH, and MP4 conversion uses the `h264_nvenc` encoder.

## Photo workflow

1. Open [sharp-photo.json](workflows/sharp-photo.json) in ComfyUI.
2. Upload or select a photo in **Load SHARP Photo**, then queue the workflow. The loader passes EXIF focal length to the predictor when available. You can also connect a standard ComfyUI `IMAGE` input containing one RGB image and set `focal_length_px` to `0` for the SHARP estimate.
3. Look in `ComfyUI/output/SHARP/` for the Gaussian splat `.ply` and the left-eye-first side-by-side stereo PNG. **Save Image** also shows the PNG in the graph.

Unmute **Save SHARP Orbit Video** for the 30 fps camera-trajectory MP4 or **Save SHARP Stereo Depth Sweep** for a ZIP of labeled stereo PNGs at the selected percentages. For PLY-only operation, mute **Save Image** and leave the two optional output nodes muted.

For an interactive 3D view, put the exported PLY in `ComfyUI/input/3d/` and open it with ComfyUI's **Load 3D** node in a build with Gaussian splat support.

## Video workflow

1. Open [sharp-video.json](workflows/sharp-video.json) in ComfyUI.
2. Upload or select a clip or animated GIF in **Load SHARP Video or GIF**. You can also put the file in `ComfyUI/input/` and refresh the node list.
3. Queue the workflow for left-eye-first stereo, or select **shifted view** for a single view. The default output rate is capped at 12 fps. Set `output_fps` to `0` for the source rate. **Convert Video with SHARP** previews its result and writes MP4 with source audio when present, or an animated GIF when the input is a GIF.

For one frame, connect **Load SHARP Video or GIF** to **Extract SHARP Video Frame** and wire its image and focal-length outputs into **Predict SHARP Scene** in the photo workflow.

Live camera and screen capture stay in the project's browser interface.
