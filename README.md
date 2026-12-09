[English](README.md) | [简体中文](README_CN.md) | [繁體中文](README_TW.md) | [日本語](README_JP.md)

# Sharp Parallel View

This fork adds side-by-side stereo photos, video, GIFs, and live camera and
screen preview to Apple SHARP and the neosun100 web application.

It's a pretty significant upgrade and makes it possible to do real time 3D conversion on modern hardware.

The [source license](LICENSE), [model license](LICENSE_MODEL), and
[acknowledgements](ACKNOWLEDGEMENTS) describe the upstream terms. The Docker
build downloads the model checkpoint from Apple.

## ✨ What is SHARP?

SHARP (Sharp Monocular View Synthesis) is an AI model from Apple Research that converts a single 2D photograph into a 3D Gaussian Splat representation. This enables:

- **Photo to 3D**: Transform any photo into an interactive 3D scene
- **Real-time Rendering**: Generated 3DGS can be rendered in real-time
- **Ultra Fast**: Less than 1 second inference on GPU
- **Zero-shot Generalization**: Works on any image without fine-tuning

### Use Cases

| Industry | Application |
|----------|-------------|
| E-commerce | 360° product views from single photo |
| Real Estate | Virtual property tours |
| Social Media | 3D photo effects |
| Gaming/VFX | Rapid 3D asset prototyping |
| AR/VR | Quick environment generation |

> ⚠️ **Note**: SHARP generates small-range view synthesis (±15-30°), not full 360° reconstruction. It's ideal for parallax effects and depth-aware rendering.

## 🚀 Quick Start

### Docker

From the repository root, build and run the fork on a host with NVIDIA Container
Toolkit configured.

```bash
docker build -t sharp-local:dev .
docker run -d --name sharp-dev --restart unless-stopped \
  --runtime=nvidia -e NVIDIA_VISIBLE_DEVICES=all \
  -p 127.0.0.1:8080:8080 sharp-local:dev
```

Open [SHARP](http://localhost:8080) or [API docs](http://localhost:8080/docs).
For Compose, run `docker compose up --build -d`. Compose uses the local fork
image tag and mounts the configured data directory. See [.env.example](.env.example).

## 📦 Features

This Docker image provides three interfaces:

| Interface | Port | Description |
|-----------|------|-------------|
| Web UI | 8080 | Upload images, view 3D results |
| REST API | 8080 | Programmatic access with Swagger docs |
| MCP Server | stdio | AI assistant integration |

## 🌐 Web UI

Access `http://localhost:8080` for the web interface:

- Upload a photo, a batch of photos, or a folder containing photos and GIFs.
  Save individual outputs, download a ZIP, or use direct folder downloads.
- Render videos and GIFs with adjustable FPS, prediction resolution, and up to
  24 frames per batch. When GPU memory runs low, SHARP retries with smaller batches.
- Set stereo depth from 0% to 800% with 200% as the default. Stop a video or GIF
  job to save the processed portion.
- Open **Live Stereo** for camera or screen capture with crop, rotation, a
  floating preview on supported browsers, and an FPS counter.
- Compare watermarked depth settings with
  `python3 scripts/stereo_depth_sweep.py photo.jpg --depths 100 300 900`.

Web outputs are stored under `/tmp/sharp/output` and expire after 24 hours by
default. Set `OUTPUT_RETENTION_SECONDS` to change that duration.

### Save batches directly to Downloads

In Firefox, open `about:debugging#/runtime/this-firefox`, click **Load Temporary
Add-on**, and select `browser-extension/manifest.json`. The extension is removed
when Firefox restarts, so reload it there for the next session.


Load the `browser-extension` directory as an unpacked extension in Chrome or
Chromium. Open the browser's Extensions page, enable **Developer mode**, click
**Load unpacked**, and select that directory. After generating a batch in SHARP,
open **SHARP Folder Downloads** from the browser toolbar and click
**Enable Download folder button**. Then click **Download folder** in SHARP.
Grant access once for your SHARP address. The button appears automatically with batch results on later visits. The browser queues individual files under
`SharpExtracts/<folder name> - YYYY-MM-DD/` in its Downloads directory.

### Live Stereo from another LAN device

Browsers allow capture over HTTP on localhost. A different device needs a trusted
HTTPS connection to the SHARP host. The capture picker uses the camera or screen
of the device viewing the page. Screen sharing also depends on browser support.

1. On Ubuntu, use `hostname -I` to find your LAN IP. Generate certificates with
   `python3 scripts/prepare_lan_https.py 192.168.1.50`, replacing the example IP.
2. Copy **only** `~/sharp-lan-https/sharp-lan-ca.crt` to the client device and install
   it as a trusted root certificate. Keep both private keys on Ubuntu. On iOS and
   iPadOS, also enable full trust for the certificate in
   **Settings → General → About → Certificate Trust Settings**.
3. Rebuild the image and recreate the container with the options below. Download
   any files you want to keep before removing an existing temp-storage container.

```bash
docker build -t sharp-local:dev .
docker stop sharp-dev
docker rm sharp-dev
docker run -d --name sharp-dev --restart unless-stopped \
  --runtime=nvidia -e NVIDIA_VISIBLE_DEVICES=all -p 8080:8080 \
  -v "$HOME/sharp-lan-https/server:/run/sharp-tls:ro" \
  -e SHARP_TLS_CERT=/run/sharp-tls/server.crt \
  -e SHARP_TLS_KEY=/run/sharp-tls/server.key sharp-local:dev
```

Open `https://192.168.1.50:8080/live` from the client device using the same IP
that you used to generate the certificate. With TLS configured this port uses
HTTPS for both local and LAN access. If the host IP changes, rerun the certificate
script with the new IP and restart the container. The existing trusted CA carries over.

## ComfyUI

Run SHARP as a ComfyUI workflow with the included custom nodes. The photo graph
exports a Gaussian splat and a side-by-side stereo image, with optional orbit
video and stereo depth comparisons. The video graph converts uploaded clips
and GIFs frame by frame. [ComfyUI installation and workflows](comfyui/README.md)

## 📡 REST API

### Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Health check |
| POST | `/api/predict` | Generate a scene, stereo image, depth comparison, or video job |
| GET | `/api/video-jobs/{id}` | Poll video or GIF progress |
| POST | `/api/video-jobs/{id}/stop` | Stop and save a partial result |
| POST | `/api/live/frame` | Render one JPEG as live side-by-side stereo |
| GET | `/api/files/{id}.ply` | Download PLY file |
| GET | `/api/files/{id}.mp4` | Download video |
| GET | `/api/gpu/status` | GPU status |
| POST | `/api/gpu/offload` | Release GPU memory |
| GET | `/docs` | Swagger documentation |

### Example: Generate 3D Scene

```bash
# Upload image and generate 3D
curl -X POST http://localhost:8080/api/predict \
  -F "file=@photo.jpg" \
  -F "render_video=true"

# Response
{
  "task_id": "abc123",
  "ply_url": "/api/files/abc123.ply",
  "video_url": "/api/files/abc123.mp4"
}

# Download results
curl -O http://localhost:8080/api/files/abc123.ply
curl -O http://localhost:8080/api/files/abc123.mp4
```

### GPU Management

```bash
# Check GPU status
curl http://localhost:8080/api/gpu/status
# {"device":"cuda","model_loaded":true,"gpu_memory_allocated_mb":2694}

# Release GPU memory
curl -X POST http://localhost:8080/api/gpu/offload
# {"status":"offloaded"}
```

## 🤖 MCP Integration

SHARP includes an MCP (Model Context Protocol) server for AI assistant integration.

### Configuration

Add to your MCP client config (e.g., Claude Desktop):

```json
{
  "mcpServers": {
    "sharp": {
      "command": "docker",
      "args": ["exec", "-i", "sharp-service", "python", "mcp_server.py"]
    }
  }
}
```

### Available Tools

| Tool | Description |
|------|-------------|
| `predict` | Generate 3D from single image |
| `batch_predict` | Process multiple images |
| `gpu_status` | Check GPU status |
| `gpu_offload` | Release GPU memory |
| `get_supported_formats` | List supported image formats |

### MCP Usage Example

```
User: Generate a 3D scene from /path/to/image.jpg

Assistant: I'll generate a 3D Gaussian Splat from that image.
[Calls predict tool with file_path="/path/to/image.jpg"]
Result: PLY file saved to /tmp/sharp/output/image.ply
```

## ⚙️ Configuration

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `PORT` | 8080 | Server port |
| `GPU_IDLE_TIMEOUT` | 300 | Seconds before auto-offload |
| `MODEL_PATH` | (bundled) | Custom model path |

### Hardware Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| GPU | 4GB VRAM | 8GB+ VRAM |
| RAM | 8GB | 16GB |
| Storage | 20GB | 30GB |

## 📁 Project Structure

```
sharp/
├── app.py              # Flask API server
├── gpu_manager.py      # GPU resource management
├── mcp_server.py       # MCP interface
├── templates/          # Web UI templates
├── static/             # Frontend assets
├── src/sharp/          # Core model code
├── Dockerfile          # Container definition
└── docker-compose.yml  # Compose config
```

## 🔧 Tech Stack

- **Model**: Apple SHARP (3D Gaussian Splatting)
- **Backend**: Flask + Gunicorn
- **GPU**: CUDA 12.4 + PyTorch
- **Container**: NVIDIA Docker
- **MCP**: FastMCP

## 📊 Performance

| Metric | Value |
|--------|-------|
| Inference Time | ~1 second |
| Video Rendering | ~80 seconds |
| GPU Memory | ~2.7 GB |
| PLY File Size | ~60 MB |

## 📝 Changelog

### v1.0.0 (2024-12-27)
- Initial release
- Web UI with video preview
- REST API with Swagger docs
- MCP server integration
- Auto GPU memory management

## 📄 License

This project uses Apple's sample code license. See [LICENSE](LICENSE) for details.

## 🙏 Acknowledgements

- [Apple Research](https://machinelearning.apple.com/) - SHARP model
- [3D Gaussian Splatting](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) - Rendering technique

## ⭐ Star History

[![Star History Chart](https://api.star-history.com/svg?repos=neosun100/sharp&type=Date)](https://star-history.com/#neosun100/sharp)

## 📱 关注公众号

![公众号](https://img.aws.xin/uPic/扫码_搜索联合传播样式-标准色版.png)
