# frigate-deepx-detector

A lightweight bridge that enables [Frigate NVR](https://frigate.video/) to use the **DEEPX DX_M1 NPU** for hardware-accelerated YOLO object detection.

It exposes a [DeepStack](https://www.deepstack.cc/)-compatible HTTP API (`/v1/vision/detection`) that Frigate natively supports, allowing the DX_M1's three NPU cores to handle object detection alongside or instead of a Coral EdgeTPU.

## How It Works

```
Frigate NVR (Docker)
    |
    | POST /v1/vision/detection (image bytes)
    v
frigate-deepx-detector (FastAPI server, port 6000)
    |
    | 1. Decode JPEG/PNG
    | 2. Letterbox resize to 640x640
    | 3. BGR -> RGB
    v
DEEPX dx_engine (InferenceEngine)
    |
    | NPU inference on DX_M1
    v
YOLO post-processing (NMS)
    |
    | JSON: {predictions: [{label, confidence, x_min, y_min, ...}]}
    v
Frigate (processes detections)
```

## Performance

Benchmarked on DEEPX DX_M1 (M.2, PCIe Gen3 x4, 3x NPU cores @ 1 GHz):

| Model | NPU Inference | End-to-End Latency | Throughput |
|-------|--------------|-------------------|------------|
| YOLOv8N | ~25 ms | ~235 ms | ~40 FPS |
| YOLOv7 | ~42 ms | ~280 ms | ~24 FPS |
| YOLOv5S | ~42 ms | ~280 ms | ~24 FPS |

End-to-end latency includes HTTP transport, image decode, preprocessing, NPU inference, NMS, and JSON serialization. Frigate reports the NPU inference component as ~28 ms.

## Supported Models

Any YOLO `.dxnn` model compiled for the DX_M1 with standard COCO output:

| Format | Output Shape | Models |
|--------|-------------|--------|
| YOLOv8 | `(1, 84, N)` | YOLOv8N, YOLOv8S, etc. |
| YOLOv5/v7 | `(1, N, 85)` | YOLOv5S, YOLOv7, YOLOv9S, YOLOX-S |

All models use 640x640 RGB input and detect the 80 COCO classes (person, car, dog, etc.). The model format is auto-detected from the output tensor shape.

Pre-compiled `.dxnn` models are available in the DEEPX Model Zoo (included with the DX-RT SDK).

## Prerequisites

### 1. DEEPX DX_M1 Hardware

The NPU must be installed and visible:

```bash
lspci | grep -i deepx
# Expected: DEEPX Co., Ltd. DX_M1
```

### 2. DXRT Drivers

The kernel modules must be loaded:

```bash
lsmod | grep dx
# Expected: dxrt_driver, dx_dma

ls -la /dev/accel/accel0
# Expected: crw-rw---- 1 root render 261, 0 ...
```

Install from the DEEPX SDK:
```bash
sudo dpkg -i dxrt-driver-dkms_*.deb
```

### 3. DEEPX DX-RT SDK

The `dx_engine` Python package provides the `InferenceEngine` class that communicates with the NPU. It is proprietary software from [DEEPX](https://deepx.ai/) and cannot be redistributed with this project.

Obtain the DX-RT SDK from DEEPX and install `dx_engine` using one of these methods:

**Option A** — pip install from the SDK wheel (if available):
```bash
pip install /path/to/dx-engine-*.whl
```

**Option B** — Set PYTHONPATH to the SDK's site-packages:
```bash
export PYTHONPATH=/path/to/dx-runtime/venv-dx-runtime/lib/python3.12/site-packages
```

### 4. Compiled Model File

You need a `.dxnn` model file. The DEEPX Model Zoo (included with the SDK) provides pre-compiled models including `YoloV8N.dxnn` (recommended, 8.5 MB).

### 5. Python 3.10+

Required for the bridge server. Python 3.12 is recommended to match the DX-RT SDK.

## Installation

### Option A: pip + systemd (bare metal)

```bash
# Clone the repository
git clone https://github.com/jpmchia/frigate-deepx-detector.git
cd frigate-deepx-detector

# Create virtual environment and install dependencies
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Copy your model file
cp /path/to/YoloV8N.dxnn ./model.dxnn

# Test it works
python server.py --model ./model.dxnn --port 6000
# In another terminal:
curl -s http://localhost:6000/
# Expected: {"success":true,"message":"DEEPX Frigate Bridge","version":"1.0.0"}
```

To install as a systemd service:

```bash
# Create a service account with NPU access
sudo useradd -r -s /usr/sbin/nologin -G render deepx

# Install the application
sudo mkdir -p /opt/frigate-deepx-detector
sudo cp server.py requirements.txt /opt/frigate-deepx-detector/
sudo cp -r venv /opt/frigate-deepx-detector/
sudo cp model.dxnn /opt/frigate-deepx-detector/

# Configure
sudo cp config.env.example /opt/frigate-deepx-detector/config.env
sudo nano /opt/frigate-deepx-detector/config.env  # adjust paths

# Install and start the service
sudo cp frigate-deepx-detector.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now frigate-deepx-detector

# Check status
sudo systemctl status frigate-deepx-detector
```

### Option B: Docker

```bash
git clone https://github.com/jpmchia/frigate-deepx-detector.git
cd frigate-deepx-detector

# Copy your model file
cp /path/to/YoloV8N.dxnn ./model.dxnn

# Edit docker-compose.yml to set the correct paths for:
#   - dx_engine package (from your DX-RT SDK)
#   - DXRT native libraries (libdxrt.so, libonnxruntime.so.1)
nano docker-compose.yml

# Build and start
docker compose up -d

# Check logs
docker compose logs -f
```

The container requires:
- `/dev/accel/accel0` device passthrough
- `render` group access
- Volume mounts for the `.dxnn` model, `dx_engine` package, and DXRT native libraries (`libdxrt.so`, `libonnxruntime.so.1` from `/usr/local/lib/`)

## Configuration

All settings can be configured via environment variables or CLI arguments. CLI arguments take precedence.

| Environment Variable | CLI Argument | Default | Description |
|---------------------|-------------|---------|-------------|
| `DEEPX_MODEL_PATH` | `--model` | `./model.dxnn` | Path to `.dxnn` model file |
| `DEEPX_HOST` | `--host` | `0.0.0.0` | Listen address |
| `DEEPX_PORT` | `--port` | `6000` | Listen port |
| `DEEPX_SCORE_THRESHOLD` | `--score-threshold` | `0.5` | Minimum detection confidence |
| `DEEPX_NMS_THRESHOLD` | `--nms-threshold` | `0.45` | NMS IoU threshold |
| `DEEPX_LOG_LEVEL` | `--log-level` | `INFO` | Logging level |

## Frigate Configuration

Add the DEEPX detector to your Frigate `config.yaml`:

```yaml
detectors:
  deepx:
    type: deepstack
    api_url: http://<HOST_IP>:6000/v1/vision/detection
```

Replace `<HOST_IP>` with the IP address reachable from the Frigate container. If Frigate runs in Docker, use the Docker bridge gateway IP — **not** `localhost`:

```bash
# Find the gateway IP
docker inspect <frigate_container> --format '{{range .NetworkSettings.Networks}}{{.Gateway}}{{end}}'
```

You can run DEEPX alongside an existing Coral detector:

```yaml
detectors:
  coral:
    type: edgetpu
    device: usb
  deepx:
    type: deepstack
    api_url: http://172.20.0.1:6000/v1/vision/detection
```

Frigate will automatically distribute camera frames across both detectors.

See [`examples/frigate-config-snippet.yaml`](examples/frigate-config-snippet.yaml) for a complete example.

## API Reference

### `GET /`

Health check endpoint.

**Response:**
```json
{
  "success": true,
  "message": "DEEPX Frigate Bridge",
  "version": "1.0.0"
}
```

### `POST /v1/vision/detection`

DeepStack-compatible object detection endpoint.

**Request:** `multipart/form-data`
- `image` — JPEG or PNG image file
- `min_confidence` — Minimum confidence threshold (default: 0.5)

**Response:**
```json
{
  "success": true,
  "predictions": [
    {
      "confidence": 0.8838,
      "label": "person",
      "y_min": 260,
      "x_min": 807,
      "y_max": 971,
      "x_max": 1332
    }
  ]
}
```

## Troubleshooting

### `dx_engine not found`

The DEEPX `dx_engine` package is not installed or not on `PYTHONPATH`.

**Fix:** Either pip install the wheel from the DX-RT SDK, or set `PYTHONPATH`:
```bash
export PYTHONPATH=/path/to/dx-runtime/venv-dx-runtime/lib/python3.12/site-packages
```

For systemd, add to the service file or `config.env`:
```ini
Environment=PYTHONPATH=/path/to/dx-runtime/lib/python3.12/site-packages
```

### `Permission denied: /dev/accel/accel0`

The user running the bridge is not in the `render` group.

**Fix:**
```bash
sudo usermod -aG render <username>
# Log out and back in, or restart the service
```

### `Unsupported output shape`

The `.dxnn` model has an output shape that doesn't match YOLOv8 `(1, 84, N)` or YOLOv5/v7 `(1, N, 85)`.

**Fix:** Use a compatible YOLO model from the DEEPX Model Zoo. YOLOv8N is recommended.

### Docker: Container cannot reach the NPU

Ensure the device is passed through and the render group is added:

```yaml
# docker-compose.yml
devices:
  - /dev/accel/accel0:/dev/accel/accel0
group_add:
  - render
```

### Frigate: `localhost` connection refused

If Frigate runs in Docker, `localhost` inside the container refers to the container itself, not the host.

**Fix:** Use the Docker bridge gateway IP or the host's LAN IP in the Frigate config:
```yaml
api_url: http://172.20.0.1:6000/v1/vision/detection
```

### High latency (>500 ms)

The end-to-end latency of ~235 ms is dominated by image preprocessing (decode + letterbox), not NPU inference. If you see significantly higher latency:

1. Check that the NPU is running at full clock speed: `sudo dxrt-cli -s`
2. Ensure no other process is using the NPU heavily
3. Try a smaller model (YOLOv8N is the fastest)

## License

MIT — see [LICENSE](LICENSE).

**Note:** This project does not include any DEEPX proprietary components. The `dx_engine` package, `.dxnn` model files, and DXRT drivers are proprietary to [DEEPX Ltd.](https://deepx.ai/) and must be obtained separately under their license terms.
