"""
frigate-deepx-detector — DEEPX M1 NPU inference bridge for Frigate NVR.

Exposes a DeepStack-compatible HTTP API so Frigate can use the DEEPX DX_M1
NPU for YOLO object detection.

Configuration via environment variables or CLI arguments:

    DEEPX_MODEL_PATH    Path to .dxnn model file     (default: ./model.dxnn)
    DEEPX_HOST          Listen address                (default: 0.0.0.0)
    DEEPX_PORT          Listen port                   (default: 6000)
    DEEPX_SCORE_THRESHOLD  Min detection confidence   (default: 0.5)
    DEEPX_NMS_THRESHOLD    NMS IoU threshold          (default: 0.45)
    DEEPX_LOG_LEVEL     Logging level                 (default: INFO)

Usage:
    python server.py
    python server.py --model /path/to/YoloV8N.dxnn --port 6000

Frigate config:
    detectors:
      deepx:
        type: deepstack
        api_url: http://<HOST_IP>:6000/v1/vision/detection
"""

__version__ = "1.0.0"

import argparse
import logging
import os
import sys
import time
from typing import List, Tuple

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import JSONResponse

try:
    from dx_engine import InferenceEngine
except ImportError:
    InferenceEngine = None  # Deferred check in main()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-7s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("deepx-bridge")

# COCO 80-class labels (standard YOLO ordering)
COCO_LABELS = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
    "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
    "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv",
    "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
    "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush",
]


class DeepXDetector:
    """Wraps a YOLO .dxnn model running on the DEEPX M1 NPU."""

    def __init__(self, model_path: str, score_threshold: float = 0.5,
                 nms_threshold: float = 0.45):
        self.ie = InferenceEngine(model_path)

        info = self.ie.get_input_tensors_info()
        out_info = self.ie.get_output_tensors_info()
        self.input_h = info[0]["shape"][1]
        self.input_w = info[0]["shape"][2]

        # Detect model variant from output shape
        out_shape = out_info[0]["shape"]
        if len(out_shape) == 3 and out_shape[1] == 84:
            # YOLOv8 format: (1, 84, N) — needs transpose
            self.model_type = "yolov8"
            self.num_classes = out_shape[1] - 4  # 80
        elif len(out_shape) == 3 and out_shape[2] == 85:
            # YOLOv5/v7 format: (1, N, 85) — has obj_conf
            self.model_type = "yolov5"
            self.num_classes = out_shape[2] - 5  # 80
        else:
            raise ValueError(
                f"Unsupported output shape: {out_shape}. "
                "Expected YOLOv8 (1, 84, N) or YOLOv5/v7 (1, N, 85)."
            )

        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        self.labels = COCO_LABELS[:self.num_classes]

        log.info("Model loaded: %s", model_path)
        log.info("Input: %dx%d, type: %s, classes: %d",
                 self.input_w, self.input_h, self.model_type, self.num_classes)

        # Warmup inference
        dummy = np.zeros((self.input_h, self.input_w, 3), dtype=np.uint8)
        self.ie.run([dummy])
        log.info("Warmup complete")

    def letterbox(self, img: np.ndarray) -> Tuple[np.ndarray, float, int, int]:
        """Resize with padding, return (padded_img, scale, pad_top, pad_left)."""
        h, w = img.shape[:2]
        scale = min(self.input_h / h, self.input_w / w)
        new_w, new_h = int(round(w * scale)), int(round(h * scale))
        dw = (self.input_w - new_w) / 2
        dh = (self.input_h - new_h) / 2

        if (w, h) != (new_w, new_h):
            img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        img = cv2.copyMakeBorder(
            img, top, bottom, left, right,
            cv2.BORDER_CONSTANT, value=(114, 114, 114),
        )
        return img, scale, top, left

    def detect(self, img_bytes: bytes) -> List[dict]:
        """Run detection on raw image bytes. Returns DeepStack-format predictions."""
        # Decode image
        buf = np.frombuffer(img_bytes, dtype=np.uint8)
        img_bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img_bgr is None:
            return []

        orig_h, orig_w = img_bgr.shape[:2]

        # Preprocess: BGR→RGB, letterbox
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        input_tensor, scale, pad_top, pad_left = self.letterbox(img_rgb)

        # NPU inference
        outputs = self.ie.run([input_tensor])

        # Post-process
        if self.model_type == "yolov8":
            detections = self._postprocess_v8(outputs)
        else:
            detections = self._postprocess_v5(outputs)

        # Scale boxes back to original image coordinates
        predictions = []
        for det in detections:
            x1, y1, x2, y2, conf, cls_id = det
            x1 = np.clip((x1 - pad_left) / scale, 0, orig_w)
            y1 = np.clip((y1 - pad_top) / scale, 0, orig_h)
            x2 = np.clip((x2 - pad_left) / scale, 0, orig_w)
            y2 = np.clip((y2 - pad_top) / scale, 0, orig_h)

            predictions.append({
                "confidence": round(float(conf), 4),
                "label": self.labels[int(cls_id)],
                "y_min": int(y1),
                "x_min": int(x1),
                "y_max": int(y2),
                "x_max": int(x2),
            })

        return predictions

    def _postprocess_v8(self, output_tensors: List[np.ndarray]) -> np.ndarray:
        """YOLOv8 output: (1, 84, N) → transpose → (N, 84) = [x,y,w,h, 80 scores]."""
        outputs = np.transpose(np.squeeze(output_tensors[0]))  # (N, 84)

        cls_scores = outputs[:, 4:]
        cls_max = np.max(cls_scores, axis=1)
        mask = cls_max >= self.score_threshold
        if not np.any(mask):
            return np.empty((0, 6), dtype=np.float32)

        filtered = outputs[mask]
        scores = cls_max[mask]
        cls_ids = np.argmax(filtered[:, 4:], axis=1)

        # cxcywh → x1y1x2y2
        cx, cy, bw, bh = filtered[:, 0], filtered[:, 1], filtered[:, 2], filtered[:, 3]
        x1 = cx - bw * 0.5
        y1 = cy - bh * 0.5
        x2 = cx + bw * 0.5
        y2 = cy + bh * 0.5
        boxes_x1y1x2y2 = np.column_stack([x1, y1, x2, y2])

        # NMS (expects x,y,w,h format)
        boxes_xywh = np.column_stack([x1, y1, bw, bh])
        indices = cv2.dnn.NMSBoxes(
            boxes_xywh.tolist(), scores.tolist(),
            self.score_threshold, self.nms_threshold,
        )
        if len(indices) > 0:
            keep = np.array(indices).reshape(-1)
            return np.column_stack([
                boxes_x1y1x2y2[keep], scores[keep], cls_ids[keep]
            ]).astype(np.float32)

        return np.empty((0, 6), dtype=np.float32)

    def _postprocess_v5(self, output_tensors: List[np.ndarray]) -> np.ndarray:
        """YOLOv5/v7 output: (1, N, 85) = [x,y,w,h, obj_conf, 80 scores]."""
        outputs = np.squeeze(output_tensors[0])  # (N, 85)

        obj_scores = outputs[:, 4]
        mask = obj_scores >= 0.25
        if not np.any(mask):
            return np.empty((0, 6), dtype=np.float32)

        filtered = outputs[mask]
        obj_conf = obj_scores[mask]

        cls_scores = filtered[:, 5:]
        cls_max = np.max(cls_scores, axis=1)
        cls_ids = np.argmax(cls_scores, axis=1)
        final_conf = obj_conf * cls_max

        conf_mask = final_conf >= self.score_threshold
        if not np.any(conf_mask):
            return np.empty((0, 6), dtype=np.float32)

        filtered = filtered[conf_mask]
        final_conf = final_conf[conf_mask]
        cls_ids = cls_ids[conf_mask]

        cx, cy, bw, bh = filtered[:, 0], filtered[:, 1], filtered[:, 2], filtered[:, 3]
        x1, y1 = cx - bw * 0.5, cy - bh * 0.5
        x2, y2 = cx + bw * 0.5, cy + bh * 0.5
        boxes_x1y1x2y2 = np.column_stack([x1, y1, x2, y2])
        boxes_xywh = np.column_stack([x1, y1, x2 - x1, y2 - y1])

        indices = cv2.dnn.NMSBoxes(
            boxes_xywh.tolist(), final_conf.tolist(),
            self.score_threshold, self.nms_threshold,
        )
        if len(indices) > 0:
            keep = np.array(indices).reshape(-1)
            return np.column_stack([
                boxes_x1y1x2y2[keep], final_conf[keep], cls_ids[keep]
            ]).astype(np.float32)

        return np.empty((0, 6), dtype=np.float32)


# ---------- FastAPI app ----------

app = FastAPI(title="frigate-deepx-detector", version=__version__)
detector: DeepXDetector = None  # type: ignore


@app.get("/")
def health():
    return {"success": True, "message": "DEEPX Frigate Bridge", "version": __version__}


@app.post("/v1/vision/detection")
async def detect(
    image: UploadFile = File(...),
    min_confidence: float = Form(default=0.5),
):
    """DeepStack-compatible detection endpoint."""
    t0 = time.perf_counter()
    img_bytes = await image.read()
    predictions = detector.detect(img_bytes)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    # Filter by min_confidence from request
    predictions = [p for p in predictions if p["confidence"] >= min_confidence]

    log.debug("Detected %d objects in %.1fms", len(predictions), elapsed_ms)

    return JSONResponse({
        "success": True,
        "predictions": predictions,
    })


def main():
    parser = argparse.ArgumentParser(
        description="DEEPX M1 NPU inference bridge for Frigate NVR",
    )
    parser.add_argument(
        "--model", type=str,
        default=os.environ.get("DEEPX_MODEL_PATH", "./model.dxnn"),
        help="Path to .dxnn model file (env: DEEPX_MODEL_PATH)",
    )
    parser.add_argument(
        "--port", type=int,
        default=int(os.environ.get("DEEPX_PORT", "6000")),
        help="Listen port (env: DEEPX_PORT, default: 6000)",
    )
    parser.add_argument(
        "--host", type=str,
        default=os.environ.get("DEEPX_HOST", "0.0.0.0"),
        help="Listen address (env: DEEPX_HOST, default: 0.0.0.0)",
    )
    parser.add_argument(
        "--score-threshold", type=float,
        default=float(os.environ.get("DEEPX_SCORE_THRESHOLD", "0.5")),
        help="Min detection confidence (env: DEEPX_SCORE_THRESHOLD, default: 0.5)",
    )
    parser.add_argument(
        "--nms-threshold", type=float,
        default=float(os.environ.get("DEEPX_NMS_THRESHOLD", "0.45")),
        help="NMS IoU threshold (env: DEEPX_NMS_THRESHOLD, default: 0.45)",
    )
    parser.add_argument(
        "--log-level", type=str,
        default=os.environ.get("DEEPX_LOG_LEVEL", "INFO"),
        help="Logging level (env: DEEPX_LOG_LEVEL, default: INFO)",
    )
    args = parser.parse_args()

    if InferenceEngine is None:
        sys.exit(
            "ERROR: dx_engine not found.\n"
            "Install the DEEPX DX-RT SDK and either:\n"
            "  1. pip install dx-engine from the SDK, or\n"
            "  2. Set PYTHONPATH to include the SDK site-packages directory.\n"
            "See README.md for details."
        )

    logging.getLogger().setLevel(getattr(logging, args.log_level.upper(), logging.INFO))

    global detector
    detector = DeepXDetector(
        args.model,
        score_threshold=args.score_threshold,
        nms_threshold=args.nms_threshold,
    )

    log.info("Starting server on %s:%d", args.host, args.port)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
