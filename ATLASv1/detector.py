"""
detector.py — Threaded Zero-Lag YOLO Object Detector for ATLASv1.

Runs Ultralytics YOLO ONNX inference in a dedicated background worker.
Eliminates queue latency by always processing the latest available camera frame.

Run target: Raspberry Pi 5 / Wearable Hardware
"""

import os
import time
import threading
import cv2
import numpy as np
from . import config


class ObjectDetector:
    """
    Threaded YOLOv8 Object Detector using OpenCV DNN with ONNX weights.
    """

    def __init__(self):
        self.confidence_threshold = config.DETECTION_CONFIDENCE
        self.iou_threshold = config.YOLO_NMS_IOU
        self.class_labels = config.CLASS_LABELS
        self.input_size = config.YOLO_INPUT_SIZE
        self.net = None

        self._camera = None
        self._detections = []
        self._det_frame = None
        self._lock = threading.Lock()
        self._running = False
        self._thread = None

    def load_model(self):
        """Load the YOLO ONNX model."""
        model_path = config.YOLO_MODEL_PATH
        if not os.path.exists(model_path):
            raise RuntimeError(
                f"[detector] YOLO model weights not found at: {model_path}\n"
                "Please verify yolov8n.onnx is located in ATLASv1/models/."
            )

        print(f"[detector] Loading YOLO model: {model_path}")
        self.net = cv2.dnn.readNetFromONNX(model_path)
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        print("[detector] YOLO model loaded successfully.")

    def start(self, camera):
        """Launch the background inference thread."""
        if self._running:
            return
        self._camera = camera
        self._running = True
        self._thread = threading.Thread(target=self._inference_loop, daemon=True)
        self._thread.start()
        print("[detector] Background YOLO inference thread started.")

    def stop(self):
        """Stop background inference."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=3.0)
        print("[detector] Inference thread stopped.")

    def _inference_loop(self):
        """
        Inference loop: grabs the absolute latest frame from the camera,
        runs YOLO detection, and stores the results.
        """
        while self._running:
            if self._camera is None:
                time.sleep(0.05)
                continue

            frame = self._camera.get_frame()
            if frame is None:
                time.sleep(0.005)
                continue

            # Run detection on the grabbed latest frame
            results = self.detect(frame)

            with self._lock:
                self._detections = results
                self._det_frame = frame

            # Small sleep to yield CPU
            time.sleep(0.005)

    def get_detections(self):
        """
        Get the latest detection results instantly (non-blocking).

        Returns:
            tuple: (detections_list, frame)
        """
        with self._lock:
            return list(self._detections), self._det_frame

    def _letterbox(self, frame):
        """Square letterbox resize for YOLO preserving aspect ratio."""
        h, w = frame.shape[:2]
        target = self.input_size
        scale = target / max(h, w)
        new_w, new_h = int(w * scale), int(h * scale)

        resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        pad_x = (target - new_w) // 2
        pad_y = (target - new_h) // 2

        padded = np.full((target, target, 3), 114, dtype=np.uint8)
        padded[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized
        return padded, scale, pad_x, pad_y

    def detect(self, frame):
        """Synchronous single-frame YOLO inference."""
        if self.net is None or frame is None:
            return []

        h, w = frame.shape[:2]
        padded, scale, pad_x, pad_y = self._letterbox(frame)

        # Blob creation: normalized, RGB format
        blob = cv2.dnn.blobFromImage(
            padded,
            scalefactor=1.0 / 255.0,
            size=(self.input_size, self.input_size),
            mean=(0, 0, 0),
            swapRB=True,
            crop=False
        )

        self.net.setInput(blob)
        outputs = self.net.forward()

        # YOLOv8 output parsing: shape (1, 84, 8400) -> (8400, 84)
        output = outputs[0].T
        boxes_cxcywh = output[:, :4]
        class_scores = output[:, 4:]

        max_scores = np.max(class_scores, axis=1)
        class_ids = np.argmax(class_scores, axis=1)

        mask = max_scores >= self.confidence_threshold
        if not np.any(mask):
            return []

        boxes_cxcywh = boxes_cxcywh[mask]
        max_scores = max_scores[mask]
        class_ids = class_ids[mask]

        # Convert cx,cy,w,h -> x1,y1,w,h for NMS
        boxes_xywh = np.zeros_like(boxes_cxcywh)
        boxes_xywh[:, 0] = boxes_cxcywh[:, 0] - boxes_cxcywh[:, 2] / 2
        boxes_xywh[:, 1] = boxes_cxcywh[:, 1] - boxes_cxcywh[:, 3] / 2
        boxes_xywh[:, 2] = boxes_cxcywh[:, 2]
        boxes_xywh[:, 3] = boxes_cxcywh[:, 3]

        indices = cv2.dnn.NMSBoxes(
            boxes_xywh.tolist(),
            max_scores.tolist(),
            self.confidence_threshold,
            self.iou_threshold
        )

        if len(indices) == 0:
            return []

        indices = np.array(indices).flatten()
        results = []

        for i in indices:
            class_id = int(class_ids[i])
            if class_id < 0 or class_id >= len(self.class_labels):
                continue

            label = self.class_labels[class_id]
            if hasattr(config, 'NAVIGATION_CLASSES') and label not in config.NAVIGATION_CLASSES:
                continue

            confidence = float(max_scores[i])
            bx, by, bw, bh = boxes_cxcywh[i]

            x1_lb, y1_lb = bx - bw / 2, by - bh / 2
            x2_lb, y2_lb = bx + bw / 2, by + bh / 2

            x1 = int(np.clip((x1_lb - pad_x) / scale, 0, w))
            y1 = int(np.clip((y1_lb - pad_y) / scale, 0, h))
            x2 = int(np.clip((x2_lb - pad_x) / scale, 0, w))
            y2 = int(np.clip((y2_lb - pad_y) / scale, 0, h))

            results.append({
                'label': label,
                'confidence': confidence,
                'box': (x1, y1, x2, y2)
            })

        results.sort(key=lambda d: d['confidence'], reverse=True)
        return results

    def annotate_frame(self, frame, fused_detections):
        """
        Draw visual bounding boxes and fused ToF depth labels on camera frame.
        """
        if frame is None:
            return None

        for det in fused_detections:
            x1, y1, x2, y2 = det['box']
            label = det['label']
            conf = det['confidence']
            dist_cm = det.get('distance_cm', None)
            pos = det.get('position', 'center')

            very_close_th = getattr(config, "CAPTION_VERY_CLOSE", 40.0)
            close_th = getattr(config, "CAPTION_CLOSE_THRESHOLD", 70.0)

            # Color coding: Red = Close (<40cm), Yellow = Mid (<70cm), Green = Clear
            if dist_cm is not None and dist_cm < very_close_th:
                box_color = (0, 0, 255)      # Red (Danger)
            elif dist_cm is not None and dist_cm < close_th:
                box_color = (0, 165, 255)    # Orange/Yellow (Warning)
            else:
                box_color = (0, 255, 100)    # Green (Safe)

            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)

            # Build label text: e.g. "person 85% | 1.4m [Center]"
            if dist_cm is not None:
                if dist_cm >= 100:
                    dist_txt = f"{dist_cm/100.0:.1f}m"
                else:
                    dist_txt = f"{dist_cm:.0f}cm"
                label_text = f"{label} {conf:.0%} | {dist_txt} ({pos})"
            else:
                label_text = f"{label} {conf:.0%}"

            (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), box_color, -1)
            cv2.putText(frame, label_text, (x1 + 2, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

        return frame
