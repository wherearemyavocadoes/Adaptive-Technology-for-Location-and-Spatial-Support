"""
camera.py — Threaded Zero-Lag Camera Capture for ATLASv1.

Supports:
  1. Raspberry Pi 5 CSI Ribbon Camera via official Picamera2 (Hardware ISP, Zero-Copy).
  2. Fallback to OpenCV VideoCapture (V4L2 / libcamerify) for USB webcams or compatibility.

Continuously captures frames from the wearable camera in a dedicated background thread.
Uses an atomic latest-frame overwrite policy to ensure the detection pipeline
never builds up a queue of stale frames and always processes real-time imagery.

Run target: Raspberry Pi 5 / Wearable Hardware
"""

import time
import threading
import cv2

try:
    from . import config
except ImportError:
    import config

# Check if Picamera2 is available (standard on Raspberry Pi OS Bookworm)
try:
    from picamera2 import Picamera2
    PICAM2_AVAILABLE = True
except ImportError:
    PICAM2_AVAILABLE = False


class Camera:
    """
    High-FPS Threaded Camera Capture with Picamera2 (RPi CSI Ribbon) and OpenCV fallback.
    """

    def __init__(self, cam_type=None, index=None, width=None, height=None, fps=None):
        self.cam_type = cam_type or getattr(config, "CAMERA_TYPE", "auto")
        self.index = index if index is not None else getattr(config, "CAMERA_INDEX", 0)
        self.width = width or config.CAMERA_WIDTH
        self.height = height or config.CAMERA_HEIGHT
        self.fps = fps or config.CAMERA_FPS

        self.picam2 = None
        self.cap = None
        self.active_backend = None  # "picam2" or "opencv"

        self._frame = None
        self._lock = threading.Lock()
        self._running = False
        self._thread = None

    def start(self):
        """Open camera device and launch capture thread."""
        if self._running:
            return

        # 1. Attempt Picamera2 for Raspberry Pi 5 CSI Ribbon Camera
        if self.cam_type in ("auto", "picam2"):
            if PICAM2_AVAILABLE:
                try:
                    print(f"[camera] Initializing Raspberry Pi CSI Ribbon Camera via Picamera2 ({self.width}x{self.height} @ {self.fps} FPS)...")
                    self.picam2 = Picamera2()
                    # create_preview_configuration minimizes processing queue for real-time zero latency
                    cam_cfg = self.picam2.create_preview_configuration(
                        main={"size": (self.width, self.height), "format": "RGB888"}
                    )
                    self.picam2.configure(cam_cfg)
                    self.picam2.start()

                    # Test first capture to confirm sensor handshake
                    test_frame = self.picam2.capture_array("main")
                    if test_frame is not None and test_frame.size > 0:
                        with self._lock:
                            self._frame = test_frame
                        self.active_backend = "picam2"
                        print("[camera] Raspberry Pi CSI Ribbon Camera online via Picamera2 (Hardware ISP, Zero-Lag)!")
                    else:
                        raise RuntimeError("Picamera2 started but capture_array returned empty.")
                except Exception as e:
                    print(f"[camera] Picamera2 init failed ({e}). Falling back to OpenCV...")
                    if self.picam2:
                        try:
                            self.picam2.close()
                        except Exception:
                            pass
                        self.picam2 = None
            else:
                if self.cam_type == "picam2":
                    print("[camera] WARNING: picamera2 library not found. Falling back to OpenCV.")

        # 2. Fallback to OpenCV (works with USB webcams, libcamerify, or non-Pi environments)
        if self.active_backend is None:
            print("[camera] Initializing camera via OpenCV VideoCapture...")
            indices_to_try = [self.index]
            for candidate in range(6):
                if candidate not in indices_to_try:
                    indices_to_try.append(candidate)

            self.cap = None
            for idx in indices_to_try:
                cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
                if not cap.isOpened():
                    cap = cv2.VideoCapture(idx)
                if cap.isOpened():
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                    cap.set(cv2.CAP_PROP_FPS, self.fps)
                    ret, frame = cap.read()
                    if ret and frame is not None and frame.size > 0:
                        self.index = idx
                        self.cap = cap
                        with self._lock:
                            self._frame = frame
                        self.active_backend = "opencv"
                        actual_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                        actual_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                        actual_fps = self.cap.get(cv2.CAP_PROP_FPS)
                        print(f"[camera] Opened video device {self.index} via OpenCV: {actual_w}x{actual_h} @ {actual_fps:.0f} FPS")
                        break
                    else:
                        cap.release()

        if self.active_backend is None:
            raise RuntimeError(
                "[camera] Failed to open Raspberry Pi Camera. "
                "For CSI ribbon camera on Pi 5: ensure ribbon cable is seated in CAM/DISP port and run 'rpicam-hello' or 'libcamerify python3 main.py'."
            )

        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        print(f"[camera] Background frame capture thread started (backend: {self.active_backend}).")

    def _capture_loop(self):
        """Tight capture loop: continuously grabs newest frame with zero latency."""
        while self._running:
            if self.active_backend == "picam2" and self.picam2 is not None:
                try:
                    frame = self.picam2.capture_array("main")
                    if frame is not None and frame.size > 0:
                        with self._lock:
                            self._frame = frame
                except Exception:
                    pass

            elif self.active_backend == "opencv" and self.cap is not None:
                if not self.cap.isOpened():
                    break
                ret, frame = self.cap.read()
                if ret and frame is not None:
                    with self._lock:
                        self._frame = frame
                time.sleep(0.001)

            else:
                break

    def get_frame(self):
        """
        Get the most recent frame instantly (non-blocking, zero latency).
        """
        with self._lock:
            if self._frame is None:
                return None
            return self._frame.copy()

    def stop(self):
        """Stop capture thread and release camera device."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)

        if self.picam2 is not None:
            try:
                self.picam2.stop()
                self.picam2.close()
            except Exception:
                pass
            self.picam2 = None

        if self.cap and self.cap.isOpened():
            self.cap.release()
            self.cap = None

        print("[camera] Camera released.")
