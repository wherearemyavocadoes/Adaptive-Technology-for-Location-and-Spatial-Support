"""
config.py — Central configuration for the ILGC Assistive Navigation System.

All hardware pins, model paths, thresholds, and tuning parameters
are defined here. Edit this file to match your specific hardware setup.

Run target: Raspberry Pi / Thonny
"""

# ──────────────────────────────────────────────
#  GPIO Pin Assignments (BCM numbering)
# ──────────────────────────────────────────────
BUZZER_PIN = 13          # PWM-capable pin for the active buzzer
US_TRIG_PIN = 23         # HC-SR04 trigger
US_ECHO_PIN = 24         # HC-SR04 echo

# ──────────────────────────────────────────────
#  Camera Settings
# ──────────────────────────────────────────────
CAMERA_INDEX = 0         # /dev/video0 — USB webcam
CAMERA_WIDTH = 320       # Low res for faster processing on RPi
CAMERA_HEIGHT = 240
CAMERA_FPS = 15          # Requested FPS (actual will depend on CPU load)

# ──────────────────────────────────────────────
#  Object Detection — Ultralytics YOLO (ONNX)
# ──────────────────────────────────────────────
MODEL_DIR = "models"

# Path to the YOLO ONNX weights file.
# Swap between models by changing this single path:
#   - "models/yolov8n.onnx"   (YOLOv8 nano, ~6 MB INT8)
#   - "models/yolo11n.onnx"   (YOLO11 nano, ~6 MB INT8)
YOLO_MODEL_PATH = MODEL_DIR + "/yolov8n.onnx"

# Input size the ONNX model was exported with (must match export --imgsz)
YOLO_INPUT_SIZE = 640

# Minimum confidence to report a detection (0.0–1.0)
DETECTION_CONFIDENCE = 0.55

# NMS IoU threshold — suppress overlapping boxes above this IoU
YOLO_NMS_IOU = 0.45

# COCO 80-class labels (index = class ID, no background class)
CLASS_LABELS = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep",
    "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
    "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
    "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv",
    "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
    "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush"
]

# Only announce these classes (relevant to navigation).
# Filters out animals, food, sports equipment etc. to reduce
# false positives and focus on obstacles a BLV user cares about.
NAVIGATION_CLASSES = {
    "person", "bicycle", "car", "bus", "motorcycle", "truck", "train",
    "bottle", "chair", "couch", "dining table", "tv", "potted plant",
    "bench", "backpack", "suitcase", "umbrella", "fire hydrant",
    "stop sign", "boat", "bed", "toilet", "refrigerator", "sink"
}

# ──────────────────────────────────────────────
#  Kalman Filter Parameters
# ──────────────────────────────────────────────
KALMAN_PROCESS_NOISE = 0.05      # Q — how much we expect distance to change
KALMAN_MEASUREMENT_NOISE = 5.0   # R — HC-SR04 measurement variance (cm²)
KALMAN_INITIAL_ESTIMATE = 400.0  # Starting distance estimate — matches US_MAX_DISTANCE
KALMAN_INITIAL_ERROR = 100.0     # Starting error covariance (higher = trust first readings more)
KALMAN_OUTLIER_THRESHOLD = 150.0 # Reject readings that jump more than this (cm)

# ──────────────────────────────────────────────
#  Ultrasonic Sensor Settings
# ──────────────────────────────────────────────
US_MAX_DISTANCE = 400.0    # Max range in cm (HC-SR04 spec)
US_TIMEOUT = 0.04          # Timeout for echo (seconds) — ~4m round-trip at 343m/s
US_READ_INTERVAL = 0.05    # Seconds between readings (20 Hz)

# ──────────────────────────────────────────────
#  Buzzer Alert Distance Tiers (cm)
# ──────────────────────────────────────────────
BUZZER_TIER_OFF = 150       # > 150 cm: no buzzing
BUZZER_TIER_SLOW = 100      # 100–150 cm: slow pulse (1 Hz)
BUZZER_TIER_MEDIUM = 50     # 50–100 cm: medium pulse (3 Hz)
BUZZER_TIER_FAST = 20       # 20–50 cm: fast pulse (5 Hz)
                            # < 20 cm: continuous buzz

# ──────────────────────────────────────────────
#  TTS / Speaker Settings
# ──────────────────────────────────────────────
TTS_RATE = 160              # Words per minute
TTS_VOLUME = 1.0            # 0.0 – 1.0

# ──────────────────────────────────────────────
#  Caption Settings
# ──────────────────────────────────────────────
CAPTION_COOLDOWN = 3.0      # Seconds before repeating the same caption
CAPTION_CLOSE_THRESHOLD = 50    # cm — triggers "Warning!" prefix
CAPTION_VERY_CLOSE = 20         # cm — triggers urgent alert

# ──────────────────────────────────────────────
#  Display (set False for headless / production)
# ──────────────────────────────────────────────
SHOW_DISPLAY = True         # Show OpenCV window (useful for debugging in Thonny)

# ──────────────────────────────────────────────
#  Floor Hazard Detection — MiDaS Depth
# ──────────────────────────────────────────────
MIDAS_MODEL_PATH = MODEL_DIR + "/midas_v21_small_256.onnx"
MIDAS_INPUT_SIZE = 256                  # MiDaS-small input resolution

FLOOR_HAZARD_CHECK_INTERVAL = 1.0       # Seconds between depth analyses
FLOOR_HAZARD_THRESHOLD = 0.25           # Relative depth deviation (0–1 scale)
FLOOR_HAZARD_FLOOR_REGION = 0.4         # Bottom fraction of frame treated as floor
FLOOR_HAZARD_DOWNSAMPLE = 128           # Frame downsampled to NxN before analysis

# Caption settings for floor hazards (independent from object-alert cooldown)
FLOOR_HAZARD_COOLDOWN = 5.0             # Seconds between repeated floor-hazard captions

# ──────────────────────────────────────────────
#  Main Loop
# ──────────────────────────────────────────────
MAIN_LOOP_DELAY = 0.1       # Seconds between main loop iterations

