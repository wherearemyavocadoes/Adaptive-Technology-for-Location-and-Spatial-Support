"""
config.py — Central configuration for ATLASv1 Assistive Navigation System.

Defines all hardware pins, I2C addresses, camera settings, YOLO model paths,
ToF spatial calibration parameters, buzzer alert tiers, and TTS thresholds.

Run target: Raspberry Pi 5 / Wearable Hardware
"""

import os

# ──────────────────────────────────────────────
#  GPIO Pin Assignments (BCM Numbering)
# ──────────────────────────────────────────────
BUZZER_PIN = 13          # Hardware PWM-capable pin for proximity alert buzzer
TOF_SENSOR2_LPN_PIN = 17 # Optional: GPIO to control Sensor 2 XSHUT/LPN for I2C address reassignment

# ──────────────────────────────────────────────
#  Camera Settings
# ──────────────────────────────────────────────
CAMERA_INDEX = 0         # /dev/video0 — USB webcam / wearable camera
CAMERA_WIDTH = 640       # Standard resolution for object detection
CAMERA_HEIGHT = 480
CAMERA_FPS = 30          # Requested hardware capture FPS

# ──────────────────────────────────────────────
#  Dual VL53L5CX Time-of-Flight (ToF) Settings
# ──────────────────────────────────────────────
I2C_BUS_LEFT = 1             # Hardware I2C bus 1 (SDA: GPIO 2, SCL: GPIO 3)
I2C_BUS_RIGHT = 3            # Software I2C bus 3 (SDA: GPIO 23, SCL: GPIO 24)
TOF_SENSOR_ADDR = 0x29       # Both sensors stay at default 0x29 (no conflict on separate buses)

TOF_RESOLUTION = 8           # 8x8 matrix per sensor (64 zones)
TOF_RANGING_FREQ_HZ = 15     # 15 Hz ranging frequency

# Sensor FoV and Mounting Calibration
TOF_SENSOR_FOV_DEG = 45.0    # 45° horizontal and vertical FoV per sensor
TOF_TOTAL_HORIZONTAL_FOV = 90.0  # Combined Left + Right horizontal FoV

# Dual Sensor Physical Separation (chest-mounted wearable)
TOF_SENSOR_SEPARATION_CM = 18.0  # Distance between left and right sensor centers (cm)

# Wearable Mounting Calibration (adjust for user height/chest mount)
SENSOR_MOUNT_HEIGHT_CM = 120.0  # Height of chest-mounted sensor from ground (cm)
SENSOR_TILT_DOWN_DEG = 10.0     # Downward tilt angle of wearable unit (degrees)
MAX_RANGE_CM = 400.0            # Max physical ranging distance (cm)

# ──────────────────────────────────────────────
#  Floor Elevation & Hazard Detection
# ──────────────────────────────────────────────
ELEVATION_HAZARD_THRESHOLD_CM = 6.0   # Height change (cm) to flag as a bump or step
FLOOR_ROWS_COUNT = 3                  # Bottom N rows of ToF matrix used for floor checking
FLOOR_HAZARD_COOLDOWN_SEC = 10.0      # Cooldown between repeated floor-hazard voice alerts
ENABLE_FLOOR_HAZARD_VOICE = False     # False = Visual HUD only (prevents table/desk false alarms)

# ──────────────────────────────────────────────
#  Object Detection — Ultralytics YOLO (ONNX)
# ──────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
YOLO_MODEL_PATH = os.path.join(MODEL_DIR, "yolov8n.onnx")

YOLO_INPUT_SIZE = 640        # Model input dimension (640x640)
DETECTION_CONFIDENCE = 0.50  # Minimum confidence threshold (0.0–1.0)
YOLO_NMS_IOU = 0.45          # Non-Maximum Suppression IoU threshold

# COCO 80-class labels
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

# Obstacle classes relevant to navigation for a Blind/Low-Vision (BLV) user
NAVIGATION_CLASSES = {
    "person", "bicycle", "car", "bus", "motorcycle", "truck",
    "bottle", "chair", "couch", "dining table", "tv", "potted plant",
    "bench", "backpack", "suitcase", "umbrella", "fire hydrant",
    "stop sign", "bed", "toilet", "refrigerator", "sink", "door"
}

# ──────────────────────────────────────────────
#  Buzzer Proximity Alert Tiers (cm)
#  User-specified alert tiers:
#    > 1.5m (150cm)    -> SILENT (Ignored)
#    1.5m - 1.0m       -> Voice only; Buzzer SILENT
#    1.0m - 0.7m       -> Voice + Low frequency slow beep (~1.5 Hz)
#    0.7m - 0.4m       -> Voice + Faster beep (~3.5 Hz)
#    < 0.4m (40cm)     -> Voice urgent + Fast/Rapid beep (~7 Hz / continuous)
# ──────────────────────────────────────────────
MAX_ALERT_DISTANCE_CM = 150.0  # Farther than 1.5m is completely ignored (no voice, no buzzer)

BUZZER_TIER_OFF = 100.0        # > 100 cm: Buzzer is SILENT
BUZZER_TIER_SLOW = 70.0        # 70–100 cm: Low-frequency slow beep (~1.5 Hz)
BUZZER_TIER_MEDIUM = 40.0      # 40–70 cm: Faster beep (~3.5 Hz)
BUZZER_TIER_FAST = 20.0        # 20–40 cm: Rapid beep (~7 Hz)
                               # < 20 cm: Continuous urgent tone

# ──────────────────────────────────────────────
#  Text-To-Speech (TTS) & Caption Settings
# ──────────────────────────────────────────────
# "piper"    : 100% Offline neural human voice (~50ms latency, zero internet required)
# "edge-tts" : Microsoft cloud neural voice (requires Wi-Fi)
# "espeak-ng": Robotic legacy voice (15ms latency)
TTS_ENGINE = "piper"

# Piper Offline Neural Voice Settings
PIPER_MODEL_PATH = os.path.join(MODEL_DIR, "piper", "en_US-lessac-medium.onnx")
PIPER_CONFIG_PATH = os.path.join(MODEL_DIR, "piper", "en_US-lessac-medium.onnx.json")

# Edge-TTS Fallback Settings
EDGE_TTS_VOICE = "en-US-ChristopherNeural"

# General Audio Settings
TTS_RATE = 175                 # Words per minute for speech synthesis
TTS_VOLUME = 0.15              # Earbud software volume (0.05 = whisper, 0.15 = comfortable, 0.40 = loud)
AUDIO_MONO = True              # True = Mono audio in both earbuds (equal in both ears)

# Distance thresholds for voice announcements & HUD bounding boxes
CAPTION_MAX_DISTANCE = 150.0   # cm — Max distance to speak (> 1.5m is SILENT)
CAPTION_TIER_REPORT = 100.0    # 100–150 cm: Object & distance reporting
CAPTION_TIER_MID = 70.0        # 70–100 cm: Object & distance reporting + background beep
CAPTION_TIER_CLOSE = 40.0      # 40–70 cm: Caution close alert + faster beep
CAPTION_CLOSE_THRESHOLD = 70.0 # cm — HUD yellow box threshold & warning tier
CAPTION_VERY_CLOSE = 40.0      # cm — HUD red box threshold & urgent tier

# Responsive Voice Cadence (seconds)
CAPTION_COOLDOWN_FAR = 3.0     # 100–150 cm: 3.0s cooldown
CAPTION_COOLDOWN_MID = 2.0     # 70–100 cm: 2.0s cooldown
CAPTION_COOLDOWN_CLOSE = 1.5   # 40–70 cm: 1.5s cooldown
CAPTION_COOLDOWN_URGENT = 0.8  # < 40 cm: 0.8s cooldown
CAPTION_MIN_INTERVAL = 1.0     # Minimum spacing between non-urgent speech

# ──────────────────────────────────────────────
#  Audio Device Settings (Bluetooth / I2S)
# ──────────────────────────────────────────────
AUDIO_OUTPUT = "bluetooth"

# ──────────────────────────────────────────────
#  I2S Stereo Speaker (Dual MAX98357A Amplifiers - Optional / Legacy)
# ──────────────────────────────────────────────
I2S_BCLK_PIN = 18           # PCM_CLK  (Physical Pin 12)
I2S_LRCLK_PIN = 19          # PCM_FS   (Physical Pin 35)
I2S_DIN_PIN = 21            # PCM_DIN  (Physical Pin 40)

# ──────────────────────────────────────────────
#  Display & Main Loop
# ──────────────────────────────────────────────
SHOW_DISPLAY = True          # Enable real-time OpenCV HUD Dashboard
MAIN_LOOP_DELAY = 0.005      # Main loop cadence (fast poller at ~100+ FPS)
