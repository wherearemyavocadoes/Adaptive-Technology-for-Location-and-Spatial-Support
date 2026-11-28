# ATLASv1: Assistive Wearable Navigation System

[![Platform](https://img.shields.io/badge/Platform-Raspberry%20Pi%205-red.svg)](https://www.raspberrypi.com/products/raspberry-pi-5/)
[![Vision](https://img.shields.io/badge/Vision-YOLOv8n%20ONNX-blue.svg)](https://github.com/ultralytics/ultralytics)
[![Sensors](https://img.shields.io/badge/ToF-Dual%20VL53L5CX%20(8x16%20Zones)-orange.svg)](https://www.st.com/en/imaging-and-photonics-solutions/vl53l5cx.html)
[![Audio](https://img.shields.io/badge/Audio-Bluetooth%20%2F%20I2S%20TTS-green.svg)]()

**ATLASv1** (Assistive Technology for Locational Awareness & Spatial Navigation) is a real-time, wearable edge-AI navigation assistant designed for Blind and Low-Vision (BLV) users. 

Built on the **Raspberry Pi 5**, ATLASv1 fuses high-speed multizone **Time-of-Flight (ToF) laser depth matrices** with deep-learning **YOLOv8 computer vision** to detect obstacles, estimate metric physical distances, identify ground hazards (steps, curbs, and drop-offs), and deliver natural, priority-arbitrated spoken audio and haptic feedback.

---

## Table of Contents
1. [Key Features](#key-features)
2. [System Architecture](#system-architecture)
3. [Hardware Specifications & Pinout](#hardware-specifications--pinout)
4. [Software Components & Modules](#software-components--modules)
5. [Sensor Fusion & Spatial Geometry](#sensor-fusion--spatial-geometry)
6. [Real-Time HUD Dashboard](#real-time-hud-dashboard)
7. [Installation & Setup](#installation--setup)
8. [Running ATLASv1](#running-atlasv1)
9. [Diagnostic & Test Utilities](#diagnostic--test-utilities)

---

## 1. Key Features

- **Dual Multizone ToF Matrix ($8 \times 16 = 128$ zones):** Two STMicroelectronics VL53L5CX sensors provide a combined **$90^\circ$ horizontal Field of View (FoV)**, measuring true metric millimeter distances up to 4 meters at 15 Hz.
- **Pi 5 CSI Ribbon Camera via Hardware ISP:** Low-latency zero-copy video capture using `Picamera2` leveraging the Raspberry Pi 5 Image Signal Processor (PiSP) at 30 FPS.
- **Threaded Zero-Lag Object Detection:** Asynchronous background YOLOv8 ONNX inference runs decoupled from the camera capture loop, eliminating video lag.
- **Spatial 2D-to-3D Depth Projection:** Bounding boxes from the camera are projected into the multizone depth matrix, yielding accurate physical 3D distance and lateral azimuth for every obstacle.
- **Ground Hazard & Elevation Profiling:** Bottom rows of the depth matrix calculate real-time ground-plane slope, alerting the user to drop-offs, stairs down, curbs, and elevation bumps before they trip.
- **Earbud Spoken Guidance & Proximity Haptics:** Voice announcements generated via `espeak-ng` with direct digital volume attenuation streamed over Bluetooth earbuds or I2S amplifiers, backed by a GPIO 13 PWM proximity buzzer.

---

## 2. System Architecture

The pipeline uses an asynchronous, multi-threaded producer-consumer architecture to guarantee zero latency and smooth execution across heterogeneous sensors:

```
[RPi CSI Camera]  ──► [camera.py (Picamera2)]  ──┬──► [detector.py (YOLOv8 ONNX)] ──┐
(640x480 @ 30 FPS)                               │   (Async inference thread)        │
                                                 │                                   ▼
[Dual VL53L5CX]   ──► [tof_sensor.py] ───────────┴────────────────────────► [fusion.py]
(Bus 1 & Bus 3)       (Async 8x16 depth matrix)                                      │
                                                                 ┌───────────────────┴───────────────────┐
                                                                 ▼                                       ▼
                                                      [buzzer.py (PWM GPIO 13)]              [caption.py]
                                                      (Pitch/rate scales with distance)                   │
                                                                                                          ▼
                                                                                                [speaker.py (TTS)]
                                                                                                (Bluetooth / I2S)
                                                                                                          │
                                                                                                          ▼
                                                                                                [cv2.imshow (HUD)]
```

---

## 3. Hardware Specifications & Pinout

| Component | Interface | Raspberry Pi 5 Connection | Details |
|:---|:---|:---|:---|
| **Raspberry Pi 5** | Core SBC | 8GB RAM, Broadcom BCM2712 Quad-Core Cortex-A76 | Debian Bookworm (64-bit) |
| **CSI Camera (OV5647)** | 15-pin FPC Ribbon | Pi 5 `CAM/DISP 0` or `CAM/DISP 1` | Hardware ISP, 640x480 @ 30 FPS |
| **Left ToF (VL53L5CX)** | Hardware I2C (Bus 1) | **SDA: GPIO 2 (Pin 3), SCL: GPIO 3 (Pin 5)** | Default address `0x29`, 45° FoV |
| **Right ToF (VL53L5CX)** | Software I2C (Bus 3) | **SDA: GPIO 23 (Pin 16), SCL: GPIO 24 (Pin 18)**| Default address `0x29`, 45° FoV |
| **Bluetooth Earbuds** | Bluetooth 5.0 | Paired via BlueZ / PipeWire | Stereo output & mic capture |
| **Proximity Buzzer** | Hardware PWM | **GPIO 13 (Physical Pin 33)** + GND | Frequency & duty scale with distance |
| **I2S DAC (Optional)** | Hardware I2S | **BCLK: GPIO 18, LRCLK: GPIO 19, DIN: GPIO 21** | MAX98357A / HiFiBerry DAC |

---

## 4. Software Components & Modules

### [`main.py`](file:///Users/maankumawat15/Desktop/ProjYXM/ATLASv1/main.py) — Master Orchestration Loop
Coordinates sensor acquisition, passes frame data to YOLO and depth to fusion, manages cooldowns, updates the buzzer, dispatches TTS voice alerts, and renders the live HUD dashboard.

### [`camera.py`](file:///Users/maankumawat15/Desktop/ProjYXM/ATLASv1/camera.py) — Zero-Lag Camera Interface
- Uses official `Picamera2` in `create_preview_configuration` mode.
- Bypasses multi-frame buffer queues, grabbing the newest hardware frame on every VSYNC tick.
- Fallback support for standard USB webcams via OpenCV V4L2.

### [`tof_sensor.py`](file:///Users/maankumawat15/Desktop/ProjYXM/ATLASv1/tof_sensor.py) — Dual Multizone Depth Engine
- Operates on two separate I2C buses simultaneously without I2C address reassignment conflicts.
- **Asynchronous Double-Buffering:** Updates Left and Right sensor readings independently so that phase differences between the two sensors never cause frame drops or latency stutter.
- Stitches the two $8 \times 8$ matrices into an $8 \times 16$ panoramic array (128 zones).
- Computes ground-level elevation profiles from the bottom matrix rows to identify drop-offs and steps.

### [`detector.py`](file:///Users/maankumawat15/Desktop/ProjYXM/ATLASv1/detector.py) — Threaded Neural Object Detection
- Runs an optimized `yolov8n.onnx` model inside an asynchronous worker thread.
- Processes incoming frames independently without stalling the high-FPS camera or HUD loops.

### [`fusion.py`](file:///Users/maankumawat15/Desktop/ProjYXM/ATLASv1/fusion.py) — Spatial Camera-to-ToF Engine
- Projects 2D bounding boxes across the 16 ToF columns spanning the 90° FoV.
- Accounts for chest-mounted physical separation (~18 cm baseline) and parallax convergence.
- Filters invalid or non-detection zones and extracts the median and nearest obstacle depth in centimeters.

### [`caption.py`](file:///Users/maankumawat15/Desktop/ProjYXM/ATLASv1/caption.py) — Priority Audio Arbitrator
- Prioritizes urgent hazards (e.g., obstacles $< 30\text{ cm}$ or sudden steps down) over distant background objects.
- Formulates concise, natural spoken alerts (e.g., *"Caution! Person very close, 35 centimeters ahead"*).
- Enforces configurable cooldown timers to avoid spamming the user.

### [`speaker.py`](file:///Users/maankumawat15/Desktop/ProjYXM/ATLASv1/speaker.py) — Audio TTS Engine
- Routes audio through connected Bluetooth earbuds via PipeWire/ALSA or hardware I2S amplifiers.
- Features digital software volume scaling (`vol` filter) for comfortable, in-ear listening.
- Supports both mono listening in both earbuds (`AUDIO_MONO = True`) and directional stereo panning (`remix 1 0` / `remix 0 1`).

### [`buzzer.py`](file:///Users/maankumawat15/Desktop/ProjYXM/ATLASv1/buzzer.py) — PWM Proximity Feedback
- Modulates pulse rate and frequency inversely proportional to obstacle distance on GPIO 13.
- Fast pulses for obstacles $< 60\text{ cm}$; continuous urgent tone for obstacles $< 25\text{ cm}$.

---

## 5. Sensor Fusion & Spatial Geometry

```
                    Camera View (~65° - 70° Horizontal FoV)
         [---------------------------------------------------------]
                     Dual ToF 8x16 Matrix (90° Combined FoV)
         [ Col 0 .. 7 (Left Sensor) ] [ Col 8 .. 15 (Right Sensor) ]
                      \              |              /
                       \             |             /
                        [  Left ToF  |  Right ToF  ]
                        [  (Bus 1)   |  (Bus 3)    ]
                              18 cm Separation
```

- **Parallax Compensation:** Left sensor optical axis is offset $-9\text{ cm}$ and Right is offset $+9\text{ cm}$ from the chest centerline. The cones intersect at $\approx 22\text{ cm}$ forward distance, providing seamless coverage beyond close range.
- **Ground Plane Trigonometry:** The expected distance $d_{\text{expected}}$ to flat ground at tilt angle $\theta_{\text{tilt}}$ from mount height $h$ is:
  $$d_{\text{expected}} = \frac{h}{\sin(\theta_{\text{tilt}} + \theta_{\text{elevation}})}$$
  Any sudden deviation $\Delta h \ge 6\text{ cm}$ triggers an immediate step-up or drop-off alert.

---

## 6. Real-Time HUD Dashboard

When a display or desktop is active (`SHOW_DISPLAY = True`), ATLASv1 renders an integrated visual dashboard:

1. **Color Camera Feed:** High-framerate RGB stream with labeled bounding boxes and metric distances.
2. **Dual ToF Heatmap (Top-Right):** Real-time $8 \times 16$ false-color depth matrix labeled `"Dual ToF (90°)"` displaying distance values using the JET colormap.
3. **Bottom Hazard Banner:** Dynamic status bar displaying system FPS, minimum forward clearance, and high-visibility red alerts when floor hazards (e.g., `⚠️ HAZARD: STEP_DOWN (~8cm)`) are detected.

---

## 7. Installation & Setup

### A. Raspberry Pi OS Prerequisites
Ensure you are running **Raspberry Pi OS Bookworm (64-bit)**.

Add the required hardware overlays to `/boot/firmware/config.txt`:
```ini
# Hardware I2C (Bus 1 for Left ToF)
dtparam=i2c_arm=on
dtparam=i2c_arm_baudrate=400000

# Software GPIO I2C (Bus 3 for Right ToF)
dtoverlay=i2c-gpio,bus=3,i2c_gpio_sda=23,i2c_gpio_scl=24

# Camera Auto-Detection
camera_auto_detect=1

# Optional: I2S Audio Amp (if using MAX98357A)
dtoverlay=hifiberry-dac
```
*Reboot after saving changes: `sudo reboot`*

### B. Install System Dependencies
```bash
sudo apt update
sudo apt install -y python3-opencv python3-pip sox libsox-fmt-all espeak-ng alsa-utils i2c-tools
```

### C. Set Up Virtual Environment
```bash
python3 -m venv ~/ATLASv1/myenv --system-site-packages
source ~/ATLASv1/myenv/bin/activate
pip install numpy smbus2 vl53l5cx_ctypes picamera2
```

---

## 8. Running ATLASv1

### Pair Bluetooth Earbuds:
Connect your earbuds using the desktop Bluetooth menu or terminal:
```bash
bluetoothctl
# scan on -> pair <MAC> -> connect <MAC> -> trust <MAC>
```

### Launch the Navigation Pipeline:
```bash
cd ~/ATLASv1
source myenv/bin/activate
python3 main.py
```
*To exit, press **`q`** in the video window or press **`Ctrl+C`** in the terminal.*

---

## 9. Diagnostic & Test Utilities

The repository contains dedicated diagnostic scripts to verify each hardware subsystem independently:

| Script | Purpose | Command |
|:---|:---|:---|
| **`test_bluetooth_audio.py`** | Tests earbud mono audio playback & records 4s from the earbud mic | `python3 test_bluetooth_audio.py` |
| **`test_camera_preview.py`** | Opens a live 640x480 camera preview window from the CSI ribbon camera | `python3 test_camera_preview.py` |
| **`test_tof_live.py`** | Live terminal monitor of Left (Bus 1) and Right (Bus 3) ToF distances | `python3 test_tof_live.py` |
| **`test_single_tof_diag.py`** | Step-by-step diagnostic for VL53L5CX hardware, firmware upload & I2C | `python3 test_single_tof_diag.py` |
| **`test_speakers.py`** | Legacy test for MAX98357A I2S hardware speaker amplifiers | `python3 test_speakers.py` |

---

## License
Developed for the ATLAS Assistive Navigation System Project. Distributed under the MIT License.
