# ATLASv1 — Adaptive Technology for Location & Spatial Support

[![Platform: Raspberry Pi 5](https://img.shields.io/badge/Platform-Raspberry%20Pi%205-C51A4A?logo=raspberry-pi)](https://www.raspberrypi.com/)
[![Vision: YOLOv8n ONNX](https://img.shields.io/badge/Vision-YOLOv8n%20ONNX-00599C?logo=opencv)](https://opencv.org/)
[![ToF: Dual VL53L5CX](https://img.shields.io/badge/ToF-Dual%20VL53L5CX%20(128%20Zones)-FF6F00)](https://www.st.com/)
[![TTS: Piper Offline Neural](https://img.shields.io/badge/TTS-Piper%20Offline%20Neural%20(~50ms)-6B21A8)](https://github.com/rhasspy/piper)
[![Audio: Bluetooth Earbuds + PWM](https://img.shields.io/badge/Audio-Bluetooth%205.0%20%2B%20PWM%20Buzzer-16A34A)](https://www.bluez.org/)

**ATLASv1** is a real-time, **100% offline** edge-AI wearable navigation assistant designed for Blind and Low-Vision (BLV) individuals. Running natively on the **Raspberry Pi 5**, it fuses a **128-zone Dual Time-of-Flight (VL53L5CX) depth array** with **YOLOv8n computer vision** and **Piper offline neural speech synthesis** to detect obstacles, measure metric distances in centimeters, and deliver natural human voice guidance via Bluetooth earbuds alongside a distance-modulated PWM proximity buzzer.

> 📄 **Full Technical Reference:** See [ATLASv1_Documentation.pdf](ATLASv1_Documentation.pdf) for the complete architecture, hardware wiring, and engineering deep dive.

---

## System Pipeline Flowchart

![ATLASv1 Real-Time Pipeline Flowchart](figures/pipeline_flowchart.svg)

---

## Key Features & Engineering Highlights

- **100% Offline Human Neural Voice (`Piper TTS`):** Uses on-device ONNX neural synthesis (`en_US-lessac-medium`) for natural human speech in **50–70 ms** on the Raspberry Pi 5 CPU—zero internet required (~30× faster than cloud TTS), backed by an MD5 WAV audio cache (`0.06 ms` repeat playback).
- **Zero-Backlog Real-Time Audio Mailbox:** Replaces FIFO queue buffering with a single-slot mailbox and urgent subprocess preemption (`< 40 cm`), ensuring spoken alerts always describe the live scene rather than stale detections.
- **Zero-Lag CSI Camera (`Picamera2`):** Hardware ISP (PiSP) preview mode captures native `RGB888` frames at `640×480 @ 30 FPS` with accurate natural colors.
- **Dual Multizone ToF Depth Array (`8×16 = 128 zones`):** Independent double-buffering across Bus 1 (Left) and Bus 3 (Right) provides a stitched **90° horizontal FoV** at 15 Hz without dual-sensor synchronization stalls.
- **Parallax-Aware 2D-to-3D Spatial Fusion:** Projects YOLO bounding boxes onto the 16 ToF columns, accounting for the `18 cm` chest-mount sensor baseline to extract true metric distance and lateral bearing (`Left` / `Center` / `Right`).
- **Bluetooth Earbuds Mono & Volume Control:** Routes audio via BlueZ/PipeWire with SoX `remix 1 1` (equal mono in both ears) and software digital volume scaling (`TTS_VOLUME = 0.15`).

---

## Tiered Proximity Alert System

To prevent audio fatigue, ATLASv1 remains **completely silent beyond 1.5 m** and escalates voice urgency and GPIO 13 PWM buzzer cadence as obstacles approach:

![ATLASv1 Tiered Proximity Alert Thresholds](figures/alert_tiers.svg)

| Distance Tier | Voice Guidance (`caption.py`) | Cooldown | PWM Buzzer (`buzzer.py`, GPIO 13) |
| :--- | :--- | :---: | :--- |
| **> 1.5 m** (`> 150 cm`) | **SILENT** (Ignored) | — | **OFF** |
| **1.5 m – 1.0 m** | Object & distance report (*"Person, 1.3 meters ahead"*) | `3.0 s` | **OFF** |
| **1.0 m – 0.7 m** | Object & distance report (*"Person, 85 centimeters ahead"*) | `2.0 s` | **Slow low-frequency beep** (`550 Hz`, `~1.5 Hz`) |
| **0.7 m – 0.4 m** | Caution close (*"Caution, person close, 55 centimeters ahead"*) | `1.5 s` | **Faster beep** (`850 Hz`, `~3.5 Hz`) |
| **< 0.4 m** (`< 40 cm`) | **Urgent preemption** (*"Caution! Person very close..."*) | `0.8 s` | **Rapid beep** (`1200 Hz`, `~7 Hz`; solid `1500 Hz` `< 20 cm`) |

---

## Hardware Architecture & Sensor Geometry

![Dual VL53L5CX and CSI Camera Fusion Geometry](figures/sensor_fusion_geometry.svg)

| Component | Interface | Raspberry Pi 5 Pinout | Role |
| :--- | :--- | :--- | :--- |
| **Raspberry Pi 5** | Core Edge SBC | 8 GB RAM, BCM2712 Cortex-A76 | Debian Bookworm 64-bit compute host |
| **CSI Camera (OV5647)** | 15-pin FPC Ribbon | `CAM/DISP 0` or `CAM/DISP 1` | Live `640×480 @ 30 FPS` `RGB888` feed via PiSP |
| **Left ToF (VL53L5CX)** | Hardware I2C (Bus 1) | **SDA: GPIO 2 (Pin 3), SCL: GPIO 3 (Pin 5)** | Left `45°` FoV (Cols `0–7`), `0x29`, `15 Hz` |
| **Right ToF (VL53L5CX)** | Software I2C (Bus 3) | **SDA: GPIO 23 (Pin 16), SCL: GPIO 24 (Pin 18)** | Right `45°` FoV (Cols `8–15`), `0x29`, `15 Hz` |
| **Bluetooth Earbuds** | Bluetooth 5.0 (A2DP/HFP) | Paired via BlueZ / PipeWire | Mono human voice guidance (`vol 0.15`) + mic |
| **Proximity Buzzer** | Hardware PWM | **GPIO 13 (Pin 33)** + GND | Distance-modulated tactile audio pulse |

---

## Repository Structure

```text
├── ATLASv1/
│   ├── main.py                    # Master 100+ FPS orchestration loop & OpenCV HUD
│   ├── config.py                  # Pinouts, alert tiers, TTS & sensor configuration
│   ├── camera.py                  # Zero-lag Picamera2 CSI RGB888 capture thread
│   ├── tof_sensor.py              # Dual VL53L5CX independent double-buffering + elevation
│   ├── detector.py                # Asynchronous YOLOv8n ONNX inference thread
│   ├── fusion.py                  # Parallax-aware 2D-to-3D spatial projection engine
│   ├── caption.py                 # Tiered proximity arbitrator & cadence controller
│   ├── speaker.py                 # Piper offline neural TTS + single-slot mailbox + SoX
│   ├── buzzer.py                  # GPIO 13 PWM driver with 20 ms sliced polling
│   ├── test_bluetooth_audio.py    # Earbud mono playback & mic diagnostic utility
│   └── models/piper/              # Offline Piper neural voice model (en_US-lessac-medium)
├── figures/                       # Architecture, tier, and sensor geometry SVG diagrams
├── ATLASv1_Documentation.pdf      # Complete technical documentation PDF
├── ATLASv1_Documentation.html     # HTML source for documentation PDF
└── README.md
```

---

## Quick Start (Raspberry Pi 5)

### 1. Firmware Configuration (`/boot/firmware/config.txt`)
```ini
dtparam=i2c_arm=on
dtparam=i2c_arm_baudrate=400000
dtoverlay=i2c-gpio,bus=3,i2c_gpio_sda=23,i2c_gpio_scl=24
camera_auto_detect=1
```

### 2. System & Python Dependencies
```bash
sudo apt update
sudo apt install -y python3-opencv python3-pip sox libsox-fmt-all espeak-ng alsa-utils i2c-tools
python3 -m venv ~/ATLASv1/myenv --system-site-packages
source ~/ATLASv1/myenv/bin/activate
pip install numpy smbus2 vl53l5cx_ctypes picamera2 piper-tts
```

### 3. Run ATLASv1
```bash
# Place yolov8n.onnx in ATLASv1/models/yolov8n.onnx, then:
cd ATLASv1
python3 main.py
```

### 4. Audio Diagnostic
```bash
python3 test_bluetooth_audio.py
```
