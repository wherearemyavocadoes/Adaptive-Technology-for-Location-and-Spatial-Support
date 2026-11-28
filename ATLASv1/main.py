"""
main.py — ATLASv1 Assistive Navigation System (Next-Gen ToF + YOLO Spatial Fusion)

Main orchestration loop uniting:
  1. Threaded Dual/Single VL53L5CX Multizone ToF Matrix (15 Hz)
  2. Threaded Zero-Lag YOLOv8 Object Detection
  3. Spatial Camera-ToF Depth Fusion Engine
  4. Real-time Floor Hazard & Drop-Off Detection
  5. Natural Spoken Voice Guidance (espeak-ng)
  6. Proximity Buzzer Alert System (PWM)
  7. Real-Time HUD Dashboard

Usage:
    python3 -m ATLASv1.main
    or from within ATLASv1/: python3 main.py

Run target: Raspberry Pi 5 / Wearable Hardware
"""

import os
import sys
import time

# Fix Qt/Wayland display errors on Raspberry Pi
os.environ["QT_QPA_PLATFORM"] = "xcb"
os.environ["QT_LOGGING_RULES"] = "qt.qpa.*=false"

import cv2
import numpy as np

# Ensure package/relative import compatibility
if __package__ is None or __package__ == '':
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from ATLASv1 import config
    from ATLASv1.camera import Camera
    from ATLASv1.tof_sensor import DualToFSensor
    from ATLASv1.detector import ObjectDetector
    from ATLASv1.fusion import SpatialFusionEngine
    from ATLASv1.caption import CaptionGenerator
    from ATLASv1.speaker import Speaker
    from ATLASv1.buzzer import Buzzer
else:
    from . import config
    from .camera import Camera
    from .tof_sensor import DualToFSensor
    from .detector import ObjectDetector
    from .fusion import SpatialFusionEngine
    from .caption import CaptionGenerator
    from .speaker import Speaker
    from .buzzer import Buzzer

try:
    import RPi.GPIO as GPIO
    RPI_AVAILABLE = True
except ImportError:
    RPI_AVAILABLE = False


def print_banner():
    print()
    print("=" * 60)
    print("  ATLASv1 — Assistive Wearable Navigation System")
    print("  Multizone Dual ToF + Real-Time YOLO Spatial Fusion")
    print("=" * 60)
    print()
    print("  Architecture:")
    print(f"    • Sensor 1: Left VL53L5CX (Bus {config.I2C_BUS_LEFT}) [45° FoV]")
    print(f"    • Sensor 2: Right VL53L5CX (Bus {config.I2C_BUS_RIGHT}) [45° FoV / Dual Mode]")
    print("    • Camera:   USB Live Video (640x480)")
    print("    • Neural:   Ultralytics YOLOv8 ONNX")
    print("    • Audio:    espeak-ng Voice + GPIO 13 PWM Buzzer")
    print()


def render_hud(frame, fused_detections, depth_matrix, elevation_info, fps, is_dual):
    """
    Renders an integrated HUD containing RGB video, bounding boxes with fused distances,
    stitched ToF heatmap overlay, and floor hazard alerts.
    """
    h, w = frame.shape[:2]

    # 1. Annotate Camera Frame with Bounding Boxes
    for det in fused_detections:
        x1, y1, x2, y2 = det['box']
        label = det['label']
        conf = det['confidence']
        dist_cm = det.get('distance_cm', None)
        pos = det.get('position', 'center')

        very_close_th = getattr(config, "CAPTION_VERY_CLOSE", 40.0)
        close_th = getattr(config, "CAPTION_CLOSE_THRESHOLD", 70.0)

        if dist_cm is not None and dist_cm < very_close_th:
            box_col = (0, 0, 255)      # Red (Urgent)
        elif dist_cm is not None and dist_cm < close_th:
            box_col = (0, 165, 255)    # Orange/Yellow
        else:
            box_col = (0, 255, 100)    # Green

        cv2.rectangle(frame, (x1, y1), (x2, y2), box_col, 2)

        if dist_cm is not None:
            dist_str = f"{dist_cm/100.0:.1f}m" if dist_cm >= 100 else f"{dist_cm:.0f}cm"
            lbl = f"{label} {conf:.0%} | {dist_str} [{pos}]"
        else:
            lbl = f"{label} {conf:.0%}"

        (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw + 4, y1), box_col, -1)
        cv2.putText(frame, lbl, (x1 + 2, y1 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)

    # 2. Render ToF Depth Heatmap Overlay (Top-Right of screen)
    if depth_matrix is not None:
        t_rows, t_cols = depth_matrix.shape
        clipped = np.clip(depth_matrix, 0, 250)
        inv_norm = ((1.0 - (clipped / 250.0)) * 255.0).astype(np.uint8)
        color_map = cv2.applyColorMap(inv_norm, cv2.COLORMAP_JET)

        # Draw mini heatmap
        heat_w = 160 if is_dual else 100
        heat_h = 80
        heat_resized = cv2.resize(color_map, (heat_w, heat_h), interpolation=cv2.INTER_NEAREST)

        x_offset = w - heat_w - 15
        y_offset = 15

        # Background card
        cv2.rectangle(frame, (x_offset - 4, y_offset - 18), (w - 11, y_offset + heat_h + 4), (20, 20, 30), -1)
        cv2.rectangle(frame, (x_offset - 4, y_offset - 18), (w - 11, y_offset + heat_h + 4), (80, 80, 100), 1)
        mode_str = "Dual ToF (90°)" if is_dual else "ToF (45°)"
        cv2.putText(frame, mode_str, (x_offset, y_offset - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 255, 200), 1)
        frame[y_offset:y_offset + heat_h, x_offset:x_offset + heat_w] = heat_resized

    # 3. Floor Hazard & Status Banner (Bottom)
    hazards = elevation_info.get('hazards', [])
    banner_y = h - 12
    if hazards:
        primary_h = hazards[0]
        banner_txt = f"⚠️ HAZARD: {primary_h['type'].upper()} {primary_h['position'].upper()} (~{primary_h['height_cm']:.0f}cm)"
        cv2.rectangle(frame, (0, h - 30), (w, h), (20, 20, 200), -1)
        cv2.putText(frame, banner_txt, (15, banner_y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    else:
        min_d = np.min(depth_matrix[depth_matrix > 5]) if np.any(depth_matrix > 5) else config.MAX_RANGE_CM
        min_str = f"{min_d:.0f}cm" if min_d < 100 else f"{min_d/100:.1f}m"
        status_txt = f"FPS: {fps:.1f} | Min Clear: {min_str} | Floor Level"
        cv2.rectangle(frame, (0, h - 25), (w, h), (30, 40, 30), -1)
        cv2.putText(frame, status_txt, (15, banner_y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 255, 200), 1)

    return frame


def main():
    print_banner()

    print("[main] Initializing ATLASv1 pipeline...")
    cam = Camera()
    tof = DualToFSensor()
    det = ObjectDetector()
    fusion = SpatialFusionEngine()
    cap = CaptionGenerator()
    spk = Speaker()
    bz = Buzzer()

    try:
        # Load YOLO model
        det.load_model()

        # Start hardware & background workers
        spk.start()
        bz.start()
        tof.start()
        cam.start()

        # Start threaded YOLO inference loop
        det.start(cam)

        time.sleep(1.0)
        print("\n[main] All systems online — Navigation Active!")
        print("[main] Press 'q' in video window or Ctrl+C to quit.\n")
        spk.speak("ATLAS navigation system ready")

        frame_count = 0
        loop_start = time.time()
        fps = 0.0

        while True:
            t_start = time.time()

            # 1. Non-blocking read of ToF Depth Matrix and Floor Elevation
            depth_matrix, is_dual = tof.get_depth_matrix()
            elevation_info = tof.get_elevation()
            min_distance_cm = tof.get_min_distance()

            # 2. Non-blocking read of YOLO detections
            detections, _ = det.get_detections()

            # 3. Spatial Camera-ToF Fusion
            fused_detections = fusion.fuse_detections(
                detections, depth_matrix,
                frame_width=config.CAMERA_WIDTH,
                frame_height=config.CAMERA_HEIGHT
            )

            # 4. Proximity Buzzer Alert update
            bz.update(min_distance_cm)

            # 5. Spoken Navigation Voice Guidance (Spatial Audio)
            caption_text, caption_pos = cap.generate(fused_detections)
            if caption_text:
                spk.speak(caption_text, position=caption_pos)

            # 5b. Floor Hazard Voice Guidance (Spatial Audio)
            hazard_text, hazard_pos = cap.generate_hazard_caption(elevation_info)
            if hazard_text:
                spk.speak(hazard_text, position=hazard_pos)

            # 6. Real-Time HUD Display
            if config.SHOW_DISPLAY:
                live_frame = cam.get_frame()
                if live_frame is not None:
                    hud_frame = render_hud(
                        live_frame, fused_detections,
                        depth_matrix, elevation_info,
                        fps, is_dual
                    )
                    cv2.imshow("ATLASv1 Navigation HUD", hud_frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        print("\n[main] Quit requested.")
                        break

            frame_count += 1
            elapsed_total = time.time() - loop_start
            if frame_count % 15 == 0:
                fps = frame_count / max(0.001, elapsed_total)

            elapsed_step = time.time() - t_start
            remaining = config.MAIN_LOOP_DELAY - elapsed_step
            if remaining > 0:
                time.sleep(remaining)

    except KeyboardInterrupt:
        print("\n[main] Interrupted by user.")

    except Exception as e:
        print(f"\n[main] ERROR: {e}")
        import traceback
        traceback.print_exc()

    finally:
        print("\n[main] Shutting down ATLASv1...")
        spk.speak("Navigation stopping")
        time.sleep(0.5)

        det.stop()
        tof.stop()
        cam.stop()
        bz.cleanup()
        spk.stop()

        if config.SHOW_DISPLAY:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass

        if RPI_AVAILABLE:
            try:
                GPIO.cleanup()
            except Exception:
                pass

        print("[main] ATLASv1 shutdown complete. Goodbye!")


if __name__ == "__main__":
    main()
