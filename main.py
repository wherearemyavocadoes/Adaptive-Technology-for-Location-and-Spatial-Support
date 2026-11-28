"""
main.py — ILGC Assistive Navigation System (Iteration 3 — Fully Threaded)

Main orchestration loop for the assistive navigation system.
Ties together all pipeline stages:

    Camera (threaded) -> Detection (threaded) -> Ultrasonic (threaded)
           -> Kalman Filter -> Caption -> TTS Speaker (threaded)
           -> Buzzer (threaded, proximity alerts)
           -> Floor Hazard Detection (threaded, MiDaS depth)

All heavy I/O and inference run on background threads.
The main loop is a fast poller (~100+ FPS) that reads the latest
results from each module and reacts instantly.

Threading architecture:
    Thread 1: Camera         — captures frames in a tight loop
    Thread 2: Detector       — runs YOLO inference on latest frame
    Thread 3: FloorHazard    — runs MiDaS depth analysis every ~1s
    Thread 4: Ultrasonic     — reads HC-SR04 sensor every ~50ms
    Thread 5: Buzzer         — drives PWM tone based on distance
    Thread 6: Speaker        — drains TTS queue via espeak

    Main loop: reads latest results, generates captions, updates display

Run this in Thonny on the Raspberry Pi.

Prerequisites:
    1. Run 'python3 download_model.py' first to get model files
    2. Install deps: pip install opencv-python numpy
    3. Connect hardware: webcam, HC-SR04 (TRIG=23, ECHO=24),
       buzzer (GPIO 13), speaker (3.5mm or USB)

Usage:
    Press the Run button in Thonny, or:
    python3 main.py

    Press 'q' in the display window or Ctrl+C to quit.

Run target: Raspberry Pi / Thonny
"""

import os
import sys
import time

# Fix Qt/Wayland display errors on RPi
os.environ["QT_QPA_PLATFORM"] = "xcb"
os.environ["QT_LOGGING_RULES"] = "qt.qpa.*=false"

import cv2
import numpy as np

# Import pipeline modules
import config
from camera import Camera
from ultrasonic import UltrasonicSensor
from detector import ObjectDetector
from kalman_filter import KalmanFilter1D
from caption import CaptionGenerator
from speaker import Speaker
from buzzer import Buzzer
from depth_map import FloorHazardDetector

# For GPIO cleanup
try:
    import RPi.GPIO as GPIO
    RPI_AVAILABLE = True
except ImportError:
    RPI_AVAILABLE = False


def print_banner(): #Printing the startup info
    """Print startup banner."""
    print()
    print("=" * 55)
    print("  ILGC Assistive Navigation System")
    print("  Intelligent Indoor/Outdoor Navigation for BLV")
    print("  [Fully Threaded Architecture]")
    print("=" * 55)
    print()
    print("  Hardware:")
    print(f"    Camera:     index {config.CAMERA_INDEX}")
    print(f"    Ultrasonic: TRIG={config.US_TRIG_PIN}, "
          f"ECHO={config.US_ECHO_PIN}")
    print(f"    Buzzer:     GPIO {config.BUZZER_PIN}")
    print(f"    Display:    {'ON' if config.SHOW_DISPLAY else 'OFF'}")
    print()
    print("  Threads:")
    print("    1. Camera capture (continuous)")
    print("    2. YOLO object detection (continuous)")
    print("    3. MiDaS floor hazard detection (~1s cadence)")
    print("    4. Ultrasonic sensor (~20 Hz)")
    print("    5. Buzzer PWM driver")
    print("    6. TTS speaker queue")
    print()


def main(): #Main pipeline loop
    """Main pipeline loop — fast poller reading threaded results."""
    print_banner() #Printing the info

    # ── Initialize all components ──
    print("[main] Initializing components...") #Printing the message

    #Creating all the objects defined in previously imported modules
    cam = Camera()
    us = UltrasonicSensor()
    det = ObjectDetector()
    kf = KalmanFilter1D()
    cap = CaptionGenerator()
    spk = Speaker()
    bz = Buzzer()
    fhd = FloorHazardDetector()

    try: #Try to load the detection models
        # Load the detection model (takes a few seconds)
        det.load_model() #Loading the YOLO model

        # Load the MiDaS floor hazard model
        fhd.load_model()

        # Start hardware interfaces
        cam.start() #Starting the camera (+ capture thread)
        us.start() #Starting the ultrasonic sensor
        spk.start() #Starting the speaker
        bz.start() #Starting the buzzer

        # Start threaded detection (grabs frames from cam automatically)
        det.start(cam)

        # Start floor hazard detector (runs on its own slow cadence)
        fhd.start(cam)

        print()
        print("[main] All systems ready — 6 background threads active!")
        print("[main] Press 'q' in display window or "
              "Ctrl+C to stop")
        print("-" * 55)
        print()

        # Announce system ready
        spk.speak("Navigation system ready")

        # ── Main loop (fast poller) ──
        frame_count = 0 #Counting the number of frames
        loop_start = time.time() #Recording the starting time of the main loop

        while True: #Infinite loop for the main pipeline
            iter_start = time.time() #Recording the starting time of the current iteration of the main loop

            # 1. Read ultrasonic distance and filter it
            raw_dist = us.get_distance() #Getting the raw distance from the ultrasonic sensor
            filtered_dist = kf.update(raw_dist) #Filtering the distance using the Kalman filter
            velocity = kf.get_velocity() #Getting the velocity from the Kalman filter

            # 2. Update buzzer with filtered distance
            bz.update(filtered_dist) #Updating the buzzer with the filtered distance

            # 3. Get latest detection results (non-blocking!)
            # The detector thread runs YOLO inference continuously
            # in the background. We just read the latest results here.
            detections, det_frame = det.get_detections()

            # 4. Generate caption
            caption_text = cap.generate(detections, filtered_dist) #Generating caption

            # 4b. If no detection but something is close, generate proximity-only warning
            if caption_text is None and not detections: #If no caption text is generated and no detections are made
                caption_text = cap.generate_proximity_warning(
                    filtered_dist
                )

            # 4c. Check for floor hazards (non-blocking, its own cadence)
            # get_hazard() just reads the latest result from the
            # background thread — does not block the main loop.
            hazard = fhd.get_hazard()
            hazard_caption = cap.generate_hazard_caption(hazard)
            if hazard_caption:
                spk.speak(hazard_caption)

            # 5. Speak the caption
            if caption_text: #If caption text is generated
                spk.speak(caption_text) #Speaking the caption

            # 6. Display (optional, for debugging)
            if config.SHOW_DISPLAY:
                # Use the latest camera frame for display
                display_frame = cam.get_frame()
                if display_frame is not None:
                    annotated = det.annotate_frame(
                        display_frame.copy(), detections, filtered_dist
                    )

                    # Add status bar
                    fps = frame_count / max(
                        0.001, time.time() - loop_start
                    )
                    vel_str = f"vel={velocity:+.0f}cm/s"
                    status = (f"FPS:{fps:.1f} | "
                             f"Raw:{raw_dist:.0f}cm | "
                             f"Filt:{filtered_dist:.0f}cm | "
                             f"{vel_str}")
                    cv2.putText(
                        annotated, status,
                        (10, annotated.shape[0] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        (200, 200, 200), 1
                    )

                    # Build side-by-side: RGB left, depth right
                    depth_color = fhd.get_depth_colormap()
                    if depth_color is not None:
                        h, w = annotated.shape[:2]
                        depth_resized = cv2.resize(
                            depth_color, (w, h),
                            interpolation=cv2.INTER_LINEAR
                        )
                        # Add "DEPTH" label on the depth panel
                        cv2.putText(
                            depth_resized, "MiDaS Depth",
                            (10, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            (255, 255, 255), 2
                        )
                        combined = np.hstack((annotated, depth_resized))
                    else:
                        combined = annotated

                    cv2.imshow("ILGC Navigation", combined)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        print("\n[main] Quit requested")
                        break

            frame_count += 1

            # Small delay to control loop rate
            elapsed = time.time() - iter_start
            remaining = config.MAIN_LOOP_DELAY - elapsed
            if remaining > 0:
                time.sleep(remaining)

    except KeyboardInterrupt:
        print("\n[main] Interrupted by user")

    except Exception as e:
        print(f"\n[main] ERROR: {e}")
        import traceback
        traceback.print_exc()

    finally:
        # ── Cleanup ──
        print()
        print("[main] Shutting down...")
        spk.speak("Navigation system stopping")
        time.sleep(1)

        det.stop()
        fhd.stop()
        bz.cleanup()
        us.cleanup()
        cam.stop()
        spk.stop()

        if config.SHOW_DISPLAY:
            cv2.destroyAllWindows()

        if RPI_AVAILABLE:
            GPIO.cleanup()

        print("[main] Goodbye!")


if __name__ == "__main__":
    main()

