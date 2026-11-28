"""
buzzer.py — Threaded Proximity Alert Buzzer for ATLASv1.

Drives active PWM tone alerts on GPIO 13 based on the nearest obstacle
or floor elevation hazard detected by the fused sensor pipeline.

Distance tiers:
    > 100 cm   -> Silent (no buzzer at > 1.0m)
    70-100 cm  -> Slow, low-frequency beep (~1.5 Hz)
    40-70 cm   -> Faster beep (~3.5 Hz)
    20-40 cm   -> Rapid beep (~7 Hz)
    < 20 cm    -> Continuous urgent tone

Features:
    - 20ms sliced sleep: responds instantly to distance changes without waiting
      for the previous slow beep pause to expire.

Run target: Raspberry Pi 5 / Wearable Hardware
"""

import time
import threading

try:
    import RPi.GPIO as GPIO
    RPI_AVAILABLE = True
except ImportError:
    RPI_AVAILABLE = False

from . import config


class Buzzer:
    """
    Threaded PWM Buzzer Proximity Driver.
    """

    def __init__(self, pin=None):
        self.pin = pin or config.BUZZER_PIN
        self._distance = 999.0
        self._lock = threading.Lock()
        self._running = False
        self._thread = None
        self._pwm = None

        if RPI_AVAILABLE:
            try:
                GPIO.setmode(GPIO.BCM)
                GPIO.setwarnings(False)
                GPIO.setup(self.pin, GPIO.OUT)
                self._pwm = GPIO.PWM(self.pin, 1000)
            except Exception as e:
                print(f"[buzzer] GPIO PWM initialization error: {e}")
                self._pwm = None

    def _tone(self, frequency, duration):
        if not RPI_AVAILABLE or self._pwm is None:
            time.sleep(duration)
            return
        try:
            self._pwm.ChangeFrequency(frequency)
            self._pwm.start(90)
            time.sleep(duration)
            self._pwm.stop()
        except Exception:
            pass

    def _get_params(self, distance):
        if distance > config.BUZZER_TIER_OFF:
            # > 100 cm: Silent
            return (0, 0, 0)
        elif distance > config.BUZZER_TIER_SLOW:
            # 70–100 cm: Slow low-pitch pulse (~1.5 Hz)
            return (550, 0.06, 0.60)
        elif distance > config.BUZZER_TIER_MEDIUM:
            # 40–70 cm: Faster pulse (~3.5 Hz)
            return (850, 0.06, 0.22)
        elif distance > config.BUZZER_TIER_FAST:
            # 20–40 cm: Rapid pulse (~7 Hz)
            return (1200, 0.05, 0.09)
        else:
            # < 20 cm: Continuous urgent tone
            return (1500, 0.30, 0.0)

    def _background_loop(self):
        while self._running:
            with self._lock:
                d = self._distance

            freq, on_t, off_t = self._get_params(d)

            if freq == 0:
                time.sleep(0.05)
            elif off_t == 0:
                self._tone(freq, on_t)
                time.sleep(0.01)
            else:
                self._tone(freq, on_t)
                # Responsive sliced sleep: checks for distance changes every 20ms
                t_end = time.time() + off_t
                while time.time() < t_end and self._running:
                    time.sleep(0.02)
                    with self._lock:
                        if self._distance != d:
                            # Distance updated! Break pause early to adapt frequency immediately
                            break

    def start(self):
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._background_loop, daemon=True)
        self._thread.start()
        print(f"[buzzer] PWM buzzer started on GPIO {self.pin}.")

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)
        if self._pwm:
            try:
                self._pwm.stop()
            except Exception:
                pass
            self._pwm = None
        print("[buzzer] Buzzer stopped.")

    def update(self, distance_cm):
        with self._lock:
            self._distance = float(distance_cm)

    def cleanup(self):
        self.stop()
