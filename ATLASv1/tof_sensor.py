"""
tof_sensor.py — Threaded Dual/Single VL53L5CX Time-of-Flight (ToF) Sensor Manager.

Manages one or two VL53L5CX 8x8 multizone sensors running in background threads:
  - Single Mode: 1 sensor at 0x29 -> 8x8 depth grid (64 zones, 45° FoV)
  - Dual Mode: Left sensor at 0x29 + Right sensor at 0x30 -> 8x16 stitched grid (128 zones, 90° FoV)
  - Automatic detection & fallback: gracefully operates with 1 sensor if 2nd is not present.

Also computes real-time floor elevation profile and step/drop-off hazard detection.

Run target: Raspberry Pi 5 / Wearable Hardware
"""

import time
import math
import struct
import threading
import numpy as np

try:
    # pyrefly: ignore [missing-import]
    import vl53l5cx_ctypes as vl53l5cx
    # pyrefly: ignore [missing-import]
    from smbus2 import SMBus
    TOF_AVAILABLE = True
except ImportError:
    TOF_AVAILABLE = False
    print("[tof] WARNING: vl53l5cx_ctypes or smbus2 not installed — using simulation mode")

try:
    import RPi.GPIO as GPIO
    RPI_GPIO_AVAILABLE = True
except ImportError:
    RPI_GPIO_AVAILABLE = False

from . import config


class DualToFSensor:
    """
    Threaded Manager for Dual or Single VL53L5CX Multizone Sensors.

    Continuously acquires 8x8 distance matrices in a background thread.
    get_depth_matrix() returns the latest stitched depth array instantly.
    """

    def __init__(self):
        self.resolution = config.TOF_RESOLUTION
        self.ranging_freq = config.TOF_RANGING_FREQ_HZ
        self.max_range_cm = config.MAX_RANGE_CM

        self.sensor_left = None
        self.sensor_right = None
        self.is_dual_mode = False

        # Matrix storage (rows x cols)
        # Single mode: (8, 8) | Dual mode: (8, 16)
        self._depth_matrix = np.full((self.resolution, self.resolution), self.max_range_cm, dtype=np.float32)
        self._latest_left = np.full((self.resolution, self.resolution), self.max_range_cm, dtype=np.float32)
        self._latest_right = np.full((self.resolution, self.resolution), self.max_range_cm, dtype=np.float32)
        self._lock = threading.Lock()
        self._running = False
        self._thread = None

        # Elevation and hazard cache
        self._cached_elevation = {
            'elevation_delta': np.zeros(self.resolution),
            'hazards': []
        }

    def _setup_sensors(self):
        """Initialize left and right VL53L5CX sensors on separate I2C buses."""
        if not TOF_AVAILABLE:
            print("[tof] Running in simulated ToF mode.")
            return

        # 1. Initialize Left sensor on Bus 1
        print(f"[tof] Initializing Left Sensor on I2C Bus {config.I2C_BUS_LEFT} at 0x{config.TOF_SENSOR_ADDR:02x}...")
        try:
            self.sensor_left = vl53l5cx.VL53L5CX(
                i2c_dev=SMBus(config.I2C_BUS_LEFT),
                i2c_addr=config.TOF_SENSOR_ADDR
            )
            self.sensor_left.set_resolution(self.resolution * self.resolution)
            self.sensor_left.set_ranging_frequency_hz(self.ranging_freq)
            self.sensor_left.start_ranging()
            print(f"[tof] Left Sensor initialized successfully.")
        except Exception as e:
            print(f"[tof] ERROR initializing Left Sensor: {e}")
            self.sensor_left = None

        # 2. Initialize Right sensor on Bus 3
        print(f"[tof] Initializing Right Sensor on I2C Bus {config.I2C_BUS_RIGHT} at 0x{config.TOF_SENSOR_ADDR:02x}...")
        try:
            self.sensor_right = vl53l5cx.VL53L5CX(
                i2c_dev=SMBus(config.I2C_BUS_RIGHT),
                i2c_addr=config.TOF_SENSOR_ADDR
            )
            self.sensor_right.set_resolution(self.resolution * self.resolution)
            self.sensor_right.set_ranging_frequency_hz(self.ranging_freq)
            self.sensor_right.start_ranging()
            self.is_dual_mode = True
            print("[tof] Right Sensor initialized! Dual-Sensor 90° FoV Active.")
            with self._lock:
                self._depth_matrix = np.full((self.resolution, self.resolution * 2), self.max_range_cm, dtype=np.float32)
        except Exception as e:
            print(f"[tof] ERROR initializing Right Sensor: {e}")
            self.sensor_right = None
            self.is_dual_mode = False
            print("[tof] Single Sensor 45° FoV Mode Active.")

    def _unpack_distances(self, sensor_obj):
        """Unpack raw byte stream from sensor into 8x8 cm array."""
        if sensor_obj is None:
            return None
        try:
            # Check if fresh data is ready to avoid reading stale or blocking frames
            for fn in ('is_data_ready', 'check_data_ready', 'data_ready'):
                check_fn = getattr(sensor_obj, fn, None)
                if callable(check_fn):
                    try:
                        if not check_fn():
                            return None
                    except Exception:
                        pass
                    break

            data = sensor_obj.get_data()
            raw = bytes(data.distance_mm)
            if len(raw) >= 128:
                raw_dists = struct.unpack('<64h', raw[:128])
            else:
                raw_dists = struct.unpack(f'<{len(raw)//2}h', raw)

            # Convert mm -> cm and reshape to 8x8
            grid_cm = np.array(raw_dists, dtype=np.float32).reshape((self.resolution, self.resolution)) / 10.0
            # Replace non-detections or negative values with max_range_cm
            grid_cm[grid_cm <= 0] = self.max_range_cm
            return grid_cm
        except Exception:
            return None

    def _calculate_elevation_profile(self, depth_matrix):
        """
        Analyze the bottom floor-looking rows of the depth matrix to detect
        steps, curbs, drop-offs, or ground hazards.
        """
        rows, cols = depth_matrix.shape
        tilt_rad = math.radians(config.SENSOR_TILT_DOWN_DEG)
        mount_height = config.SENSOR_MOUNT_HEIGHT_CM

        elevation_delta = np.zeros(cols, dtype=np.float32)
        hazards = []

        floor_rows = range(max(0, rows - config.FLOOR_ROWS_COUNT), rows)
        fov_vert_half = config.TOF_SENSOR_FOV_DEG / 2.0
        zone_angle_vert = config.TOF_SENSOR_FOV_DEG / rows

        for col in range(cols):
            measured_list = []
            expected_list = []

            for r in floor_rows:
                d = depth_matrix[r, col]
                if d <= 5.0 or d >= self.max_range_cm:
                    continue

                # Elevation angle for this row (downwards from horizontal)
                el_deg = -(fov_vert_half - zone_angle_vert * (r + 0.5)) + config.SENSOR_TILT_DOWN_DEG
                el_rad = math.radians(max(1.0, el_deg))

                # Expected geometric distance to flat ground
                expected_d = mount_height / math.sin(el_rad)
                measured_list.append(d)
                expected_list.append(expected_d)

            if measured_list:
                avg_m = np.mean(measured_list)
                avg_e = np.mean(expected_list)
                # Distance delta: expected - measured
                # Positive delta => ground is closer => Bump / Step Up
                # Negative delta => ground is further => Hole / Step Down / Drop-off
                dist_delta = avg_e - avg_m
                height_delta = dist_delta * math.sin(math.radians(config.SENSOR_TILT_DOWN_DEG + 15.0))
                elevation_delta[col] = height_delta

                if abs(height_delta) >= config.ELEVATION_HAZARD_THRESHOLD_CM:
                    # Determine lateral position
                    if cols == 16:  # Dual mode
                        pos = "left" if col < 5 else ("center" if col < 11 else "right")
                    else:           # Single mode
                        pos = "left" if col < 2 else ("center" if col < 6 else "right")

                    htype = "step_up" if height_delta > 0 else "step_down"
                    hazards.append({
                        'type': htype,
                        'position': pos,
                        'height_cm': abs(height_delta),
                        'column': col
                    })

        return {
            'elevation_delta': elevation_delta,
            'hazards': hazards
        }

    def _acquisition_loop(self):
        """Background thread: reads ToF sensors continuously at ~15 Hz with zero lag."""
        while self._running:
            if not TOF_AVAILABLE or self.sensor_left is None:
                # Simulation fallback for testing without hardware
                time.sleep(1.0 / self.ranging_freq)
                continue

            updated = False

            # 1. Acquire Left sensor independently
            left_grid = self._unpack_distances(self.sensor_left)
            if left_grid is not None:
                self._latest_left = left_grid
                updated = True

            # 2. Acquire Right sensor independently
            if self.is_dual_mode and self.sensor_right is not None:
                right_grid = self._unpack_distances(self.sensor_right)
                if right_grid is not None:
                    self._latest_right = right_grid
                    updated = True

            # 3. Publish freshest stitched matrix immediately whenever either sensor updates
            if updated:
                if self.is_dual_mode:
                    l = np.fliplr(self._latest_left)
                    r = np.fliplr(self._latest_right)
                    stitched = np.hstack((r, l))
                    elev = self._calculate_elevation_profile(stitched)
                    with self._lock:
                        self._depth_matrix = stitched
                        self._cached_elevation = elev
                else:
                    elev = self._calculate_elevation_profile(self._latest_left)
                    with self._lock:
                        self._depth_matrix = self._latest_left
                        self._cached_elevation = elev

            time.sleep(0.002)

    def start(self):
        """Start sensor interfaces and background capture thread."""
        if self._running:
            return
        self._setup_sensors()
        self._running = True
        self._thread = threading.Thread(target=self._acquisition_loop, daemon=True)
        self._thread.start()
        print("[tof] Background ToF acquisition thread started.")

    def stop(self):
        """Stop background acquisition and release I2C sensor handles."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)
        if self.sensor_left is not None:
            try:
                self.sensor_left.stop_ranging()
            except Exception:
                pass
        if self.sensor_right is not None:
            try:
                self.sensor_right.stop_ranging()
            except Exception:
                pass
        print("[tof] Sensors stopped.")

    def get_depth_matrix(self):
        """
        Get the latest depth matrix in cm (non-blocking).

        Returns:
            tuple: (matrix_cm, is_dual)
                - matrix_cm (numpy.ndarray): shape (8, 8) or (8, 16)
                - is_dual (bool): True if dual-sensor 90° FoV
        """
        with self._lock:
            return self._depth_matrix.copy(), self.is_dual_mode

    def get_elevation(self):
        """
        Get the latest floor elevation analysis and hazards (non-blocking).

        Returns:
            dict: {'elevation_delta': array, 'hazards': list}
        """
        with self._lock:
            return self._cached_elevation.copy()

    def get_min_distance(self):
        """Get the closest detected obstacle distance across all zones in cm."""
        with self._lock:
            valid = self._depth_matrix[self._depth_matrix > 5.0]
            if len(valid) > 0:
                return float(np.min(valid))
            return config.MAX_RANGE_CM
