"""
caption.py — Natural-Language Voice Caption Generator for ATLASv1.

Produces contextual, spoken audio descriptions combining YOLO object identification,
fused ToF spatial distances, and floor elevation hazard warnings.

Threshold Tiers:
    - > 1.5m        -> SILENT (Completely ignored)
    - 1.5m - 1.0m   -> Object & distance reporting (Buzzer silent)
    - 1.0m - 0.7m   -> Object & distance reporting (Buzzer low-frequency beep)
    - 0.7m - 0.4m   -> Caution close alert (Buzzer faster beep)
    - < 0.4m        -> Urgent very close alert (Buzzer rapid beep, pre-empts speech)

Responsive Real-Time Cadence:
    - Triggers IMMEDIATELY on initial detection within 1.5m.
    - Triggers IMMEDIATELY when an object escalates to a closer danger tier.
    - Triggers IMMEDIATELY when an obstacle closes distance by >= 15cm.
    - Suppresses repeat alerts only when stationary or moving away.

Run target: Raspberry Pi 5 / Wearable Hardware
"""

import time
from . import config


class CaptionGenerator:
    """
    Generates intelligent spoken guidance from fused vision and depth.
    """

    def __init__(self):
        # Alert tracking
        self._last_caption_key = ""
        self._last_caption_time = 0.0
        self._last_tier_level = 0
        self._last_label = ""
        self._last_dist_cm = 999.0

        # Floor hazard alert tracking
        self.hazard_cooldown = getattr(config, "FLOOR_HAZARD_COOLDOWN_SEC", 10.0)
        self._last_hazard_key = ""
        self._last_hazard_time = 0.0

    def _format_distance(self, distance_cm):
        """Convert cm into a spoken natural-language phrase."""
        if distance_cm < 100:
            return f"{int(round(distance_cm))} centimeters"
        else:
            meters = distance_cm / 100.0
            if abs(meters - round(meters)) < 0.05:
                return f"{int(round(meters))} meters"
            else:
                return f"{meters:.1f} meters"

    def _get_tier_info(self, distance_cm):
        """
        Map distance in cm to tier level, cooldown, and label prefix.
        Returns: (tier_level, cooldown_sec, tier_name)
        """
        max_dist = getattr(config, "CAPTION_MAX_DISTANCE", 150.0)

        if distance_cm > max_dist:
            return 0, 999.0, "far"
        elif distance_cm > getattr(config, "CAPTION_TIER_REPORT", 100.0):
            # 1.5m to 1.0m
            cd = getattr(config, "CAPTION_COOLDOWN_FAR", 3.0)
            return 1, cd, "tier1"
        elif distance_cm > getattr(config, "CAPTION_TIER_MID", 70.0):
            # 1.0m to 0.7m
            cd = getattr(config, "CAPTION_COOLDOWN_MID", 2.0)
            return 2, cd, "tier2"
        elif distance_cm > getattr(config, "CAPTION_TIER_CLOSE", 40.0):
            # 0.7m to 0.4m
            cd = getattr(config, "CAPTION_COOLDOWN_CLOSE", 1.5)
            return 3, cd, "tier3"
        else:
            # < 0.4m (urgent)
            cd = getattr(config, "CAPTION_COOLDOWN_URGENT", 0.8)
            return 4, cd, "tier4"

    def generate(self, fused_detections):
        """
        Generate spoken caption from the closest fused detection.

        Args:
            fused_detections (list of dict): From SpatialFusionEngine.fuse_detections()

        Returns:
            tuple: (caption_text, position) or (None, None) if suppressed or out of range.
                   position is "left", "right", or "center" for spatial audio.
        """
        now = time.time()

        if not fused_detections:
            # Announce "Path is clear" only if transitioning out of an active urgent warning
            if self._last_tier_level >= 3:
                if (now - self._last_caption_time) > 2.5:
                    self._last_caption_key = "path_clear"
                    self._last_tier_level = 0
                    self._last_dist_cm = 999.0
                    self._last_caption_time = now
                    return "Path is clear", "center"
            else:
                self._last_tier_level = 0
            return None, None

        # Prioritize the closest obstacle
        primary = fused_detections[0]
        label = primary['label']
        dist_cm = primary['distance_cm']
        pos = primary['position']

        # RULE 1: Farther than 1.5m -> SILENT (completely ignored)
        max_dist = getattr(config, "CAPTION_MAX_DISTANCE", 150.0)
        if dist_cm > max_dist:
            if self._last_tier_level >= 3 and (now - self._last_caption_time) > 2.5:
                self._last_tier_level = 0
                self._last_caption_time = now
                return "Path is clear", "center"
            self._last_tier_level = 0
            return None, None

        tier_level, cooldown, tier_name = self._get_tier_info(dist_cm)

        # Directional phrase
        if pos == "center":
            pos_phrase = "ahead"
        elif pos == "left":
            pos_phrase = "to your left"
        else:
            pos_phrase = "to your right"

        dist_phrase = self._format_distance(dist_cm)

        # Build natural spoken alert based on tier
        if tier_level == 1:
            caption = f"{label.capitalize()}, {dist_phrase} {pos_phrase}"
        elif tier_level == 2:
            caption = f"{label.capitalize()}, {dist_phrase} {pos_phrase}"
        elif tier_level == 3:
            caption = f"Caution, {label} close, {dist_phrase} {pos_phrase}"
        elif tier_level >= 4:
            caption = f"Caution! {label.capitalize()} very close, {dist_phrase} {pos_phrase}"
        else:
            return None, None

        time_since_last = now - self._last_caption_time
        min_interval = getattr(config, "CAPTION_MIN_INTERVAL", 1.0)

        # Urgent tier (< 40cm) always fires with zero delay
        if tier_level == 4:
            if time_since_last < cooldown and dist_cm >= self._last_dist_cm:
                return None, None
        else:
            # Responsive Cadence Logic:
            # 1. Escalation: closer tier entered -> speak immediately
            is_escalation = (tier_level > self._last_tier_level)

            # 2. Significant approach: closed distance by >= 15 cm -> speak immediately
            is_closing_in = (self._last_dist_cm - dist_cm) >= 15.0

            # 3. First time seeing an object within 1.5m -> speak immediately
            is_initial_entry = (self._last_tier_level == 0)

            # 4. Standard cooldown elapsed
            cooldown_elapsed = (time_since_last >= cooldown)

            # Minimum spacing: allow immediate speech if escalating or approaching rapidly
            if time_since_last < min_interval:
                if not (is_escalation or is_closing_in):
                    return None, None

            if not (is_initial_entry or is_escalation or is_closing_in or cooldown_elapsed):
                return None, None

            # Suppress if stationary or moving away
            if cooldown_elapsed and dist_cm > (self._last_dist_cm + 8.0):
                return None, None

        self._last_caption_key = f"{label}_{pos}_{tier_name}"
        self._last_caption_time = now
        self._last_tier_level = tier_level
        self._last_label = label
        self._last_dist_cm = dist_cm

        return caption, pos

    def generate_hazard_caption(self, elevation_info):
        """
        Generate voice alert for floor elevation hazards.
        Disabled by default via config.ENABLE_FLOOR_HAZARD_VOICE.
        """
        if not getattr(config, "ENABLE_FLOOR_HAZARD_VOICE", False):
            return None, None

        if not elevation_info or not elevation_info.get('hazards'):
            return None, None

        now = time.time()
        if (now - self._last_hazard_time) < self.hazard_cooldown:
            return None, None

        if self._last_tier_level >= 1:
            return None, None

        primary_hazard = elevation_info['hazards'][0]
        htype = primary_hazard['type']
        pos = primary_hazard['position']
        height_cm = primary_hazard.get('height_cm', 0)

        if height_cm < getattr(config, "ELEVATION_HAZARD_THRESHOLD_CM", 6.0):
            return None, None

        if pos == "center":
            pos_phrase = "ahead"
        elif pos == "left":
            pos_phrase = "to your left"
        else:
            pos_phrase = "to your right"

        if htype == "step_down":
            caption = f"Caution, step down {pos_phrase}"
        elif htype == "step_up":
            caption = f"Watch your step, bump {pos_phrase}"
        else:
            caption = f"Uneven ground {pos_phrase}"

        self._last_hazard_key = f"{htype}_{pos}"
        self._last_hazard_time = now
        return caption, pos
