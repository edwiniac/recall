"""
Resource Governor — intelligent, hardware-respectful background indexing.
Yields to CPU load, thermal limits, battery level, and user activity.
"""

from __future__ import annotations

import os
import time
from typing import Optional, TYPE_CHECKING

import psutil

if TYPE_CHECKING:
    from recall.core.config import RecallConfig


class ResourceGovernor:
    """
    Adaptive resource manager for background indexing.

    Checks before every batch:
    - CPU load (yield if system > threshold)
    - CPU temperature (pause if > 70°C)
    - Battery (pause if < 20% and unplugged)
    - Idle detection (ramp up when user is AFK)
    - Time of day (dream mode window)
    """

    def __init__(self, config: RecallConfig):
        self.config = config
        self._last_check = 0.0
        self._check_interval = 1.0  # Don't poll sensors too frequently
        self._batch_size = config.indexer_batch_size
        self._paused = False
        self._pause_reason: Optional[str] = None
        self._total_pause_time = 0.0
        self._pause_start = 0.0

    @property
    def batch_size(self) -> int:
        return self._batch_size

    def should_index(self) -> bool:
        """
        Check all constraints. Returns True if indexing is allowed.
        Also updates internal state for adaptive throttling.
        """
        now = time.time()
        if now - self._last_check < self._check_interval:
            return not self._paused
        self._last_check = now

        # 1. CPU check
        cpu_percent = psutil.cpu_percent(interval=0.1)
        if cpu_percent > self.config.max_cpu_percent * 2:
            self._pause("high CPU", cpu_percent)
            self._throttle_down()
            return False

        # 2. Temperature check (Linux-only for now)
        temp = self._get_cpu_temp()
        if temp is not None and temp > self.config.max_temp_celsius:
            self._pause("thermal", temp)
            return False

        # 3. Battery check
        battery = psutil.sensors_battery()
        if battery and not battery.power_plugged and battery.percent < self.config.battery_pause_threshold * 100:
            self._pause("low battery", battery.percent)
            return False

        # 4. Adaptive throttling
        if cpu_percent > 50:
            self._throttle_down()
        elif cpu_percent < 20:
            self._throttle_up()

        # 5. Idle detection — ramp up
        if self.config.idle_detection_enabled and self._is_idle():
            self._batch_size = min(self._batch_size * 2, self.config.indexer_batch_size * 4)

        self._resume()
        return True

    def _pause(self, reason: str, value: float):
        if not self._paused:
            self._paused = True
            self._pause_reason = f"{reason} ({value:.1f})"
            self._pause_start = time.time()

    def _resume(self):
        if self._paused:
            self._total_pause_time += time.time() - self._pause_start
            self._paused = False
            self._pause_reason = None

    def _throttle_down(self):
        self._batch_size = max(1, self._batch_size // 2)

    def _throttle_up(self):
        self._batch_size = min(
            self._batch_size + 1,
            self.config.indexer_batch_size,
        )

    def _is_idle(self) -> bool:
        """Detect user idle via wtmp / last input time. Platform-specific."""
        try:
            # Linux: check idle time via /dev/input or X11
            idle_time = self._get_idle_seconds()
            return idle_time > self.config.idle_detection_seconds
        except Exception:
            return False

    def _get_idle_seconds(self) -> float:
        """Get user idle time in seconds. Linux/X11."""
        try:
            import subprocess
            result = subprocess.run(
                ["xprintidle"],
                capture_output=True,
                text=True,
                timeout=1,
            )
            return int(result.stdout.strip()) / 1000.0
        except Exception:
            return 0.0

    def _get_cpu_temp(self) -> Optional[float]:
        """Get CPU temperature on Linux. Returns None if sensors unavailable."""
        try:
            temps = psutil.sensors_temperatures()
            if not temps:
                return None

            # Prefer coretemp (Intel) or k10temp (AMD)
            for preferred in ("coretemp", "k10temp"):
                if preferred in temps:
                    for entry in temps[preferred]:
                        if entry.current > 0 and entry.current < 200:
                            return entry.current

            # Fallback: first valid sensor
            for name, entries in temps.items():
                for entry in entries:
                    if entry.current > 0 and entry.current < 200:
                        return entry.current
        except Exception:
            pass

        # Fallback: /sys/class/thermal (Raspberry Pi, etc.)
        try:
            paths = [
                "/sys/class/thermal/thermal_zone0/temp",
                "/sys/class/hwmon/hwmon0/temp1_input",
            ]
            for p in paths:
                if os.path.exists(p):
                    with open(p) as f:
                        temp_raw = int(f.read().strip())
                        # Some sensors report in millidegrees
                        if temp_raw > 1000:
                            temp_raw = temp_raw / 1000.0
                        if 0 < temp_raw < 200:
                            return temp_raw
        except Exception:
            pass

        return None

    def is_dream_time(self) -> bool:
        """Check if we're in the dream mode window."""
        if not self.config.dream_mode_enabled:
            return False
        hour = time.localtime().tm_hour
        return self.config.dream_start_hour <= hour < self.config.dream_end_hour

    @property
    def status(self) -> dict:
        return {
            "paused": self._paused,
            "pause_reason": self._pause_reason,
            "batch_size": self._batch_size,
            "total_pause_time_seconds": round(self._total_pause_time, 1),
            "is_dream_time": self.is_dream_time(),
            "is_idle": self._is_idle() if self.config.idle_detection_enabled else False,
        }
