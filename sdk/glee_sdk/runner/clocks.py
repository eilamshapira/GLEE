"""Simulation and wall-clock time sources for ``glee_sdk`` runners."""

from __future__ import annotations

import threading
import time
from abc import ABC, abstractmethod


class Clock(ABC):
    """Abstract millisecond clock driving event timestamps in game episodes."""

    @abstractmethod
    def now_ms(self) -> int:
        """Return elapsed game time in milliseconds."""

    @abstractmethod
    def advance_by(self, delta_ms: int) -> int:
        """Advance clock by ``delta_ms`` (no-op on wall clocks; sleeps if positive)."""

    @abstractmethod
    def advance_to(self, target_ms: int) -> int:
        """Advance clock monotonically to at least ``target_ms``."""


class VirtualClock(Clock):
    """Deterministic logical clock for fast, seed-reproducible simulations."""

    def __init__(self, start_ms: int = 0, default_step_ms: int = 50):
        self._now = int(start_ms)
        self.default_step_ms = int(default_step_ms)
        self._lock = threading.Lock()

    def now_ms(self) -> int:
        with self._lock:
            return self._now

    def advance_by(self, delta_ms: int) -> int:
        with self._lock:
            if delta_ms > 0:
                self._now += int(delta_ms)
            return self._now

    def advance_to(self, target_ms: int) -> int:
        with self._lock:
            if target_ms > self._now:
                self._now = int(target_ms)
            return self._now


class WallClock(Clock):
    """Monotonic real-time clock measuring elapsed wall time in milliseconds."""

    def __init__(self) -> None:
        self._origin = time.monotonic()

    def reset(self) -> None:
        self._origin = time.monotonic()

    def now_ms(self) -> int:
        return int((time.monotonic() - self._origin) * 1000)

    def advance_by(self, delta_ms: int) -> int:
        if delta_ms > 0:
            time.sleep(delta_ms / 1000.0)
        return self.now_ms()

    def advance_to(self, target_ms: int) -> int:
        rem = target_ms - self.now_ms()
        if rem > 0:
            time.sleep(rem / 1000.0)
        return self.now_ms()
