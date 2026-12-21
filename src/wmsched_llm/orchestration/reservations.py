"""Thread-safe atomic reservation accounting."""

from contextlib import contextmanager
import threading


class ReservationManager:
    def __init__(self, capacities: dict[str, int]):
        if any(value <= 0 for value in capacities.values()):
            raise ValueError("Reservation capacities must be positive")
        self.capacities = dict(capacities)
        self._counts = {key: 0 for key in capacities}
        self._lock = threading.Lock()

    def acquire(self, key: str) -> None:
        with self._lock:
            if key not in self.capacities:
                raise KeyError(key)
            if self._counts[key] >= self.capacities[key]:
                raise RuntimeError(f"No capacity available for {key}")
            self._counts[key] += 1

    def release(self, key: str) -> None:
        with self._lock:
            if self._counts.get(key, 0) <= 0:
                raise RuntimeError(f"Reservation underflow for {key}")
            self._counts[key] -= 1

    def in_use(self, key: str) -> int:
        with self._lock:
            return self._counts.get(key, 0)

    @contextmanager
    def reserve(self, key: str):
        self.acquire(key)
        try:
            yield
        finally:
            self.release(key)
