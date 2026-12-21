"""One monotonic deadline shared by all work in a clean run."""
from __future__ import annotations

import time
from dataclasses import dataclass


RUN_TIMEOUT_REASON = "Total clean run time budget exhausted"


class RunTimeout(TimeoutError):
    def __init__(self):
        super().__init__(RUN_TIMEOUT_REASON)


@dataclass(frozen=True)
class RunDeadline:
    started: float
    timeout_seconds: int
    reserve_seconds: int = 0

    @property
    def development(self) -> RunDeadline:
        return RunDeadline(self.started, self.timeout_seconds - self.reserve_seconds) if self.reserve_seconds else self

    @property
    def expires_at(self) -> float:
        return self.started + self.timeout_seconds

    def remaining(self) -> float:
        return max(0.0, self.expires_at - time.monotonic())

    @property
    def expired(self) -> bool:
        return self.remaining() <= 0

    def check(self) -> float:
        """Return the remaining seconds without rounding a short wait up."""
        seconds = self.remaining()
        if not seconds:
            raise RunTimeout()
        return seconds
