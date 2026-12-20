"""Fixed-timestep accumulator implementing Glenn Fiedler's 'Fix Your Timestep!'."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class FixedTimestep:
    """Decouples deterministic simulation ticks from variable rendering frame rates."""

    step_seconds: float
    max_frame_seconds: float = 0.25
    accumulator: float = 0.0
    total_steps: int = 0

    def advance(self, frame_seconds: float) -> int:
        """Accumulate elapsed frame time (clamped to avoid spiral of death) and return due tick count."""
        if frame_seconds < 0.0:
            frame_seconds = 0.0
        clamped = min(frame_seconds, self.max_frame_seconds)
        self.accumulator += clamped

        steps = 0
        while self.accumulator >= self.step_seconds:
            self.accumulator -= self.step_seconds
            self.total_steps += 1
            steps += 1
        return steps

    @property
    def alpha(self) -> float:
        """Interpolation fraction in [0, 1) between previous and current simulation states."""
        if self.step_seconds <= 0.0:
            return 0.0
        return self.accumulator / self.step_seconds

    def reset(self) -> None:
        """Clear accumulated fractional time without resetting configuration."""
        self.accumulator = 0.0
