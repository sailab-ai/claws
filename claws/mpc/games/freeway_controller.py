"""RAM-only reactive policy for Atari Freeway.

It reads object coordinates from RAM, estimates each
car's velocity from a short RAM history, and moves up only when the projected
path through the next lane is clear.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


NOOP = 0
UP = 1
DOWN = 2

CHICKEN_Y_BYTE = 14
CAR_X_BYTES = tuple(range(117, 107, -1))
CAR_X_MODULUS = 160
CHICKEN_SCREEN_X = 44
CHICKEN_WIDTH = 6
CHICKEN_HEIGHT = 8
FIRST_CAR_SCREEN_Y = 27
CAR_LANE_SPACING = 16
CAR_WIDTH = 8
CAR_HEIGHT = 10


def signed_ring_delta(new: np.ndarray, old: np.ndarray, modulus: int = CAR_X_MODULUS) -> np.ndarray:
    """Return shortest signed displacement on a modular coordinate ring."""
    half = modulus / 2.0
    return (new.astype(np.float64) - old.astype(np.float64) + half) % modulus - half


def car_velocities(ram_history: Iterable[np.ndarray]) -> np.ndarray:
    """Estimate ten per-frame car velocities, ordered top-to-bottom."""
    frames = np.asarray(list(ram_history), dtype=np.uint8)
    if frames.ndim != 2 or frames.shape[1] != 128:
        raise ValueError("RAM history must have shape [time, 128]")
    if len(frames) < 2:
        return np.zeros(10, dtype=np.float64)
    positions = frames[:, CAR_X_BYTES]
    deltas = signed_ring_delta(positions[1:], positions[:-1])
    return deltas.sum(axis=0) / (len(frames) - 1)


def rectangles_overlap(
    left_x: float,
    left_y: float,
    left_w: float,
    left_h: float,
    right_x: float,
    right_y: float,
    right_w: float,
    right_h: float,
) -> bool:
    return (
        left_x < right_x + right_w
        and left_x + left_w > right_x
        and left_y < right_y + right_h
        and left_y + left_h > right_y
    )


@dataclass(frozen=True)
class FreewayRAMReactivePolicy:
    """Short-horizon collision-avoidance controller using only Atari RAM."""

    lookahead_frames: int = 20
    chicken_speed: float = 1.0
    horizontal_margin: float = 2.0
    warmup_frames: int = 8
    gate_distance: float = 2.0

    def __post_init__(self) -> None:
        if self.lookahead_frames < 1:
            raise ValueError("lookahead_frames must be positive")
        if not 0.0 < self.chicken_speed <= 1.0:
            raise ValueError("chicken_speed must be in (0, 1]")
        if self.horizontal_margin < 0.0:
            raise ValueError("horizontal_margin must be non-negative")
        if self.warmup_frames < 2:
            raise ValueError("warmup_frames must be at least two")
        if self.gate_distance < 0.0:
            raise ValueError("gate_distance must be non-negative")

    def action(self, ram_history: Iterable[np.ndarray]) -> int:
        frames = np.asarray(list(ram_history), dtype=np.uint8)
        if frames.ndim != 2 or frames.shape[1] != 128:
            raise ValueError("RAM history must have shape [time, 128]")
        if len(frames) < self.warmup_frames:
            return NOOP

        latest = frames[-1]
        chicken_y = float(latest[CHICKEN_Y_BYTE])
        chicken_screen_y = 193.0 - chicken_y
        velocities = car_velocities(frames[-self.warmup_frames :])
        car_positions = latest[list(CAR_X_BYTES)].astype(np.float64)

        lane_ys = np.asarray(
            [FIRST_CAR_SCREEN_Y + CAR_LANE_SPACING * lane for lane in range(10)],
            dtype=np.float64,
        )
        # Select the closest lane above the chicken.  Far from its entrance we
        # move freely; collision prediction is used only at the stop line.  We
        # deliberately ignore overlap with the lane below: adjacent lane boxes
        # overlap by two pixels at a stop line, but that must not disable the
        # gate for the lane the chicken is about to enter.
        lanes_above = np.flatnonzero(lane_ys + CAR_HEIGHT <= chicken_screen_y)
        if not len(lanes_above):
            return UP
        lane = int(lanes_above[-1])
        car_y = float(lane_ys[lane])
        distance_to_gate = chicken_screen_y - (car_y + CAR_HEIGHT)
        if distance_to_gate > self.gate_distance:
            return UP

        position = car_positions[lane]
        velocity = velocities[lane]
        for future in range(1, self.lookahead_frames + 1):
            projected_chicken_y = chicken_screen_y - self.chicken_speed * future
            if not (
                projected_chicken_y < car_y + CAR_HEIGHT
                and projected_chicken_y + CHICKEN_HEIGHT > car_y
            ):
                continue
            projected_raw_x = (position + velocity * future) % CAR_X_MODULUS
            projected_car_x = projected_raw_x - 3.0
            if rectangles_overlap(
                CHICKEN_SCREEN_X - self.horizontal_margin,
                projected_chicken_y,
                CHICKEN_WIDTH + 2.0 * self.horizontal_margin,
                CHICKEN_HEIGHT,
                projected_car_x,
                car_y,
                CAR_WIDTH,
                CAR_HEIGHT,
            ):
                return NOOP
        return UP
