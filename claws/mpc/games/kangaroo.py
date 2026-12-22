"""Kangaroo parts: climb toward the child while the search avoids deaths.

RAM45 == 255 marks game over; otherwise its low three bits count spare lives.
RAM36 is the cycling layout, RAM38 the capped, monotonic difficulty group.
"""
from .kangaroo_controller import Controller, PATHS

CONFIG = dict(controller=True, horizon=128, max_horizon=128, trust=128,
              commit=8, random=0, mutants=0, w_progress=5)


def lives(ram):
    value = int(ram[45])
    return 0 if value == 255 else (value & 7) + 1


def stage(ram):
    return 3 * int(ram[38]) + int(ram[36])


def progress(ram):
    """Negative remaining route length; continuous at the level-0 ladders."""
    x, y, layout, baby = int(ram[17]), int(ram[16]), int(ram[36]), int(ram[83])
    if layout == 0:
        if y > 12:
            remaining = abs(x - 117) + 3 * (y - 12) + 112 + 18 + 112 + 18 + abs(117 - baby)
        elif y > 6:
            remaining = abs(x - 5) + 3 * (y - 6) + 112 + 18 + abs(117 - baby)
        elif y > 0:
            remaining = abs(x - 117) + 3 * y + abs(117 - baby)
        else:
            remaining = abs(x - baby)
        return -remaining
    route = [(tx, ty) for tx, ty in PATHS.get(layout, PATHS[2]) if ty < y] + [(baby, 0)]
    remaining = 0
    for tx, ty in route:
        remaining += abs(tx - x) + 3 * max(0, y - ty)
        x, y = tx, ty
    return -remaining


def level_up(prev, ram):
    return stage(ram) > stage(prev)


def credit(prev, ram, reward, action):
    return reward + (5000 if level_up(prev, ram) else 0)


def controller(actions):
    return Controller(actions)
