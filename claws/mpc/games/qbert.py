"""Q*bert parts: beam search over the four hops with an objective.

credit() per frame: 1000 * score delta + 80 * goal (cube rank) delta + 6 * cube changes + 20 * decrease of the distance
to the nearest unfinished cube + 1,000,000 * level advance + 5000 * RAM80 increase - 250 * Coily danger delta
- 50,000 at a fall start (RAM59 -> 255) - 50,000 at RAM8 -> 254 - 500 per respawn or enemy-death timer increase.
candidates(): NOOP while a fall, respawn, pause or enemy-death timer is active; otherwise the legal directions and NOOP.

RAM: 99 level (stage), 21 cube colour bytes CUBES, 89-91 BCD score, 35 / 67 player x / y, 39 / 69 Coily row / x,
59 fall state, 80-82 / 88 / 101 timers and gates. The target colours of each level are read at run time from the
ROM installed with ale-py.
"""
from pathlib import Path

import ale_py.roms

CONFIG = dict(horizon=32, skip=1, commit=8, beam_width=8, random=0, tail=False, shuffle_head=4,
              action_order=(2, 3, 4, 5, 0, 1, 10, 11, 12, 13, 14, 15, 16, 17, 6, 7, 8, 9),
              w_reward=1, w_progress=0, w_life=20000, w_terminal=1_010_000)

CUBES = (21, 52, 54, 83, 85, 87, 98, 100, 102, 104, 1, 3, 5, 7, 9, 32, 34, 36, 38, 40, 42)
NOOP = 0
LEVEL = 99
PLAYER_X, PLAYER_Y = 35, 67
COILY_ROW, COILY_X = 39, 69
FALL = 59
_rom = Path(ale_py.roms.get_rom_path("qbert")).read_bytes()
TARGET = tuple(_rom[3620:3640])
INTERMEDIATE = tuple(_rom[3644:3664])
del _rom
ROW_Y = (25, 53, 81, 109, 137, 165)
ROW_START = (0, 1, 3, 6, 10, 15)
ROW_LENGTH = (1, 2, 3, 4, 5, 6)


def _rank(color, level):
    if color == TARGET[level]:
        return 2
    if level // 4 in (1, 3, 4) and color == INTERMEDIATE[level]:
        return 1
    return 0


def _goal(ram):
    level = min(19, int(ram[LEVEL]))
    return sum(_rank(int(ram[address]), level) for address in CUBES)


def progress(ram):
    return 42 * min(19, int(ram[LEVEL])) + _goal(ram)


def stage(ram):
    return int(ram[LEVEL])


def _score(ram):
    return sum((10 * (int(ram[address]) >> 4) + (int(ram[address]) & 15)) * 100 ** power
               for power, address in enumerate((91, 90, 89)))


def _row_col(ram):
    y = int(ram[PLAYER_Y])
    row = min(range(len(ROW_Y)), key=lambda i: abs(y - ROW_Y[i]))
    column = (int(ram[PLAYER_X]) - (5 - row) + 1) // 2
    return row, max(0, min(ROW_LENGTH[row] - 1, column))


def _goal_distance(ram):
    row, column = _row_col(ram)
    level = min(19, int(ram[LEVEL]))
    distances = []
    for index, address in enumerate(CUBES):
        if _rank(int(ram[address]), level) >= 2:
            continue
        goal_row = max(r for r in range(len(ROW_START)) if ROW_START[r] <= index)
        distances.append(abs(row - goal_row) + abs(column - (index - ROW_START[goal_row])))
    return min(distances, default=0)


def _danger(ram):
    coily_row = int(ram[COILY_ROW])
    if coily_row == 255 or not 0 <= coily_row < len(ROW_LENGTH):
        return 0
    row, column = _row_col(ram)
    if coily_row != row:
        return 0
    coily_column = (int(ram[COILY_X]) - (5 - coily_row) + 1) // 2
    if not 0 <= coily_column < ROW_LENGTH[coily_row]:
        return 0
    return max(0, 3 - abs(column - coily_column))


def _level_advance(before, after):
    if after == before:
        return 0
    if after > before:
        return after - before
    return 1 if before >= 19 and after == 16 else 0


def credit(prev, ram, reward, action):
    """The objective for one frame (reward is not used: the score delta is)."""
    value = 1000 * (_score(ram) - _score(prev))
    value += 80 * (_goal(ram) - _goal(prev))
    value += 6 * sum(int(prev[c]) != int(ram[c]) for c in CUBES)
    value += 20 * (_goal_distance(prev) - _goal_distance(ram))
    value += 1_000_000 * _level_advance(int(prev[LEVEL]), int(ram[LEVEL]))
    value += 5_000 * max(0, int(ram[80]) - int(prev[80]))
    value -= 250 * (_danger(ram) - _danger(prev))
    if int(ram[FALL]) == 255 and int(prev[FALL]) != 255:
        value -= 50_000
    if int(ram[8]) == 254 and int(prev[8]) != 254:
        value -= 50_000
    value -= 500 * (int(ram[81]) > int(prev[81])) + 500 * (int(ram[88]) > int(prev[88]))
    return value


def _legal_movement(ram):
    row, column = _row_col(ram)
    legal = []
    if row > 0 and column < ROW_LENGTH[row - 1]:
        legal.append(2)
    if row < 5 and column + 1 < ROW_LENGTH[row + 1]:
        legal.append(3)
    if row > 0 and column > 0:
        legal.append(4)
    if row < 5 and column < ROW_LENGTH[row + 1]:
        legal.append(5)
    return legal


def candidates(ram, actions, horizon, rng):
    """One-step candidates (the beam calls this with horizon 1)."""
    if horizon != 1:
        return []
    if any(int(ram[a]) for a in (FALL, 81, 88, 101, 80, 55, 82, 0)):
        return [(NOOP,)]
    return [(a,) for a in (*_legal_movement(ram), NOOP)]
