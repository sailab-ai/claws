"""Kung-Fu Master parts: an objective and a walk / strike / escape controller (floors <= 2 in scope).

candidates(): FIRE/move pulse groups in both orders and, when the player is grabbed at the root, the two escape
alternations. credit(): the score, health, boss, grab and approach terms of _base(), plus 64 * _progress(): the scroll
anchor's step toward the floor's boss or, when the scroll is fixed, the player's x toward the floor end.

RAM: 6 scroll segment on the floor (odd floors 0->12 walking left, even floors 12->0; 255 = wrapped), 24-26 score,
29 lives - 1 (255 = game over), 31 floor (1-based), 34 stairs/entry, 54 enemy slot (0x40 = empty), 61 bit 7 grabbed,
69 grab position, 70 scroll anchor (cyclic), 72 enemy x, 74 player x, 75 player HP, 76 boss HP.
"""
import numpy as np

CONFIG = dict(horizon=32, skip=1, random=0, tail=False, w_reward=1, w_progress=0, w_life=0,
              w_terminal=1_004_096, controller=True, mutants=2, explore_every=8, max_horizon=64)
PULSE = {11: 3, 12: 4, 13: 5, 14: 3, 15: 4, 16: 8, 17: 9}
BLOCK = 8


def candidates(ram, actions, horizon, rng):
    out = []
    for fire, move in PULSE.items():
        for first, second in ((fire, move), (move, fire)):
            cycle = (first,) * BLOCK + (second,) * BLOCK
            out.append(tuple(cycle[i % len(cycle)] for i in range(horizon)))
    if int(ram[61]) & 0x80:
        for first, second in ((3, 4), (4, 3)):
            out.append(tuple(second if i & 1 else first for i in range(horizon)))
    return out


def _bcd(v):
    return 10 * (v >> 4) + (v & 15)


def _score(r):
    return 10000 * _bcd(r[24]) + 100 * _bcd(r[25]) + _bcd(r[26])


def _base(b, action, a, reward):
    """Hand-set weights on the score, health, boss, grab and approach terms."""
    value = 32 * reward + 8 * (_score(a) - _score(b))
    value += 256 * max(0, b[76] - a[76])
    value -= 192 * max(0, b[75] - a[75])
    if b[61] & 0x80:
        escape = a[69] - b[69]
        if escape > 0:
            value += 256 * escape
        if not a[61] & 0x80:
            value += 4096
    if b[54] != 0x40 and a[54] == 0x40:
        value += 512
    old, new = abs(b[74] - b[72]), abs(a[74] - a[72])
    if b[54] != 0x40 or a[54] != 0x40:
        value += 4 * (old - new)
        if action == 1 or 10 <= action < 18:
            value += 8
    elif b[72] != b[74] and action in (3, 8, 11, 14, 16):
        value += 2
    if a[31] > b[31]:
        value += 20000 * (a[31] - b[31])
    elif b[31] == 5 and a[31] == 1:
        value += 100000
    if not b[61] & 0x80 and a[61] & 0x80:
        value -= 1024
    return value


def _scroll(b, a):
    """Scroll anchor step toward the floor's boss, 4 px at most, in the scroll direction."""
    if b[34] or a[34] or b[31] != a[31]:
        return 0
    step = (a[70] - b[70] + 80) % 160 - 80
    if abs(step) > 4:
        return 0
    return step if b[31] & 1 else -step


def _progress(b, a):
    """The scroll step, or the player's x toward the floor end while the scroll is fixed."""
    step = _scroll(b, a)
    if step or b[34] or a[34] or b[31] != a[31] or a[70] != b[70]:
        return step
    move = a[74] - b[74]
    if abs(move) > 4:
        return 0
    return -move if b[31] & 1 else move


def credit(prev, ram, reward, action):
    b = np.asarray(prev).tolist()  # Python ints: same values as int64 arithmetic, much faster scalar access
    a = np.asarray(ram).tolist()
    scored = a
    if b[54] == 0x40:  # no reward and no score change for frames that start with an empty slot
        reward = 0
        scored = a[:24] + b[24:27] + a[27:]
    return _base(b, action, scored, reward) + 64 * _progress(b, a)


def lives(ram):
    return 0 if int(ram[29]) == 255 else int(ram[29]) + 1


def progress(ram):
    floor = max(1, int(ram[31]))
    part = _segment(ram)
    if part >= 12:
        x = int(ram[74])
        part += (-x if floor & 1 else x) / 256
    return 13 * (floor - 1) + part


def _segment(ram):
    seg = int(ram[6])
    if int(ram[31]) & 1:
        return min(seg, 13)
    return 13 if seg == 255 else 12 - min(seg, 12)


def stage(ram):
    return int(ram[31])


# Closed-loop controller. Stateless: the
# action is a function of the newest RAM frame only. Grabbed (RAM 61 bit 7): alternate RIGHT / LEFT every frame,
# RAM 0 (frame clock) gives the parity. Enemy in the slot (RAM 54 != 0x40) within REACH px of the player (RAM 74,
# enemy x RAM 72): RIGHTFIRE / LEFTFIRE toward it for PULSE_FIRE of every PULSE_PERIOD frames (fire is edge-latched,
# RAM 77), walking the rest. Otherwise walk toward the floor end: LEFT on odd floors, RIGHT on even floors.
RIGHT, LEFT, RIGHTFIRE, LEFTFIRE = 3, 4, 11, 12
REACH, PULSE_FIRE, PULSE_PERIOD = 20, 4, 6


class _Controller:
    """RAM-only policy: stateless, so deep-copyable and deterministic; act() reads a few scalars."""

    def __init__(self, actions):
        pass

    def act(self, history):
        ram = history[-1]
        walk = LEFT if int(ram[31]) & 1 else RIGHT
        if int(ram[61]) & 0x80:
            return RIGHT if int(ram[0]) & 1 else LEFT
        if int(ram[54]) != 0x40:
            d = int(ram[72]) - int(ram[74])
            if -REACH <= d <= REACH:
                if int(ram[0]) % PULSE_PERIOD < PULSE_FIRE:
                    return RIGHTFIRE if d > 0 else LEFTFIRE
        return walk


def controller(actions):
    return _Controller(actions)
