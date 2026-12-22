"""Asterix parts: reward and survival, with an intercept controller.

No RAM byte equals ALE lives(), so the planner uses ALE's own lives after each act.
"""
CONFIG = dict(controller=True, horizon=128, max_horizon=256, trust=128, random=0, mutants=0)


# RAM read by the controller:
#   RAM[39] player lane (0 top .. 7 bottom); UP/DOWN change it by -1/+1 only when RAM[7] & 3 == 0.
#   RAM[41] player x; RIGHT/LEFT move it by +2/-2 per frame (walls at about 0 and 128).
#   RAM[42+i] object x in lane i; even lanes move right, odd lanes left, by RAM[54]-stage speed per frame
#   (1 for stages 0-3, 2 for 4-15, 3 from 16); x wraps between 5 and 143.
#   RAM[29+i] & 1 == 0: collectible;
#   == 1: hostile (contact kills). Contact is |object x - player x| <= 7 in the
#   player's lane. RAM[73+i] is set to 1 at a contact and stays set until the object wraps, so latched lanes give
#   nothing more.
UP, RIGHT, LEFT, DOWN, NOOP = 2, 3, 4, 5, 0
ACTION_OF = {(0, 0): 0, (0, -1): 2, (1, 0): 3, (-1, 0): 4, (0, 1): 5, (1, -1): 6, (-1, -1): 7, (1, 1): 8,
             (-1, 1): 9}


def _at(x, direction, speed, t):
    """Object x after t frames on the wrap ring 5..143."""
    return 5 + (x + direction * speed * t - 5) % 139


class _Controller:
    """Chase the collectible lane whose object the player reaches first: vertical moves on RAM[7] & 3 == 0, horizontal
    moves toward the object's predicted x at the intercept time. Stateless (a function of the current RAM)."""

    def __init__(self, actions):
        pass

    def act(self, history):
        r = history[-1].tolist()
        lane, px, phase = r[39], r[41], r[7] & 3
        stage = r[54]
        speed = 1 if stage < 4 else 2 if stage < 16 else 3
        best = None
        for j in range(8):
            if r[29 + j] & 1 or r[73 + j]:
                continue
            x = r[42 + j]
            direction = 1 if j % 2 == 0 else -1
            wait = 0 if j == lane else ((-phase) & 3) + 4 * (abs(j - lane) - 1)
            t = wait
            for _ in range(3):  # the player must be at the object's x at the time t
                t = wait + (abs(_at(x, direction, speed, t) - px) + 1) // 2
            if best is None or t < best[0]:
                best = (t, j, x, direction)
        if best is None:
            return NOOP
        t, j, x, direction = best
        aim = _at(x, direction, speed, t)
        h = (aim > px) - (aim < px) if abs(aim - px) > 2 else 0
        v = (j > lane) - (j < lane) if j != lane and phase == 0 else 0
        return ACTION_OF[(h, v)]


def controller(actions):
    return _Controller(actions)
