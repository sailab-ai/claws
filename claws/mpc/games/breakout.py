"""Breakout parts: reward and survival, with an aiming controller.

RAM: 99 ball x, 101 ball y (0 while the ball is hidden, i.e. a serve is needed), 72 paddle left edge (55..191),
57 lives. FIRE launches the ball.
progress() (unused by default, w_progress = 0) is 160 - |ball x - paddle centre| while the ball is in play and 0 while
it is hidden. candidates(): the paddle moves toward the ball for k frames, and FIRE while the ball is hidden.
"""
CONFIG = dict(w_reward=1, w_progress=0, w_life=200, w_terminal=200,
              controller=True, horizon=64, max_horizon=128, trust=64, random=0, mutants=0)
NOOP, FIRE, RIGHT, LEFT = 0, 1, 3, 4
PADDLE_CENTRE = 4


def _gap(ram):
    return int(ram[99]) - int(ram[72]) - PADDLE_CENTRE


def progress(ram):
    return 0 if int(ram[101]) == 0 else 160 - abs(_gap(ram))


def lives(ram):
    return int(ram[57])


def candidates(ram, actions, horizon, rng):
    gap = _gap(ram)
    move = RIGHT if gap > 0 else LEFT if gap < 0 else NOOP
    out = []
    if move != NOOP:
        for n in sorted({min(horizon, max(1, k)) for k in (abs(gap) // 2, abs(gap), 2 * abs(gap))}):
            out.append((move,) * n + (NOOP,) * (horizon - n))
    if int(ram[101]) == 0:
        out.append((FIRE,) + (NOOP,) * (horizon - 1))
        out.append((FIRE,) + (move,) * (horizon - 1))
    return out


# Closed-loop controller. Stateless: the
# action depends only on the newest RAM (and the one before it for the ball velocity). The ball is aimed at its
# predicted intercept with the paddle (linear extrapolation, reflected at the side walls) plus an aim offset that
# cycles with RAM 90, a frame counter (+1 per frame): 2, 0, 4, 0 px right of the paddle centre, 64 frames each.
# A fixed aim returns the ball along one path and the planner stalls; the cycle keeps the bounce angle changing.
WALL_LEFT, WALL_RIGHT, PADDLE_Y = 55, 201, 177
AIM, AIM_SHIFT, DEADBAND = (2, 0, 4, 0), 6, 5


class _Controller:
    def __init__(self, actions):
        pass

    def act(self, history):
        ram = history[-1]
        y = int(ram[101])
        if y == 0:
            return FIRE
        x = int(ram[99])
        target = x
        if len(history) > 1 and y < PADDLE_Y:
            prev = history[-2]
            vx, vy = x - int(prev[99]), y - int(prev[101])
            if vy > 0:
                target = x + vx * (PADDLE_Y - y) // vy
                span = 2 * (WALL_RIGHT - WALL_LEFT)
                p = (target - WALL_LEFT) % span
                target = WALL_LEFT + (p if p <= WALL_RIGHT - WALL_LEFT else span - p)
        gap = target - int(ram[72]) - PADDLE_CENTRE - AIM[(int(ram[90]) >> AIM_SHIFT) % len(AIM)]
        return RIGHT if gap > DEADBAND else LEFT if gap < -DEADBAND else NOOP


def controller(actions):
    return _Controller(actions)
