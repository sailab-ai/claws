"""Pong parts: reward only, with a ball-tracking controller. Pong has no lives."""
CONFIG = dict(controller=True, horizon=64, max_horizon=128, trust=64, random=0, mutants=0)


# RAM: 51 player paddle y (action 3 up = smaller, 4 down), 54 ball y.
UP, DOWN, NOOP = 3, 4, 0


class _Controller:
    """Move the paddle y toward the ball y (deadband 3)."""

    def __init__(self, actions):
        pass

    def act(self, history):
        ram = history[-1]
        diff = int(ram[54]) - int(ram[51])
        return DOWN if diff > 3 else UP if diff < -3 else NOOP


def controller(actions):
    return _Controller(actions)
