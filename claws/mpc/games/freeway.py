"""Freeway parts: chicken height as progress, with a collision-projection controller.

RAM 14 = chicken y, 6..177, +1 = up. One crossing wraps 177 -> 6 and scores 1 point. progress = RAM 14 per frame
and the reward weight is 172, so the wrap is compensated exactly. No lives; the time limit is a game over.
"""
CONFIG = dict(w_reward=172, w_progress=1, w_life=0, w_terminal=0,
              controller=True, horizon=64, max_horizon=64, trust=64, random=0, mutants=0)


def progress(ram):
    return int(ram[14])


class _Controller:
    """The collision-projection policy of freeway_controller.py; its dense actions NOOP, UP, DOWN are the minimal set."""

    def __init__(self, actions):
        from .freeway_controller import FreewayRAMReactivePolicy
        self.policy = FreewayRAMReactivePolicy()
        self.actions = tuple(actions)

    def act(self, history):
        return self.actions[self.policy.action(history)]


def controller(actions):
    return _Controller(actions)
