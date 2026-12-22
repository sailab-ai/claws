"""Alien parts: reward and survival, with a maze-route controller (alien_controller.py).

RAM 64 = lives (0-3). Each candidate holds an action for 8 frames, then the controller plays on.
"""
from .alien_controller import _Controller

CONFIG = dict(controller=True, horizon=128, max_horizon=256, trust=128, random=4, mutants=4)


def lives(ram):
    return int(ram[64])


def controller(actions):
    return _Controller(actions)
