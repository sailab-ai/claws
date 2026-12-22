"""Krull parts: reward and survival.

The terminal combination is RAM31 == 0, RAM34 == 3 and RAM0 == 128.
RAM4 is the round; RAM34 is the cycling scene (0 castle, 3 riding, 2 web,
1 fortress), so a scene number cannot be used as a monotonic scope counter.
"""
CONFIG = dict(first=64, explore_every=8)


def lives(ram):
    value = int(ram[31])
    return 0 if value == 0 and int(ram[34]) == 3 and int(ram[0]) == 128 else (value & 7) + 1


def stage(ram):
    return int(ram[4])
