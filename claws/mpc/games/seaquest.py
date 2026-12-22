"""Seaquest parts: reward and survival."""
CONFIG = dict(first=64, explore_every=8)


def lives(ram):
    return 0 if int(ram[35]) else int(ram[59]) + 1


def stage(ram):
    return int(ram[61])
