"""Crazy Climber parts: reward and survival."""
CONFIG = dict(first=64, explore_every=8)

def lives(ram):
    return int(ram[42])

def stage(ram):
    return int(ram[64])
