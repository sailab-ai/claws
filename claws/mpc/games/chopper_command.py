"""Chopper Command parts: reward and survival."""
CONFIG = dict(first=64, explore_every=8)

def lives(ram):
    return int(ram[100]) & 15

def stage(ram):
    return int(ram[104])
