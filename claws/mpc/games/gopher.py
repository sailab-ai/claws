"""Gopher: reward and survival; RAM52 & 7 is the remaining-carrot bitmap.
"""
CONFIG = dict(first=64, explore_every=8)


def lives(ram):
    return (int(ram[52]) & 7).bit_count()
