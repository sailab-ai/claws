"""H.E.R.O. parts: reward and survival."""
CONFIG = dict(first=64, explore_every=8)


def lives(ram):
    return int(ram[51])


def stage(ram):
    return int(ram[117])
