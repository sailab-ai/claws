"""Frostbite parts: reward, lives and approach credit for a completed igloo.

RAM75 is the stage, RAM77 the igloo build index (255 before the first block),
RAM102/100 the player x/y. Once the
igloo is complete, approach credit points to its entrance (RAM102=120..127,
RAM100=27; press UP there).
Credit is disabled in attract mode.
"""
CONFIG = dict(controller=True, horizon=128, max_horizon=128, trust=0,
              far_death=50, survival_first=False, w_life=50, w_terminal=50,
              commit=8, random=0, mutants=0)


def lives(ram):
    spare = int(ram[76]) & 15
    return 0 if spare == 0 and int(ram[113]) & 128 else spare + 1


def stage(ram):
    return int(ram[75])


def credit(prev, ram, reward, action):
    if int(prev[69]) & 128 or int(ram[69]) & 128:
        return reward
    value = reward
    if not int(prev[113]) & 64 and int(ram[113]) & 64:
        value += 100  # the real igloo-entry event, before the delayed temperature bonus
    if int(prev[77]) == 15 and int(ram[77]) == 15:
        # Penalizing distance from the shore vertically would penalize the required UP jump.
        value += abs(int(prev[102]) - 124) - abs(int(ram[102]) - 124)
    return value


def controller(actions):
    from .frostbite_controller import Controller
    return Controller(actions)
