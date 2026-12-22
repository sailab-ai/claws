"""Bank Heist parts: reward, lives and distance along the roads to a remaining bank.

RAM85 equals fresh ALE lives(); RAM0 selects the maze. Bank positions are
RAM29:32/RAM9:12, and RAM24:27 == 253 marks banks. A robbed bank becomes a
police car, so credit compensates the potential's jump to the next destination.
After all banks are robbed, the destination is the exit at (12, 41).
"""

CONFIG = dict(controller=True, horizon=128, max_horizon=128, trust=128,
              commit=8, random=0, mutants=0, w_progress=0.5)

def lives(ram):
    return int(ram[85])


def stage(ram):
    return int(ram[0])


def progress(ram):
    from .bank_heist_controller import distance
    return -distance(ram)


def credit(prev, ram, reward, action):
    from .bank_heist_controller import _targets, distance
    # A robbed bank becomes a police car. Changing to the next destination must
    # not charge its whole route distance against the robbery's 10/20/30 points.
    if _targets(prev) != _targets(ram):
        reward += 0.5 * max(0, distance(ram) - distance(prev))
    return reward


def controller(actions):
    from .bank_heist_controller import Controller
    return Controller(actions)
