"""Private Eye parts for ALE's default case 1 (RAM0 = 0), with a route controller.

The routing follows the
gun, money and Le Fiend locations and their corresponding return locations.
RAM60 is the carried item; RAM75/79/83 locate the gun/money/Le Fiend; RAM92 is
the current block, RAM63 the car x, RAM58 the car orientation, RAM97 the jump
height, and RAM43/49/40 describe the window character. No ALE lives counter or
monotonic level byte: the selected case ends naturally, so no stage/scope hook.
"""
CONFIG = dict(controller=True, horizon=128, max_horizon=128, trust=128,
              commit=8, random=0, mutants=0)
HISTORY = 2

NOOP, FIRE, UP, RIGHT, LEFT = 0, 1, 2, 3, 4
RIGHTFIRE, LEFTFIRE = 11, 12
STORES = {20: 23, 24: 7, 28: 0, 29: 0, 30: 0}


def _goal(ram):
    item = int(ram[60])
    if item in STORES:
        return STORES[item]
    for index in (75, 79, 83):
        if int(ram[index]):
            return int(ram[index])
    return 0


def _upper(block):
    return 16 <= block <= 28


def _on_upper(ram):
    block = int(ram[92])
    return 16 <= block < 28 or block == 28 and int(ram[63]) < 100


def _block_x(block, upper):
    return block - 32 if not upper and block >= 28 else block


def _waypoint(ram, goal):
    if _on_upper(ram) != _upper(goal):
        return 19 if _on_upper(ram) else 1  # the two ends of the alley
    return goal


def _distance(ram):
    """Route distance in pixels; the final approach includes the character's height."""
    block, x, goal = int(ram[92]), int(ram[63]), _goal(ram)
    upper = _on_upper(ram)
    via = _waypoint(ram, goal)
    distance = abs(128 * (_block_x(via, upper) - _block_x(block, upper)) + 80 - x)
    if via != goal:
        exit_block = 1 if upper else 19
        distance += 160 + 128 * abs(_block_x(goal, not upper) - _block_x(exit_block, not upper))
    elif block == goal and not int(ram[60]) and int(ram[43]) in (28, 30, 31):
        distance = abs(x - (int(ram[49]) + 15)) + abs(int(ram[97]) - (int(ram[40]) - 19)) / 2
    return distance


def credit(prev, ram, reward, action):
    # A new objective starts at an item pickup/delivery: do not charge its new distance.
    return reward + (0.5 * (_distance(prev) - _distance(ram)) if _goal(prev) == _goal(ram) else 0)


class _Controller:
    def __init__(self, actions):
        pass

    def act(self, history):
        r = history[-1]
        block, x, goal = int(r[92]), int(r[63]), _goal(r)
        if int(r[58]) in (1, 5):  # the alley transition runs on its own until the car lands
            return NOOP
        via = _waypoint(r, goal)
        if block == via and via != goal:
            if x < 75:
                return RIGHT
            if x > 85:
                return LEFT
            return UP
        if block == goal and via == goal and not int(r[60]):
            if int(r[43]) in (28, 30, 31):
                aim = max(18, min(145, int(r[49]) + 15))
                jump = int(r[97]) < max(20, int(r[40]) - 21) and (int(r[1]) & 63) < 48
                if x < aim - 3:
                    return RIGHTFIRE if jump else RIGHT
                if x > aim + 3:
                    return LEFTFIRE if jump else LEFT
                return FIRE if jump else NOOP
            # Stay on the objective block while the window character is hidden.
            return RIGHT if x < 75 else LEFT if x > 85 else NOOP
        upper = _on_upper(r)
        direction = RIGHT if _block_x(via, upper) > _block_x(block, upper) else LEFT
        # A short jump over the low hazards; release near the alley so it can be entered.
        danger = any(int(r[i]) in (3, 4, 6, 7, 8, 9, 10, 14, 15, 16, 17) for i in (41, 42))
        if danger and int(r[97]) < 50 and (int(r[1]) & 63) < 48:
            return RIGHTFIRE if direction == RIGHT else LEFTFIRE
        return direction


def controller(actions):
    return _Controller(actions)
