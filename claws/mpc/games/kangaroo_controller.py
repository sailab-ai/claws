"""Route controller for Kangaroo.

Positions are RAM17 (x) and RAM16 (y, in eight-pixel units). Layout 0 has
alternating ladders; the other layouts use stairs.
"""

PATHS = {
    1: ((25, 17), (49, 16), (77, 15), (105, 14), (105, 12),
        (18, 10), (50, 9), (78, 8), (110, 7), (110, 6),
        (58, 4), (84, 3), (112, 2), (113, 0)),
    2: ((117, 17), (77, 16), (53, 15), (77, 14), (97, 13),
        (117, 12), (89, 11), (65, 10), (41, 9), (17, 8),
        (45, 7), (65, 6), (97, 5), (117, 4), (89, 3),
        (65, 2), (89, 1), (89, 0)),
}


class Controller:
    def __init__(self, actions):
        self.layout = None
        self.lives = None
        self.goal = 0

    def act(self, history):
        ram = history[-1]
        x, y, pose = int(ram[17]), int(ram[16]), int(ram[18])
        layout, life = int(ram[36]), int(ram[45])
        if self.layout != layout or (self.lives is not None and life < self.lives):
            self.goal = 0
            self.layout = layout
        self.lives = life
        jumping = pose in (65, 66, 73, 74)
        if layout == 0:
            target = 117 if y > 12 else 5 if y > 6 else 117 if y > 0 else int(ram[83])
            delta = target - x
            if abs(delta) <= 3:
                return 2
            return 11 if delta > 0 else 12
        path = PATHS.get(layout, PATHS[2])
        if not jumping:
            while self.goal < len(path) and y <= path[self.goal][1]:
                self.goal += 1
        if self.goal >= len(path):
            target, height = int(ram[83]), 0
        else:
            target, height = path[self.goal]
        delta = target - x
        if jumping or abs(delta) <= 14:
            return 6 if delta > 2 else 7 if delta < -2 else 2
        return 11 if delta > 0 else 12
