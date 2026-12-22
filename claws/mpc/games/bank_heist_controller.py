"""Road routing for Bank Heist.

The road masks (four mazes) are read at run time from the ROM installed with ale-py.
Player RAM28/RAM8 and bank RAM29:32/RAM9:12 use the same coordinates.
"""
from functools import lru_cache
import heapq
from pathlib import Path

import ale_py.roms


def _road_masks():
    rom = Path(ale_py.roms.get_rom_path("bank_heist")).read_bytes()
    def rows(start):
        return tuple(tuple(rom[start+i:start+i+17*8:8]) for i in range(4))
    return tuple(rom[0xF09:0xF1A]), rows(0xE00), rows(0xE04)


OUTER, LEFT_MASKS, RIGHT_MASKS = _road_masks()
MOVES = ((4, 0, 3), (-4, 0, 4), (0, -8, 2), (0, 8, 5))


def _wall(maze, column, row):
    if not 0 <= row < 17:
        return True
    if column >= 21:
        column = 41 - column
    if column < 5:
        return bool(OUTER[row] & (1 << (column + 3)))
    if column < 13:
        return bool(LEFT_MASKS[maze][row] & (1 << (12 - column)))
    return bool(RIGHT_MASKS[maze][row] & (1 << (column - 13)))


def _edge(maze, x, y, dx, dy):
    row, col = (y - 1) // 8, x // 4
    if dx:
        return not _wall(maze, col + (3 if dx > 0 else 0), row)
    row += 1 if dy > 0 else -1
    return not (_wall(maze, col + 1, row) or _wall(maze, col + 2, row))


@lru_cache(maxsize=4)
def _graph(maze):
    reverse = {}
    for y in range(1, 130, 8):
        for x in range(12, 141, 4):
            reverse[(x, y)] = []
    for (x, y) in reverse:
        for dx, dy, action in MOVES:
            nxt = x + dx, y + dy
            if nxt in reverse and _edge(maze, x, y, dx, dy):
                reverse[nxt].append(((x, y), abs(dx) + abs(dy)))
    return reverse


@lru_cache(maxsize=512)
def _distances(maze, targets):
    graph = _graph(maze)
    dist, queue = {}, []
    for x, y in graph:
        if any(abs(x - tx) <= 3 and abs(y - ty) <= 3 for tx, ty in targets):
            dist[(x, y)] = 0
            heapq.heappush(queue, (0, x, y))
    while queue:
        cost, x, y = heapq.heappop(queue)
        if cost != dist[(x, y)]:
            continue
        for (nx, ny), weight in graph[(x, y)]:
            total = cost + weight
            if total < dist.get((nx, ny), 10000):
                dist[(nx, ny)] = total
                heapq.heappush(queue, (total, nx, ny))
    return dist


def _targets(ram):
    banks = tuple((int(ram[29 + i]), int(ram[9 + i])) for i in range(3)
                  if int(ram[24 + i]) == 253 and int(ram[9 + i]))
    return banks or ((12, 41),)


def _options(ram, targets=None):
    x, y, maze = int(ram[28]), int(ram[8]), int(ram[0]) & 3
    targets = targets or _targets(ram)
    dist = _distances(maze, targets)
    options = []
    if x % 4:
        for nx, a in ((x // 4 * 4, 4), ((x // 4 + 1) * 4, 3)):
            options.append((dist.get((nx, y), 10000) + abs(nx - x), a))
    elif (y - 1) % 8:
        for ny, a in (((y - 1) // 8 * 8 + 1, 2), (((y - 1) // 8 + 1) * 8 + 1, 5)):
            options.append((dist.get((x, ny), 10000) + abs(ny - y), a))
    else:
        for dx, dy, a in MOVES:
            if _edge(maze, x, y, dx, dy):
                options.append((dist.get((x + dx, y + dy), 10000) + abs(dx) + abs(dy), a))
        if targets == ((12, 41),) and x == 12 and y == 41:
            options.append((0, 4))
    return options


def distance(ram, targets=None):
    options = _options(ram, targets)
    return min((cost for cost, _ in options), default=0)


class Controller:
    def __init__(self, actions, targets=None):
        self.actions = tuple(actions)
        self.targets = targets or _targets  # targets(ram) -> destinations; the default robs every bank, then exits

    def act(self, history):
        r = history[-1]
        if int(r[78]):
            return 0
        options = _options(r, self.targets(r))
        if not options:
            return 0
        action = min(options)[1]
        # Firing drops dynamite behind the car; the MPC chooses when to use it.
        return action if action in self.actions else 0
