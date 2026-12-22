"""Closed-loop Alien controller: walk the corridor graph to a safe egg, pulsar,
rocket or edible alien, and step away from aliens that come close.

The maze tables are read at run time from the ROM installed with ale-py and turned into
a unit-step graph (989 cells). Its all-pairs tables (threat distances, directed player distances and first steps) are built once per process and kept
in a module global, so the controller objects the planner deep-copies hold only a few integers.

RAM: 0 mode (0x20 dark stage, other nonzero = transition / game over), 34 player direction and speed (RAM[34] & 3,
RAM[34] & 0xFC), 31+i alien speed, 42+i / 49+i alien i y / x (0 y = inactive), 45 / 52 player y / x, 46 / 53 pulsar
y / x (RAM[103] != 0 = present), 47 / 54 rocket y / x, 104 vulnerability timer, 106 death countdown, 117+i alien mode
(bit 0 = edible), 65..90 egg bitmap.
"""

from pathlib import Path

import ale_py.roms

_rom = Path(ale_py.roms.get_rom_path("alien")).read_bytes()
ROW_FLAGS = list(_rom[0x303:0x363])
COLUMN_OF_X = list(_rom[0xE4B:0xE6B])
EXITS = list(_rom[0x4A8:0x4E8])
EGG_ROW = list(_rom[0x4E8:0x4F8])
EGG_BIT = list(_rom[0xE85:0xE95])
del _rom

DY = (0, 1, 0, -1)  # dir 0 right, 1 up, 2 left, 3 down
DX = (1, 0, -1, 0)
ACTION = (3, 2, 4, 5)  # RIGHT, UP, LEFT, DOWN (ALE action ids) for directions 0..3
ROWS = (19, 31, 43, 55, 67, 79, 91)
COLX = (4, 16, 24, 36, 48, 52, 60, 68, 72, 84, 96, 104, 116)
NOOP = 0
FAR = 1 << 20
VULN_FLOOR = 225  # RAM[104] while aliens are edible

CLOSE_FRAMES = 30  # a threat this many frames away (its own speed) makes the player check its next step
SAFE_MARGIN = 0  # frames: the planned step must beat the fastest close threat to its cell by at least this
PATH_RADIUS = 0  # non-edible aliens this close (cells) are checked along a candidate path
MARGIN = 8  # frames: an alien must need this much longer than the player to reach every cell of a path
CANDIDATES = 4  # the nearest eggs whose paths are checked for safety
PULSAR_RANGE = 60  # cells: a pulsar this close is worth the detour (it opens the aliens' vulnerability window)
FRAMES_PER_UNIT = 2.5  # rough frames per cell for an edible alien chase (the player moves 104..144 of 256 per frame)


def _probe(y, x):
    """-> (at_intersection, legal_direction_mask)."""
    if y >= len(ROW_FLAGS) or not (ROW_FLAGS[y] & 0x04):
        return False, 0
    a = (y << 1) & 0xFF
    row_group = 0x08 if a >= 0xA0 else (a & 0x38)
    if x & 0x03:
        return False, 0
    col = COLUMN_OF_X[x >> 2]
    if col & 0x80:
        return False, 0
    v = EXITS[row_group | (col >> 1)]
    if col & 1:
        v >>= 4
    return True, v & 0x0F


def _step_cell(y, x, d):
    """One unit in direction d, with the wrap."""
    ny = (y + DY[d]) & 0xFF
    if ny >= 0x13:
        y = ny
    nx = (x + DX[d]) & 0xFF
    if nx >= 0x78:
        nx = (0 if nx == 0x78 else nx) & 0x77
    return y, nx


class _Graph:
    def __init__(self):
        cells = set()
        for y in ROWS:
            for x in COLX:
                at, m = _probe(y, x)
                cells.add((y, x))
                for d in range(4):
                    if not (m >> d) & 1:
                        continue
                    cy, cx = y, x
                    for _ in range(200):
                        cy, cx = _step_cell(cy, cx, d)
                        if (cy, cx) == (y, x):
                            break
                        cells.add((cy, cx))
                        if _probe(cy, cx)[0]:
                            break
        self.cells = sorted(cells)
        n = self.n = len(self.cells)
        index = {c: i for i, c in enumerate(self.cells)}
        self.cell_of = [-1] * 65536  # (y << 8) | x -> cell index
        for i, (y, x) in enumerate(self.cells):
            self.cell_of[(y << 8) | x] = i

        self.adj = [[-1, -1, -1, -1] for _ in range(n)]  # directed player moves
        self.node = [False] * n  # intersections (the player may turn there)
        for i, (y, x) in enumerate(self.cells):
            at, m = _probe(y, x)
            self.node[i] = at
            legal = [d for d in range(4) if (m >> d) & 1] if at else ([0, 2] if y in ROWS else [1, 3])
            for d in legal:
                j = index.get(_step_cell(y, x, d))
                if j is not None:
                    self.adj[i][d] = j

        und = [set() for _ in range(n)]  # aliens traverse both ways
        for i in range(n):
            for j in self.adj[i]:
                if j >= 0:
                    und[i].add(j)
                    und[j].add(i)
        self.uadj = [sorted(v) for v in und]
        self.u_dist = [self._bfs(s) for s in range(n)]
        self.p_dist = []
        self.p_first = []
        for s in range(n):
            dist, first = self._bfs_first(s)
            self.p_dist.append(dist)
            self.p_first.append(first)

        self.egg_byte = [0] * n
        self.egg_mask = [0] * n
        self.egg_cells = []
        for i, (y, x) in enumerate(self.cells):
            if y >= len(ROW_FLAGS) or ROW_FLAGS[y] & 0xF0 or x & 3:
                continue
            col = COLUMN_OF_X[x >> 2]
            if col & 0x80 or not EGG_BIT[col]:
                continue
            idx = EGG_ROW[(y >> 1) & 0x0F] + (13 if col >= 6 else 0)
            self.egg_byte[i] = 65 + idx
            self.egg_mask[i] = EGG_BIT[col]
            self.egg_cells.append(i)

    def _bfs(self, s):
        dist = [-1] * self.n
        dist[s] = 0
        frontier = [s]
        d = 0
        while frontier:
            d += 1
            nxt = []
            for u in frontier:
                for v in self.uadj[u]:
                    if dist[v] < 0:
                        dist[v] = d
                        nxt.append(v)
            frontier = nxt
        return dist

    def _bfs_first(self, s):
        dist = [-1] * self.n
        first = [-1] * self.n
        dist[s] = 0
        frontier = [s]
        d = 0
        while frontier:
            d += 1
            nxt = []
            for u in frontier:
                for direction, v in enumerate(self.adj[u]):
                    if v < 0 or dist[v] >= 0:
                        continue
                    dist[v] = d
                    first[v] = direction if u == s else first[u]
                    nxt.append(v)
            frontier = nxt
        return dist, first

    def snap(self, y, x):
        """Nearest graph cell to a RAM position (within 3 units), or -1."""
        i = self.cell_of[(y << 8) | x]
        if i >= 0:
            return i
        best, bd = -1, 4
        for dy in range(-3, 4):
            for dx in range(-3, 4):
                j = self.cell_of[(((y + dy) & 0xFF) << 8) | ((x + dx) & 0xFF)]
                if j >= 0 and abs(dy) + abs(dx) < bd:
                    best, bd = j, abs(dy) + abs(dx)
        return best


_G = None


def _graph():
    global _G
    if _G is None:
        _G = _Graph()
    return _G


EGG, ALIEN, PULSAR, ROCKET = 0, 1, 2, 3


def _frames_per_unit(speed_byte):
    return 256.0 / max(speed_byte & 0xFC, 8)


def _safe_path(src, tgt, pf, threats):
    """True when the player reaches every cell of the shortest path src -> tgt before any threatening alien can. threats: (cell, frames per unit) pairs."""
    g = _G
    cur, k = src, 0
    while cur != tgt:
        cur = g.adj[cur][g.p_first[cur][tgt]]
        k += 1
        arrive = k * pf + MARGIN
        for a, af in threats:
            du = g.u_dist[a][cur]
            if 0 <= du and du * af <= arrive:
                return False
    return True


class _Controller:
    """Per-frame closed loop. Its state (the target, its kind and the last cell) changes only inside act()."""

    def __init__(self, actions):
        _graph()
        self.actions = tuple(actions)
        self.target = -1  # cell being walked to
        self.kind = EGG
        self.last = -1  # cell of the previous call
        self.d = 0  # last direction (0..3)

    def act(self, history):
        g = _G
        ram = history[-1]
        mode = int(ram[0])
        if mode & 0x20:  # dark stage: no emulator handle, so press UP (the corridor to the top)
            return ACTION[1]
        if mode & ~0x20:  # level transition or game over
            return NOOP
        src = g.snap(int(ram[45]), int(ram[52]))
        if src < 0:
            return ACTION[self.d]
        # Threats: non-edible active aliens within PATH_RADIUS of the player, with their frames per cell. An alien is
        # edible only while the vulnerability timer runs (RAM[104] above 225); the mode bit alone stays set after it.
        vulnerable = int(ram[104]) > VULN_FLOOR
        threats = []
        for i in range(3):
            ay = int(ram[42 + i])
            if ay == 0 or vulnerable and int(ram[117 + i]) & 1:
                continue
            a = g.snap(ay, int(ram[49 + i]))
            if a >= 0 and 0 <= g.u_dist[a][src] <= PATH_RADIUS:
                threats.append((a, _frames_per_unit(int(ram[31 + i]))))
        t = self.target
        pf = _frames_per_unit(int(ram[34]))
        if t < 0 or src == t or src != self.last and g.node[src] or not self._valid(ram, t, self.kind) \
                or threats and not _safe_path(src, t, pf, threats):
            t, self.kind = self._choose(ram, src, threats)
            self.target = t
        self.last = src
        plan = g.p_first[src][t] if t >= 0 else -1
        if plan < 0:
            plan = int(ram[34]) & 3  # no target reachable: keep the current direction
        close = [(a, af) for a, af in threats if g.u_dist[a][src] * af <= CLOSE_FRAMES]
        if close and self._margin(src, plan, pf, close) < SAFE_MARGIN:
            # The planned step gives an alien too little time: take the legal step with the most time to spare.
            best_d, best_v = plan, self._margin(src, plan, pf, close)
            for d in range(4):
                v = self._margin(src, d, pf, close)
                if v > best_v:
                    best_d, best_v = d, v
            plan = best_d
        self.d = plan
        return ACTION[plan]

    @staticmethod
    def _margin(src, d, pf, threats):
        """Frames by which the player's step to the neighbour `d` beats the fastest threat to that cell."""
        g = _G
        nxt = g.adj[src][d]
        if nxt < 0:
            return -FAR
        m = FAR
        for a, af in threats:
            du = g.u_dist[a][nxt]
            if du >= 0 and du * af - pf < m:
                m = du * af - pf
        return m

    @staticmethod
    def _valid(ram, t, kind):
        if kind == EGG:
            return bool(int(ram[_G.egg_byte[t]]) & _G.egg_mask[t])
        if kind == ALIEN:  # an edible alien moves, so a chase is re-aimed on every frame
            return False
        if kind == PULSAR:
            return ram[103] != 0
        return ram[47] != 0  # rocket

    @staticmethod
    def _choose(ram, src, threats):
        """Target cell and kind: an edible alien we can reach inside its window, else a close pulsar, else the rocket,
        else the nearest egg whose path is safe."""
        g = _G
        row = g.p_dist[src]
        pf = _frames_per_unit(int(ram[34]))
        vuln = (int(ram[104]) - 225) * 2  # frames of vulnerability left (two frames per count)
        if vuln > 0:
            best, bd = -1, FAR
            for i in range(3):
                if not int(ram[42 + i]) or not int(ram[117 + i]) & 1:
                    continue
                a = g.snap(int(ram[42 + i]), int(ram[49 + i]))
                dd = row[a] if a >= 0 else -1
                if 0 < dd < bd and dd * FRAMES_PER_UNIT + 8 < vuln:
                    best, bd = a, dd
            if best >= 0:
                return best, ALIEN
        if ram[103] != 0:
            p = g.snap(int(ram[46]), int(ram[53]))
            if p >= 0 and 0 < row[p] <= PULSAR_RANGE and _safe_path(src, p, pf, threats):
                return p, PULSAR
        if ram[47] != 0:
            r = g.snap(int(ram[47]), int(ram[54]))
            if r >= 0 and row[r] > 0 and _safe_path(src, r, pf, threats):
                return r, ROCKET
        cands = []
        for e in g.egg_cells:
            dd = row[e]
            if dd > 0 and int(ram[g.egg_byte[e]]) & g.egg_mask[e]:
                cands.append((dd, e))
        if not cands:
            return -1, EGG
        cands.sort()
        for _, e in cands[:CANDIDATES]:
            if _safe_path(src, e, pf, threats):
                return e, EGG
        return cands[0][1], EGG  # no safe path among the nearest: the flee step decides


def controller(actions):
    return _Controller(actions)
