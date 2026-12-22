"""One emulator-based MPC planner for every ALE game, used to collect data. Per-game objectives,
RAM addresses and controllers live in mpc/games/<game>.py.

Search: successive halving (halving.py) over held actions, random macros, local mutants of the previous best plan
(the incumbent) and parts candidates; or, for parts with beam_width, a beam search over decision steps whose final
beam is the round-0 candidate set. Actions are held for `skip` frames per decision step inside the search; the
first `commit` frames of the winner are executed, then the planner replans.

Per frame t of a branch: value = discount^t * (w_reward * credit(prev, ram, reward, action)
                                               + w_progress * (progress(ram) - progress(prev))).
Survival first: a life lost or game over at frame t < trust costs BIG * (2 - t / horizon) (dying dominates every
score; dying later beats dying sooner); later deaths cost far_death (far frames are played by a crude continuation,
so their deaths are not trusted). Leaving the spec's scope (the declared end of the domain) is rewarded.

MPC_OVERRIDE (environment, JSON) is merged over the configuration, for ablations without editing parts files.

Parts file (mpc/games/<game>.py): CONFIG (overrides of DEFAULTS) and optional hooks progress(ram), stage(ram),
level_up(prev, ram), credit(prev, ram, reward, action), lives(ram), candidates(ram, actions, horizon, rng).
RAM arguments are the 128 RAM bytes as numpy uint8 arrays (ALE getRAM index).
"""
import hashlib
import importlib
import json
import os
from pathlib import Path

import numpy as np

GAMES = 'claws.mpc.games'
BIG = 1e9
# Controller settings are overridden by the per-game modules.
# snap_every and cut_dead save simulated frames without changing the decisions (up to floating-point ties).
DEFAULTS = dict(search='halving', skip=4, horizon=128, commit=4, lazy=1, mutants=8, random=16, macro=32,
                max_horizon=256, keep=4, trust=128, survival_first=True, discount=0.98,
                w_reward=1, w_progress=0, w_life=200, w_terminal=200,
                snap_every=16, cut_dead=True)


class UnifiedMPC:
    def __init__(self, game, name, override=None):
        extra = {**(override or {}), **json.loads(os.environ.get('MPC_OVERRIDE', '{}'))}
        parts = importlib.import_module(f"{GAMES}.{name}")
        cfg = {**DEFAULTS, **parts.CONFIG, **extra}
        self.config = cfg
        self.game, self.name = game, name
        self.adapter = game  # the halving search reads actions, _compact and _restore through this name
        self.horizon, self.commit = cfg['horizon'], cfg['commit']
        self.random, self.macro = cfg.get('random', 16), cfg.get('macro', 32)
        self.beam_width = cfg.get('beam_width')
        self.order = tuple(a for a in (cfg.get('action_order') or game.actions) if a in game.actions)
        self.shuffle_head = cfg.get('shuffle_head', 0)
        self.skip = cfg.get('skip', 1)
        self.survival_first = cfg.get('survival_first', False)
        self.trust = cfg.get('trust', 1 << 30)
        self.far_death = cfg.get('far_death', 0.0)
        self.discount = cfg.get('discount', 1.0)
        self.w_reward, self.w_progress = cfg['w_reward'], cfg['w_progress']
        self.w_life, self.w_terminal = cfg['w_life'], cfg['w_terminal']
        self.progress = getattr(parts, 'progress', None) or (lambda ram: 0.0)
        self.credit = getattr(parts, 'credit', None) or (lambda prev, ram, reward, action: reward)
        self.lives_of = getattr(parts, 'lives', None)
        self.hook = getattr(parts, 'candidates', None)
        # Optional closed-loop controller from the parts (used when CONFIG / MPC_OVERRIDE sets controller=True):
        # controller(actions) -> object with act(RAM history) -> ALE action, deep-copyable; history = last RAMs.
        self.controller = getattr(parts, 'controller', None) if cfg.get('controller') else None
        self.history = getattr(parts, 'HISTORY', 8)
        self.has_scope = bool(game.spec.get('scope'))
        self.scope = [(r['ram'], r.get('max'), r.get('equals')) for r in game.spec.get('scope', [])]
        if cfg['search'] != 'halving':
            raise ValueError(f"Unknown search {cfg['search']!r}")
        from .halving import HalvingPlan
        self.search = HalvingPlan(self, cfg)
        self.t = 0
        self.plans = 0
        self.planned_frames = 0

    def provenance(self):
        """Merged configuration and fingerprints of every file that decides the planner's behaviour."""
        here = Path(__file__).resolve().parent
        files = [here / 'planner.py', here / 'halving.py', here / 'games' / f'{self.name}.py',
                 *sorted((here / 'games').glob(f'{self.name}_*.py'))]
        sha = {str(f.relative_to(here)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files if f.exists()}
        return dict(game=self.name, config=self.config, sha256=sha)

    # ---- per-frame value --------------------------------------------------------------------
    def _death(self, t):
        """Cost of a life loss or game over at branch frame t (0-based)."""
        if t >= self.trust:
            return self.far_death
        return BIG * (2 - t / self.horizon)

    def _over(self):
        return self._death(self.t) if self.survival_first else self.w_terminal

    def _lives(self, ale, ram):
        return self.lives_of(ram) if self.lives_of else ale.lives()

    def _root(self, ram):
        """Lives (None when ALE's lives are not trustworthy right after a restore) and progress at the root."""
        return (self.lives_of(ram) if self.lives_of else None), self.progress(ram)

    def _frame(self, ale, action, ram, lives, prog, penalize=True):
        """One raw frame from the instance's current state: (value, next RAM, lives, progress, branch ends)."""
        reward = ale.act(action)
        self.planned_frames += 1
        nxt = np.asarray(ale.getRAM())
        now = self._lives(ale, nxt)
        cur = self.progress(nxt)
        value = self.w_reward * self.credit(ram, nxt, reward, action) + self.w_progress * (cur - prog)
        if self.discount != 1.0:
            value *= self.discount ** self.t
        if penalize and lives is not None and lives > now:
            value -= self._death(self.t) if self.survival_first else self.w_life * (lives - now)
        ends = ale.game_over() or (self.has_scope and self._out_of_scope(nxt))
        return value, nxt, now, cur, ends

    def _out_of_scope(self, ram):
        """AleGame._out_of_scope for one RAM, without building arrays (it runs on every simulated frame)."""
        return any(top is not None and ram[i] > top or equals is not None and ram[i] != equals
                   for i, top, equals in self.scope)

    # ---- beam (parts with beam_width) ---------------------------------------------------------
    def _expand(self, ram, order, rng):
        if not self.hook:
            return order
        raw = {int(seq[0]) for seq in self.hook(ram, self.game.actions, 1, rng)}
        return [a for a in order if a in raw] or list(order)

    def _beam(self, ale, root, root_ram, rng):
        """Beam search over decision steps; returns every sequence of the final beam, best first."""
        order = list(self.order)
        if self.shuffle_head:
            head = order[:self.shuffle_head]
            rng.shuffle(head)
            order = head + order[self.shuffle_head:]
        rank = {a: i for i, a in enumerate(order)}
        lives, prog = self._root(root_ram)
        # node: (score, actions, tie key, snapshot, RAM, lives, progress, ended)
        beam = [(0.0, (), (), root, root_ram, lives, prog, False)]
        for depth in range(self.horizon // self.skip):
            children = []
            for score, acts, tie, snap, ram, lives, prog, ended in beam:
                if ended:
                    children.append((score, acts, tie, snap, ram, lives, prog, True))
                    continue
                for action in self._expand(ram, order, rng):
                    ale.restoreState(snap)
                    total, nxt, now, cur, ends = score, ram, lives, prog, False
                    for k in range(self.skip):
                        self.t = depth * self.skip + k
                        value, nxt, now, cur, ends = self._frame(ale, action, nxt, now, cur)
                        total += value
                        if ends:
                            break
                    total -= self._over() if ale.game_over() else 0
                    children.append((total, acts + (action,) * self.skip, tie + (rank[action],), ale.cloneState(),
                                     nxt, now, cur, ends))
            children.sort(key=lambda c: (-c[0], c[2]))
            beam = children[:self.beam_width]
            if all(c[7] for c in beam):
                break
        return [node[1] for node in beam]

    # ---- one call -------------------------------------------------------------------------------
    def plan(self, state, rng):
        """Actions to execute next (the first `commit` frames of the best plan) from a full state."""
        state = np.asarray(state, 'u1')
        ale = self.game._restore(state)
        # getRAM() after restoreState returns the previous observation (stale): the root RAM comes from state.
        root, root_ram = ale.cloneState(), state[:128].copy()
        self.plans += 1
        return [int(a) for a in self.search.plan(ale, root, root_ram, rng, state=state)]
