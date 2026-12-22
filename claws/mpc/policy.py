"""MPC / noisy MPC / random policies over one planner, switchable at any frame (the data-collection mixture)."""
import random

import numpy as np

from ..utils import seed_int

POLICIES = ('mpc', 'noisy_mpc_low', 'noisy_mpc_medium', 'noisy_mpc_high', 'random_frame', 'random_macro')
MODES = ('noop', 'warmup', *POLICIES)  # 'noop' before input takes effect, 'warmup' the random-macro warm-up


class MixturePolicy:
    """switch() drops the pending plan or macro so the planner must replan from the current state."""

    def __init__(self, game, namespace, index, override=None):
        self.game = game
        self.rng = random.Random(seed_int(namespace, index))
        seed = self.rng.getrandbits(64)
        # override: planner configuration merged over the parts CONFIG (e.g. lazy planning in data rollouts)
        self.planner = game.make_planner(seed) if override is None else game.make_planner(seed, override)
        self.mode = None
        self.pending = []
        self.cost = {'plans': 0}

    def switch(self, mode):
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        self.pending = []

    def action(self, state):
        legal = self.game.actions
        if self.mode == 'noop':
            return self.game.noop
        if self.mode in ('random_frame', 'random_macro', 'warmup'):
            if not self.pending:
                length = 1 if self.mode == 'random_frame' else self.rng.randint(*self.game.macro_frames)
                self.pending = [self.rng.choice(legal)] * length
            return self.pending.pop(0)
        if not self.pending:
            self.pending = [int(a) for a in self.planner.plan(np.asarray(state, 'u1'), self.rng)]
            self.cost['plans'] += 1
            if not self.pending:
                raise RuntimeError('Planner returned an empty plan')
        action = self.pending.pop(0)
        if self.mode.startswith('noisy_mpc_'):
            if self.rng.random() < self.game.epsilon[self.mode.removeprefix('noisy_mpc_')]:
                action = self.rng.choice(legal)
                self.pending = []
        if action not in legal:
            raise ValueError(f'Planner emitted illegal action {action}')
        return action
