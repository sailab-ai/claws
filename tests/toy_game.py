"""A tiny exact game for pipeline tests (no ROM): the same contract as claws.ale.AleGame.

State (8 bytes): player x, player y, item x, item y, score, timer, rng, eaten latch.
Eating the item draws the next rng value; that draw is the step condition (255 when not executed), like a random
condition k. Targets omit rng, so the next item position is only predictable from the condition.
"""
import numpy as np

from claws.mpc.policy import MixturePolicy

PX, PY, IX, IY, SCORE, TIMER, RNG, LATCH = range(8)
MOVES = {0: (0, 0), 2: (0, -1), 3: (1, 0), 4: (-1, 0), 5: (0, 1)}
START_TIMER = 255
STARTUP = 5
NOT_EXECUTED = 255


class ToyGame:
    name = 'toy'
    state_width = 8
    target_width = 7
    actions = (0, 2, 3, 4, 5)
    condition_width = 1
    target_indices = (PX, PY, IX, IY, SCORE, TIMER, LATCH)
    epsilon = {'low': .01, 'medium': .03, 'high': .10}
    macro_frames = (1, 8)

    @property
    def noop(self):
        return self.actions[0]

    def step(self, states, actions):
        s = np.array(states, dtype='u1', copy=True)
        actions = np.asarray(actions)
        n = len(s)
        condition = np.full((n, 1), NOT_EXECUTED, 'u1')
        reward = np.zeros(n, 'i4')
        ended = self.terminal(s)
        live = ~ended
        active = live & (s[:, TIMER] <= START_TIMER - STARTUP)
        dx = np.array([MOVES[int(a)][0] for a in actions])
        dy = np.array([MOVES[int(a)][1] for a in actions])
        s[active, PX] = np.clip(s[active, PX].astype(int) + dx[active], 0, 15)
        s[active, PY] = np.clip(s[active, PY].astype(int) + dy[active], 0, 15)
        eat = active & (s[:, PX] == s[:, IX]) & (s[:, PY] == s[:, IY])
        s[live, LATCH] = eat[live]
        rng = ((s[:, RNG].astype(int) * 37 + 11) & 255).astype('u1')
        s[eat, RNG] = rng[eat]
        s[eat, IX] = rng[eat] & 15
        s[eat, IY] = rng[eat] >> 4
        s[eat, SCORE] = (s[eat, SCORE].astype(int) + 1) & 255
        condition[eat, 0] = rng[eat]
        reward[eat] = 1
        s[live, TIMER] -= 1
        return s, condition, reward, self.terminal(s)

    def replay(self, state, actions):
        state = np.asarray(state, 'u1')
        states, conditions, rewards, ended = [state], [], [], []
        for action in actions:
            nxt, c, r, t = self.step(state[None], [action])
            state = nxt[0]
            states.append(state)
            conditions.append(c[0])
            rewards.append(r[0])
            ended.append(t[0])
        n = len(actions)
        return (np.asarray(states, 'u1'), np.asarray(conditions, 'u1').reshape(n, self.condition_width),
                np.asarray(rewards, 'i4'), np.asarray(ended, bool))

    def terminal(self, states):
        return np.asarray(states)[:, TIMER] == 0

    def input_active(self, states):
        return np.asarray(states)[:, TIMER] <= START_TIMER - STARTUP

    def reset_state(self, seed):
        r = (seed * 37 + 11) & 255
        return np.array([8, 8, r & 15, r >> 4, 0, START_TIMER, r, 0], 'u1')

    def project(self, states):
        return np.asarray(states, 'u1')[..., list(self.target_indices)]

    def dense(self, raw):
        lookup = {a: i for i, a in enumerate(self.actions)}
        return np.asarray([lookup[int(a)] for a in raw], 'u1')

    def make_planner(self, seed, override=None):
        return GreedyPlanner()

    def make_policy(self, namespace, index, override=None):
        return MixturePolicy(self, namespace, index, override)

    def provenance(self):
        return dict(name=self.name, kind='synthetic test game')


class GreedyPlanner:
    commit = 4

    def plan(self, state, rng):
        x, y, ix, iy = (int(v) for v in state[:4])
        horizontal_first = rng.random() < .5
        actions = []
        for _ in range(self.commit):
            moves = []
            if x != ix:
                moves.append(3 if ix > x else 4)
            if y != iy:
                moves.append(5 if iy > y else 2)
            if not moves:
                actions.append(0)
                continue
            a = moves[0] if horizontal_first or len(moves) == 1 else moves[1]
            actions.append(a)
            x += MOVES[a][0]
            y += MOVES[a][1]
        return actions
