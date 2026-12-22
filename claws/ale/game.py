"""Any ALE 0.10.1 game through one adapter: no per-game simulator code.

Full state = RAM128 + the audited live snapshot bytes + one game-over byte. Per-game data is
claws/ale/specs/<game>.json:
  rom    ALE ROM name
  live   snapshot payload offsets a compact state must carry (found by the live-field audit)
  scope  optional {"ram": i, "max": v} or {"ram": i, "equals": v} list; leaving it is an absorbing terminal
  target       RAM positions the world model predicts (default: all 128)
  target_live  snapshot offsets (from live) the world model predicts as well: the paddle register of Pong and Breakout
  condition    snapshot offsets (from live) given to the world model at every frame and never predicted (default: all of
               live); empty for the autonomous games
target, target_live and condition are the interfaces of the paper's models. The dataset stage checks on every study's data
that they determine the next target bytes.

step() writes the compact state into the template snapshot (loadROM + one NOOP), restores it into a warm
ALE and acts. ALE keeps some emulator state across restoreState that snapshots do not contain; it matters only in
rare frames, but there it would make a step depend on what the instance ran before (e.g. the planner's last
branch). Every restore therefore starts from the same leftover state: restore the template, play one NOOP frame,
then restore the target (_canonical). The reset state is the standard episode start (loadROM, then reset_game; in some
ROMs it differs from the bare loadROM state). It is reproduced exactly only by a cold instance playing on from there,
because Stella's frame-in-progress flag is not serialized, so steps from it use a cold instance.
"""
import json
from pathlib import Path

import numpy as np

from ..utils import sha256
from .state import Codec, episode_start, make_ale, payload, reconstruct

SPECS = Path(__file__).resolve().parent / 'specs'


def games():
    return sorted(p.stem for p in SPECS.glob('*.json'))


def load_game(name):
    return AleGame(name)


class AleGame:
    # Noisy-MPC replacement probabilities and the random-macro length range used by MixturePolicy.
    epsilon = {'low': .01, 'medium': .03, 'high': .10}
    macro_frames = (1, 32)
    condition_width = 0

    def __init__(self, name):
        self.spec = json.loads((SPECS / f'{name}.json').read_text())
        self.name = name
        self.live = [int(i) for i in self.spec['live']]
        self.state_width = 128 + len(self.live) + 1
        position = {offset: 128 + j for j, offset in enumerate(self.live)}
        self.target_indices = (*self.spec.get('target', range(128)), *(position[o] for o in self.spec.get('target_live', ())))
        self.target_width = len(self.target_indices)
        self.condition_indices = tuple(position[o] for o in self.spec.get('condition', self.live))
        ale = episode_start(self.spec['rom'])
        self.actions = tuple(int(a) for a in ale.getMinimalActionSet())
        self._codec = Codec(ale)
        self._reset = self._compact(payload(ale), False)
        self._ale = None
        self._probe = None
        self._template = None

    def __getstate__(self):
        return {**self.__dict__, '_ale': None, '_probe': None, '_template_state': None}

    @property
    def noop(self):
        return self.actions[0]

    # ---- simulator ----------------------------------------------------------------------
    def _warm(self):
        if self._ale is None:
            self._ale = make_ale(self.spec['rom'])
            self._template = payload(self._ale)
        return self._ale

    def _canonical(self, ale, body):
        """Restore payload `body` into `ale` after a fixed history (template, one NOOP frame)."""
        self._warm()
        if getattr(self, '_template_state', None) is None:
            self._template_state = self._codec.state(self._template)
        ale.restoreState(self._template_state)
        ale.act(self.noop)
        ale.restoreState(self._codec.state(body))
        return ale

    def _compact(self, body, over):
        words = np.frombuffer(body, 'u1')
        return np.r_[words[self._codec.ram_bytes], words[self.live], np.uint8(over)].astype('u1')

    def _restore(self, state):
        ale = self._warm()
        if np.array_equal(state, self._reset):
            self._ale = None  # a cold instance plays on from the episode start; the next call builds a fresh warm one
            return episode_start(self.spec['rom'])
        self._canonical(ale, reconstruct(self._template, self._codec, self.live, state[:-1]))
        return ale

    def _out_of_scope(self, ram):
        bad = np.zeros(len(ram), bool)
        for rule in self.spec.get('scope', []):
            if 'max' in rule:
                bad |= ram[:, rule['ram']] > rule['max']
            if 'equals' in rule:
                bad |= ram[:, rule['ram']] != rule['equals']
        return bad

    def step(self, states, actions):
        """One frame per row: (next states, conditions [N, 0], rewards, terminal)."""
        states = np.asarray(states, 'u1')
        following = states.copy()
        rewards = np.zeros(len(states), 'i4')
        for i in np.flatnonzero(~self.terminal(states)):
            ale = self._restore(states[i])
            rewards[i] = ale.act(int(actions[i]))
            following[i] = self._compact(payload(ale), ale.game_over())
        following[:, -1] |= self._out_of_scope(following[:, :128])
        return following, np.zeros((len(states), 0), 'u1'), rewards, self.terminal(following)

    def replay(self, state, actions):
        """Independent path: restore once and run freely (step() rebuilds every frame)."""
        state = np.asarray(state, 'u1')
        states, rewards, ended = [state], [], []
        ale = None if self.terminal(state[None])[0] else self._restore(state)
        for a in actions:
            if ale is None:
                states.append(states[-1])
                rewards.append(0)
            else:
                rewards.append(ale.act(int(a)))
                nxt = self._compact(payload(ale), ale.game_over())
                nxt[-1] |= self._out_of_scope(nxt[None, :128])[0]
                states.append(nxt)
                if nxt[-1]:
                    ale = None
            ended.append(bool(states[-1][-1]))
        return (np.asarray(states, 'u1'), np.zeros((len(actions), 0), 'u1'), np.asarray(rewards, 'i4'),
                np.asarray(ended, bool))

    def unrestorable(self, state, actions, frame):
        """Whether the transition frame -> frame + 1 of the natural run from `state` (free replay of `actions`) cannot be
        reproduced by restoring even the complete ALE snapshot of `frame`: the next state then depends on emulator
        state that ALE does not save, and no live field can make it exact."""
        ale = self._restore(np.asarray(state, 'u1'))
        for a in actions[:frame]:
            ale.act(int(a))
        before = payload(ale)
        ale.act(int(actions[frame]))
        after = np.frombuffer(payload(ale), 'u1')
        if self._probe is None:
            self._probe = make_ale(self.spec['rom'])
        probe = self._canonical(self._probe, before)
        probe.act(int(actions[frame]))
        got = np.frombuffer(payload(probe), 'u1')
        return not np.array_equal(got[self._codec.ram_bytes], after[self._codec.ram_bytes])

    def terminal(self, states):
        return np.asarray(states)[:, -1] != 0

    def reset_state(self, seed=0):
        return self._reset.copy()

    def input_active(self, states):
        """Some legal action changes the next state."""
        states = np.asarray(states, 'u1')
        active = np.zeros(len(states), bool)
        for i in np.flatnonzero(~self.terminal(states)):
            batch = np.repeat(states[i:i + 1], len(self.actions), 0)
            nxt = self.step(batch, self.actions)[0]
            active[i] = (nxt != nxt[0]).any()
        return active

    def project(self, states):
        return np.asarray(states, 'u1')[..., list(self.target_indices)]

    def dense(self, raw):
        lookup = {a: i for i, a in enumerate(self.actions)}
        return np.asarray([lookup[int(a)] for a in raw], 'u1')

    # ---- policies -------------------------------------------------------------------------
    def make_planner(self, seed=0, override=None):
        from ..mpc.planner import UnifiedMPC
        return UnifiedMPC(self, self.name, override)

    def make_policy(self, namespace, index, override=None):
        from ..mpc.policy import MixturePolicy
        return MixturePolicy(self, namespace, index, override)

    def provenance(self):
        import ale_py
        return dict(name=self.name, rom=self.spec['rom'], ale_py=ale_py.__version__, live=self.live,
                    spec_sha256=sha256(SPECS / f'{self.name}.json'), adapter_sha256=sha256(__file__),
                    state='RAM128 + live payload bytes + game over')
