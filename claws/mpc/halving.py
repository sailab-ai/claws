"""Successive-halving MPC: a dense near search, a long horizon for the few best candidates, and the
previous best trajectory (incumbent) kept almost for free.

Round 0 simulates every candidate (held actions, random macros, parts candidates; or, for parts that use beam
search, the final beam) for `horizon` frames from the root. Each later round keeps the best 1/`keep` (at least one),
drops RAM duplicates at the same time offset, doubles the horizon and continues only the survivors, up to `max_horizon`. Far frames need no fine
search: survivors continue with the incumbent's actions at the same time offsets (so challenger and incumbent
share a far policy and differ near the root); without an incumbent, a held candidate keeps its action, a macro
candidate keeps drawing macros from its own seed, others hold their last action.

The incumbent is the previous call's winner. The simulator is exact and deterministic, so once its first
`commit` frames are executed, the rest of its simulation is still valid: it is shifted and only extended by
`commit` frames at its end. It competes at every round with its cached value at the same horizon, and a new
candidate replaces it only by scoring at least as well at the horizon reached.

Options: mutants = round-0 copies of the incumbent with one near segment (skip..macro frames, inside the first
`horizon` frames) replaced by a random held action (local refinement around the current best plan); lazy = when
the incumbent loses no life within the trusted window, run the full search only every `lazy` calls (the other
calls just extend and follow the incumbent).
Compute savings: snap_every = snapshots every k frames (on a clock shared by all roots); a mutant starts at the
incumbent's snapshot before its segment and, once its machine state equals the incumbent's at a snapshot after the
segment, copies the incumbent's rest. cut_dead = with a safe incumbent, a candidate stops at its first trusted
death. skip_idle = no search while every action gives the same state after `commit` frames. first = round-0
length (the better 1/first_keep continue to `horizon`). explore_every = held actions, macros and parts candidates
(or the beam) only every k-th call or when the incumbent loses a trusted life; mutants every call.

Value at horizon h: per-frame value of planner.UnifiedMPC (reward, parts credit and progress) minus
BIG * (2 - t / max_horizon) for each life lost or game over at frame t <= trust (survival first, later is
better) and far_death for later ones (crude far continuation, see planner.trust),
plus BIG / 2 * (2 - t / max_horizon) for leaving the spec's scope (the declared end of the domain).
"""
import copy
import random
from collections import deque

import numpy as np

from ..ale.state import payload

BIG = 1e9


class Track:
    """One candidate trajectory from the current root: actions, cumulative value per frame, events, end state."""
    __slots__ = ('acts', 'cum', 'rams', 'deaths', 'over', 'scope', 'snap', 'compact', 'commit_state', 'kind', 'rng',
                 'snaps', 'base', 'rejoin', 'cut', 'plan')

    def __init__(self, kind, rng=None):
        self.acts, self.cum, self.rams, self.deaths = [], [0.0], [], []
        self.over = self.scope = None  # frame offset of game over / scope exit
        self.snap = None          # (ALE state, RAM, lives, progress, controller) at the end of the track
        self.compact = None       # full compact state (RAM + live bytes + game over) at the end
        self.commit_state = None  # full compact state after the first `commit` frames
        self.kind, self.rng = kind, rng
        self.snaps = {}           # frame offset -> snap (every snap_every frames), where mutants start
        self.base, self.rejoin = None, None  # a mutant's incumbent, and the frame from which their actions agree
        self.cut = False          # stopped at a trusted death: it cannot beat the (safe) incumbent
        self.plan = ()            # round-0 actions (up to the near horizon), run in pieces when first < horizon

    @property
    def length(self):
        return len(self.cum) - 1

    @property
    def ended(self):
        return self.over is not None or self.scope is not None or self.cut


class HalvingPlan:
    def __init__(self, mpc, cfg):
        self.mpc = mpc
        self.max_horizon = cfg.get('max_horizon', 2048)
        self.keep = cfg.get('keep', 4)
        self.incumbent = None
        self.mutants = cfg.get('mutants', 0)
        self.lazy = cfg.get('lazy', 1)
        self.idle = 0
        self.explore_every = cfg.get('explore_every', 1)
        self.snap_every = cfg.get('snap_every', 0)
        self.since_explore = 0
        self.cut_dead = cfg.get('cut_dead', False)
        self.cutting = False  # set during a call whose incumbent loses nothing within the trusted window
        self.first = min(cfg.get('first', mpc.horizon), mpc.horizon)  # round 0; survivors (1/first_keep) go on to horizon
        self.first_keep = cfg.get('first_keep', 2)
        self.skip_idle = cfg.get('skip_idle', False)  # no search while no action changes the next `commit` frames
        # Parts controller (planner.controller): `lead` frames of a held action, then the controller, closed-loop.
        self.lead = cfg.get('lead', 8)
        self.root_ctl = None  # (controller, RAM history) after the last committed frames, for the next root
        self.clock = 0  # frames committed so far: snapshots sit at the same absolute frames for every root

    # ---- simulation ---------------------------------------------------------------------------
    def _next_actions(self, track, n, incumbent=None):
        mpc = self.mpc
        planned = list(track.plan[track.length:track.length + n])  # the rest of its round-0 actions first
        at, n, last = track.length + len(planned), n - len(planned), (planned or track.acts)[-1:]
        if n <= 0:
            return planned
        if mpc.controller and (track.kind != 'macro' or at >= mpc.horizon):
            return planned + [None] * n  # the controller continues every track on its own state
        if incumbent is not None and at >= mpc.horizon:
            tail = incumbent.acts[at:at + n]
            return planned + tail + (tail[-1:] or last) * (n - len(tail))
        if track.kind == 'macro':
            seq = []
            while len(seq) < n:
                seq += [track.rng.choice(mpc.adapter.actions)] * (track.rng.randint(1, max(1, mpc.macro // mpc.skip)) * mpc.skip)
            return planned + seq[:n]
        return planned + last * n

    def _run(self, ale, track, actions):
        """Continue `track` from its end snapshot with `actions` (stops at game over or scope exit)."""
        mpc = self.mpc
        state, ram, lives, prog, ctl = track.snap
        ale.restoreState(state)
        if ctl is not None:  # a private copy: snapshots (and the root) are shared between tracks
            ctl, history = copy.deepcopy(ctl[0]), deque(ctl[1], maxlen=mpc.history)
        if not track.rams:
            track.rams.append(ram)
        if self.snap_every and not track.snaps:
            track.snaps[track.length] = track.snap
        value = track.cum[-1]
        for action in actions:
            t = track.length + 1
            mpc.t = t - 1
            if ctl is not None:
                # Called on every frame, so its state depends only on the root controller and the RAM path.
                chosen = ctl.act(history)
                action = chosen if action is None else action
            v, ram, now, prog, ends = mpc._frame(ale, action, ram, lives, prog, penalize=False)
            if ctl is not None:
                history.append(ram)
            value += v
            track.acts.append(action)
            track.cum.append(value)
            track.rams.append(ram)
            if lives is not None and now < lives:
                track.deaths.append(t)
                if self.cutting and t <= mpc.trust:
                    track.cut = True
            lives = now
            if t == mpc.commit:
                track.commit_state = self._compact(ale)
            if self.snap_every and (self.clock + t) % self.snap_every == 0:
                track.snaps[t] = (ale.cloneState(), ram, now, prog,
                                  None if ctl is None else (copy.deepcopy(ctl), tuple(history)))
                if track.base is not None and t >= track.rejoin and self._rejoined(track, t):
                    return
            if ends:
                if ale.game_over():
                    track.over = t
                else:
                    track.scope = t
                break
            if track.cut:
                break
        track.snap = (ale.cloneState(), ram, lives, prog, None if ctl is None else (ctl, tuple(history)))
        track.compact = self._compact(ale)

    def _rejoined(self, track, t):
        """A mutant whose full machine state equals its incumbent's at frame t (after the mutated segment, so
        the actions agree from here on) continues exactly like the incumbent: copy the rest instead of simulating."""
        base = track.base
        mine, theirs = track.snaps[t], base.snaps.get(t)
        if theirs is None or not np.array_equal(mine[1], theirs[1]) \
                or mine[0].__getstate__()[0] != theirs[0].__getstate__()[0]:
            return False
        shift = track.cum[t] - base.cum[t]
        track.acts += base.acts[t:]
        track.cum += [v + shift for v in base.cum[t + 1:]]
        track.rams += base.rams[t + 1:]
        track.deaths += [d for d in base.deaths if d > t]
        track.over, track.scope = base.over, base.scope
        track.snaps.update((k, v) for k, v in base.snaps.items() if k > t)
        track.snap, track.compact = base.snap, base.compact
        track.base = None
        return True

    def _compact(self, ale):
        return self.mpc.adapter._compact(payload(ale), ale.game_over())

    def _score(self, track, h):
        h = min(h, track.length)
        total = track.cum[h]
        for d in track.deaths:
            if d <= h:
                total -= self._death(d)
        if track.over is not None and track.over <= h:
            total -= self._death(track.over)
        if track.scope is not None and track.scope <= h:
            total += BIG / 2 * (2 - track.scope / self.max_horizon)
        return total

    def _death(self, t):
        mpc = self.mpc
        return mpc.far_death if t > mpc.trust else BIG * (2 - t / self.max_horizon)

    # ---- incumbent -----------------------------------------------------------------------------
    def _shift_incumbent(self, ale, root_state):
        inc, c = self.incumbent, self.mpc.commit
        if inc is None or inc.commit_state is None or not np.array_equal(inc.commit_state, root_state):
            return None
        if inc.length < c or (inc.over is not None and inc.over <= c):
            return None
        new = Track('incumbent')
        base = inc.cum[c]
        new.acts = inc.acts[c:]
        # Frame t of the old track was discounted by gamma^(t-1) from the old root; from the new root it is
        # frame t - c, so the remaining values are rescaled by gamma^-c.
        scale = self.mpc.discount ** -c
        new.cum = [(v - base) * scale for v in inc.cum[c:]]
        new.rams = inc.rams[c:]
        new.deaths = [d - c for d in inc.deaths if d > c]
        new.over = None if inc.over is None else inc.over - c
        new.scope = None if inc.scope is None else inc.scope - c
        new.snap, new.compact = inc.snap, inc.compact
        new.snaps = {t - c: s for t, s in inc.snaps.items() if t >= c}
        new.commit_state = None  # recomputed in _commit() only if the incumbent wins again
        if not new.ended:
            self._run(ale, new, self._next_actions(new, max(0, self.max_horizon - new.length)))
        return new

    # ---- one call --------------------------------------------------------------------------------
    def plan(self, ale, root, root_ram, rng, state=None):
        mpc, c = self.mpc, self.mpc.commit
        lives, prog = mpc._root(root_ram)
        self.clock += c
        incumbent = self._shift_incumbent(ale, state)
        root_ctl = None
        if mpc.controller:  # carried along the executed frames; a fresh controller after a discontinuity
            root_ctl = self.root_ctl if incumbent is not None else (mpc.controller(mpc.adapter.actions), (root_ram,))
        self.root_ctl = root_ctl
        if incumbent is not None and self.lazy > 1 and self.idle < self.lazy - 1 \
                and not any(d <= mpc.trust for d in incumbent.deaths) \
                and (incumbent.over is None or incumbent.over > mpc.trust):
            self.idle += 1
            return self._commit(ale, root, incumbent)
        self.idle = 0
        if self.skip_idle and incumbent is not None and self._input_idle(ale, root):
            # Every action leads to the same state after `commit` frames: a search now is the same search as
            # one `commit` frames later (which sees further), so follow the incumbent.
            return self._commit(ale, root, incumbent)
        danger = incumbent is not None and (any(d <= mpc.trust for d in incumbent.deaths)
                                            or incumbent.over is not None and incumbent.over <= mpc.trust)
        # Without an incumbent long enough for mutants there is nothing else to search.
        explore = incumbent is None or incumbent.length < mpc.horizon or not self.mutants or danger \
            or self.since_explore >= self.explore_every - 1
        self.since_explore = 0 if explore else self.since_explore + 1
        self.cutting = self.cut_dead and incumbent is not None and not danger
        seqs = []
        if explore and mpc.beam_width:  # the parts' own near search: its final beam is the round-0 candidate set
            seqs = [('beam', tuple(seq)) for seq in mpc._beam(ale, root, root_ram, rng)]
        elif explore and mpc.controller:  # each action for `lead` frames, then the controller; and the controller alone
            seqs = [('lead', (a,) * self.lead + (None,) * (mpc.horizon - self.lead)) for a in mpc.adapter.actions]
            seqs += [('controller', (None,) * mpc.horizon)]
            seqs += [('macro', None) for _ in range(mpc.random)]
        elif explore:
            seqs = [('hold', (a,) * mpc.horizon) for a in mpc.adapter.actions]
            seqs += [('macro', None) for _ in range(mpc.random)]
        if incumbent is not None:
            for _ in range(self.mutants):
                acts = list(incumbent.acts[:mpc.horizon])
                if len(acts) < mpc.horizon:
                    break
                n = rng.randint(max(1, mpc.skip), max(mpc.skip, mpc.macro))
                i = rng.randint(0, max(0, mpc.horizon - n))
                acts[i:i + n] = [rng.choice(mpc.adapter.actions)] * n
                if mpc.controller:  # after the segment the controller drives, so it need not rejoin the incumbent
                    acts[i + n:] = [None] * (mpc.horizon - i - n)
                seqs.append(('mutant', tuple(acts[:mpc.horizon]), i, i + n))
        if explore and mpc.hook and not mpc.beam_width:
            seqs += [('hook', tuple(int(a) for a in s)) for s in mpc.hook(root_ram, mpc.adapter.actions, mpc.horizon, rng)]
        rng.shuffle(seqs)  # equal scores are then broken at random (sorting and max keep this order)
        tracks = []
        for kind, seq, *branch in seqs:
            track = Track(kind, random.Random(rng.getrandbits(64)) if kind == 'macro' else None)
            track.snap = (root, root_ram, lives, prog, root_ctl)
            if seq is None:
                seq = self._next_actions(track, mpc.horizon)
            track.plan = tuple(seq)
            start = 0
            if branch and self.snap_every:
                start = self._copy_prefix(track, incumbent, branch[0])
                if not mpc.controller:
                    track.base, track.rejoin = incumbent, branch[1]
            self._run(ale, track, list(seq[start:self.first]))
            tracks.append(track)
        h = self.first
        while True:
            if h >= self.max_horizon or len(tracks) <= 1 and incumbent is None:
                break
            # Drop duplicates (same full state at the same horizon and the same planned actions), keep the best.
            ranked = sorted(tracks, key=lambda t: -self._score(t, h))
            seen, unique = set(), []
            for t in ranked:
                n = min(h, t.length)
                key = (n, t.compact.tobytes(), t.plan[n:])  # full state: RAM and live hardware bytes
                if key not in seen:
                    seen.add(key)
                    unique.append(t)
            keep = self.first_keep if h < mpc.horizon else self.keep
            tracks = unique[:max(1, -(-len(unique) // keep))]
            if incumbent is not None and len(tracks) == 1 and self._score(tracks[0], h) < self._score(incumbent, h) - BIG / 2:
                break  # the last challenger already loses a life the incumbent keeps
            h = min(2 * h, mpc.horizon) if h < mpc.horizon else 2 * h
            for t in tracks:
                if not t.ended and t.length < h:
                    self._run(ale, t, self._next_actions(t, min(h, self.max_horizon) - t.length, incumbent))
        self.cutting = False
        h = min(h, self.max_horizon)
        best = max(tracks, key=lambda t: self._score(t, h))
        if incumbent is not None and self._score(incumbent, h) >= self._score(best, h):
            best = incumbent
        if best is not incumbent and not best.ended and best.length < self.max_horizon:
            self._run(ale, best, self._next_actions(best, self.max_horizon - best.length, incumbent))
        return self._commit(ale, root, best)

    def _input_idle(self, ale, root):
        """Every held action gives the same full machine state after `commit` frames (RAM compared first, so an
        active root usually costs two or three short runs)."""
        mpc, ref = self.mpc, None
        for a in mpc.adapter.actions:
            ale.restoreState(root)
            for _ in range(mpc.commit):
                ale.act(a)
            mpc.planned_frames += mpc.commit
            ram = bytes(ale.getRAM())
            if ref is None:
                ref = (ram, payload(ale))
            elif ram != ref[0] or payload(ale) != ref[1]:
                return False
        return True

    def _copy_prefix(self, track, inc, i):
        """Start a mutant that branches from the incumbent at frame i at the incumbent's latest snapshot <= i
        (the frames before it are the incumbent's, already simulated); returns that offset."""
        j = max((k for k in inc.snaps if k <= i), default=0)
        if j == 0:
            return 0
        track.acts, track.cum, track.rams = inc.acts[:j], inc.cum[:j + 1], inc.rams[:j + 1]
        track.deaths = [d for d in inc.deaths if d <= j]
        track.snaps = {k: s for k, s in inc.snaps.items() if k <= j}
        track.snap = inc.snaps[j]
        return j

    def _commit(self, ale, root, best):
        c = self.mpc.commit
        if best.commit_state is None and best.length >= c:
            ale.restoreState(root)
            for a in best.acts[:c]:
                ale.act(a)
            best.commit_state = self._compact(ale)
        if self.mpc.controller and self.root_ctl is not None:
            # The controller state after the committed frames: replay its calls along the winner's RAM path.
            ctl, history = copy.deepcopy(self.root_ctl[0]), deque(self.root_ctl[1], maxlen=self.mpc.history)
            for ram in best.rams[1:c + 1]:
                ctl.act(history)
                history.append(ram)
            self.root_ctl = (ctl, tuple(history))
        self.incumbent = best
        acts = best.acts[:c]
        return acts + [acts[-1] if acts else self.mpc.adapter.actions[0]] * (c - len(acts))
