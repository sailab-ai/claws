"""The world model as a batched Atari environment on one GPU, and the same environment in ALE.

Both give the policy the WM's state S (the target bytes of RAM128 ++ live payload ++ game over) after every agent
step, with the settings of the usual Atari PPO: 4 frames per agent step (no max-pooling: S is a state, not a
screen), no sticky actions, up to 30 no-op frames at the start, at most 27,000 agent steps (108k frames) per game.
Reward, game over and lives are ALE's definitions (readouts.py); in ALE the reward and game over are ALE's own.

WMEnv never runs ALE after construction. The world model's domain is the protocol's: frames from the first
input-active frame F onward (the first frame at which some legal action changes the next state; bank.py), with the
entry transition F -> F+1 excluded as in the skip1 evaluation. Before F no action changes anything, so frames 0..F
are one constant trajectory, and the entry transition is one next state per action; ALE computes both once at
construction (startup()). From frame F + 1 on the WM plays. Every episode starts from the standard episode start
(loadROM, reset_game) followed by 1 + (0..29) + 4 NOOP frames, as in ALEEnv.
"""
import multiprocessing as mp

import numpy as np
import torch

from claws.ale.state import Codec, episode_start
from claws.model.world_model import autocast, load
from claws.rl.models import MODELS, layout
from claws.rl.readouts import Readout
from claws.rl.traces import full_state, rom

MAX_STEPS = 27000
NOOP_MAX = 30
FRAMES = 4


def startup(game, cap=4096):
    """(S of frames 0..F under NOOP, S at frame F + 1 for each action at frame F, F): F = the first input-active frame.
    Each frame t >= 1 is tested by restoring its snapshot into the same warm instance and trying every action; the
    reset frame (t = 0) by one cold instance per action (Stella's frame-in-progress flag is not serialized)."""
    target, live, actions = layout(game)
    ale = episode_start(rom(game))
    codec = Codec(ale)
    traj = [full_state(ale, codec, live)]
    for t in range(cap):
        if t == 0:
            nxt = []
            for a in actions:
                cold = episode_start(rom(game))
                cold.act(a)
                nxt.append(full_state(cold, Codec(cold), live))
        else:
            snap, nxt = ale.cloneState(), []
            for a in actions:
                ale.restoreState(snap)
                ale.act(a)
                nxt.append(full_state(ale, codec, live))
            ale.restoreState(snap)
        nxt = np.stack(nxt)
        if (nxt != nxt[0]).any():
            return np.stack(traj)[:, target], nxt[:, target], t
        ale.act(actions[0])
        traj.append(full_state(ale, codec, live))
    raise RuntimeError(f'{game}: no input-active frame in the first {cap} frames')


class WMEnv:
    def __init__(self, game, n, device, seed=0, max_steps=MAX_STEPS, compile=True):
        self.game, self.n, self.device, self.max_steps = game, n, torch.device(device), max_steps
        torch.backends.cuda.matmul.allow_tf32 = False
        self.model, ck = load(MODELS[game][0], self.device, 'ema')
        self.profile = ck['config']['training']
        if ck['config']['condition_width']:
            raise SystemExit(f'{game}: the WM takes per-frame conditions')
        self.target, _, self.actions = layout(game)
        if list(ck['config']['interface']['target_indices']) != self.target:
            raise SystemExit(f'{game}: checkpoint and config.json disagree on the target bytes')
        self.readout = Readout(game, self.target)
        self.num_actions = len(self.actions)
        self.width = len(self.target)
        traj, entry, self.entry_frame = startup(game)
        self.traj = torch.tensor(traj, device=self.device)
        self.entry = torch.tensor(entry, device=self.device)
        self.no_cond = torch.zeros(n, 0, dtype=torch.uint8, device=self.device)
        compile = compile and self.device.type == "cuda"
        if compile:
            torch._dynamo.config.recompile_limit = torch._dynamo.config.cache_size_limit = 64  # one guard per layer
        self.fwd = torch.compile(self.model, dynamic=False) if compile else self.model
        self.start, self.start_frame, self.start_started = self._start_table()
        self.gen = torch.Generator(device=self.device).manual_seed(seed)
        self.state = self.traj[:1].expand(n, -1).clone()
        self.frame = torch.zeros(n, dtype=torch.long, device=self.device)
        self.steps = torch.zeros(n, dtype=torch.long, device=self.device)
        self.ret = torch.zeros(n, device=self.device)
        self.lives = torch.zeros(n, dtype=torch.long, device=self.device)
        self.started = torch.zeros(n, dtype=torch.bool, device=self.device)

    @torch.no_grad()
    def transition(self, s, a, model=None):
        with autocast(self.device, self.profile):
            return (model or self.fwd)(s, a, self.no_cond[:len(s)]).argmax(-1).to(torch.uint8)

    @torch.no_grad()
    def advance(self, s, frame, a, model=None):
        """Next S: the constant startup before the entry frame F, ALE's entry table at F, the WM after F."""
        nxt = self.transition(s, a, model)
        F = self.entry_frame
        nxt = torch.where((frame == F)[:, None], self.entry[a.long()], nxt)
        return torch.where((frame < F)[:, None], self.traj[(frame + 1).clamp(max=F)], nxt)

    @torch.no_grad()
    def _start_table(self):
        """S, frame and started flag after 1 + k + FRAMES NOOP frames from the episode start, k < NOOP_MAX."""
        s, frame = self.traj[:1], torch.zeros(1, dtype=torch.long, device=self.device)
        noop = torch.zeros(1, dtype=torch.uint8, device=self.device)
        started = self.readout.started(s)
        table, frames, flags = [], [], []
        for j in range(1, 1 + NOOP_MAX + FRAMES):
            s, frame = self.advance(s, frame, noop, self.model), frame + 1
            started |= self.readout.started(s)
            if (started & self.readout.terminal(s)).any():
                raise RuntimeError(f'{self.game}: the game ends during the no-op start')
            if j >= 1 + FRAMES:
                table.append(s[0])
                frames.append(frame[0])
                flags.append(started[0])
        return torch.stack(table), torch.stack(frames), torch.stack(flags)

    @torch.no_grad()
    def frames(self, idx, a, count):
        """count[i] frames of action a[i] for envs idx; frozen after a game over. -> (raw reward, game over)."""
        s, started, frame = self.state[idx], self.started[idx], self.frame[idx]
        rew = torch.zeros(len(idx), device=self.device)
        over = torch.zeros(len(idx), dtype=torch.bool, device=self.device)
        for j in range(int(count.max())):
            live = (count > j) & ~over
            nxt = self.advance(s, frame, a)
            rew += torch.where(live, self.readout.reward(s, nxt).float(), 0.)
            s = torch.where(live[:, None], nxt, s)
            frame = frame + live.long()
            started |= live & self.readout.started(s)
            over |= live & started & self.readout.terminal(s)
        self.state[idx], self.started[idx], self.frame[idx] = s, started, frame
        return rew, over

    def reset(self, idx=None, noops=None):
        idx = torch.arange(self.n, device=self.device) if idx is None else idx
        self.steps[idx], self.ret[idx] = 0, 0
        # 1 + (0..29) + FRAMES NOOP frames (start table)
        if noops is None:
            noops = torch.randint(0, NOOP_MAX, (len(idx),), generator=self.gen, device=self.device)
        noops = torch.as_tensor(noops, device=self.device)
        self.state[idx], self.started[idx] = self.start[noops], self.start_started[noops]
        self.frame[idx] = self.start_frame[noops]
        self.lives[idx] = self.readout.lives(self.state[idx])
        return self.state

    def step(self, actions):
        """-> (S, raw reward, life lost or game over, game over or time limit, finished [(env, return, steps)])."""
        idx = torch.arange(self.n, device=self.device)
        rew, over = self.frames(idx, actions.to(self.device, torch.uint8), torch.full((self.n,), FRAMES,
                                                                                         device=self.device))
        self.ret += rew
        self.steps += 1
        lives = self.readout.lives(self.state)
        lost = lives < self.lives
        self.lives = lives
        end = over | (self.steps >= self.max_steps)
        finished = [(i, float(self.ret[i]), int(self.steps[i])) for i in end.nonzero().flatten().tolist()]
        if end.any():
            self.reset(end.nonzero().flatten())
        return self.state, rew, lost | end, end, finished


# ---- ALE (subprocesses) -------------------------------------------------------------------------------------------
def _worker(conn, game, seeds, max_steps, pixels=False):
    target, live, actions = layout(game)
    if pixels:  # the max of the last two frames' grayscale screens (pixels.py), one per env
        from claws.rl.pixels import GRAY_NP
    envs = []
    for s in seeds:
        ale = episode_start(rom(game), s)
        envs.append(dict(ale=ale, codec=Codec(ale), rng=np.random.default_rng(s), ret=0., steps=0, lives=0))

    def obs(e):
        return full_state(e['ale'], e['codec'], live)

    def act(e, a):
        r = e['ale'].act(a)
        if pixels:
            e['scr'] = [e['scr'][-1], GRAY_NP[e['ale'].getScreen()]]
        return r

    def reset(e):
        e['ale'] = episode_start(rom(game), int(e['rng'].integers(1 << 30)))
        e['ret'], e['steps'], e['scr'] = 0., 0, [None, None]
        for _ in range(1 + int(e['rng'].integers(NOOP_MAX)) + FRAMES):
            act(e, actions[0])
        e['lives'] = e['ale'].lives()
        return obs(e)

    def screen(e):
        return np.maximum(e['scr'][0], e['scr'][1]) if pixels else None

    while True:
        cmd, data = conn.recv()
        if cmd == 'reset':
            conn.send([(reset(e)[target], screen(e)) for e in envs])
        elif cmd == 'step':
            out = []
            for e, a in zip(envs, data):
                r = 0
                for _ in range(FRAMES):
                    r += act(e, actions[int(a)])
                    if e['ale'].game_over():
                        break
                full = obs(e)
                e['ret'] += r
                e['steps'] += 1
                lives = e['ale'].lives()
                lost = lives < e['lives']
                e['lives'] = lives
                end = e['ale'].game_over() or e['steps'] >= max_steps
                fin = (e['ret'], e['steps']) if end else None
                s = reset(e) if end else full
                out.append((s[target], r, lost or end, end, fin, full, screen(e)))
            conn.send(out)
        elif cmd == 'close':
            return


class ALEEnv:
    """n ALE games over `workers` processes, same interface as WMEnv (tensors on `device`). step() also returns the
    full state before any reset (full[i]) for readout checks."""

    def __init__(self, game, n, device, seed=0, workers=16, max_steps=MAX_STEPS, pixels=False):
        self.game, self.n, self.device = game, n, torch.device(device)
        workers = min(n, workers)
        self.target, _, self.actions = layout(game)
        self.num_actions, self.width = len(self.actions), len(self.target)
        ctx = mp.get_context('spawn')
        seeds = np.array_split((np.arange(n) + 100_003 * (seed + 1)) % (1 << 30), workers)
        self.pipes, self.procs = [], []
        for sd in seeds:
            a, b = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(b, game, sd.tolist(), max_steps, pixels), daemon=True)
            p.start()
            self.pipes.append(a)
            self.procs.append(p)
        self.split = np.cumsum([len(s) for s in seeds])[:-1]

    def reset(self):
        for p in self.pipes:
            p.send(('reset', None))
        out = [o for p in self.pipes for o in p.recv()]
        self.screens = np.stack([o[1] for o in out]) if out[0][1] is not None else None
        return torch.tensor(np.stack([o[0] for o in out]), device=self.device)

    def step(self, actions):
        a = np.split(actions.cpu().numpy(), self.split)
        for p, x in zip(self.pipes, a):
            p.send(('step', x))
        out = [o for p in self.pipes for o in p.recv()]
        s = torch.tensor(np.stack([o[0] for o in out]), device=self.device)
        rew = torch.tensor([o[1] for o in out], dtype=torch.float32, device=self.device)
        done = torch.tensor([o[2] for o in out], device=self.device)
        end = torch.tensor([o[3] for o in out], device=self.device)
        finished = [(i, *o[4]) for i, o in enumerate(out) if o[4] is not None]
        self.full = np.stack([o[5] for o in out])
        self.screens = np.stack([o[6] for o in out]) if out[0][6] is not None else None
        return s, rew, done, end, finished

    def close(self):
        for p in self.pipes:
            p.send(('close', None))
            p.close()
        for proc in self.procs:
            proc.join()
