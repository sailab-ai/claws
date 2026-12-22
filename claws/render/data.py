"""Exact (state, screen) pairs for a renderer: natural and counterfactual.

ALE draws the screen of frame t+1 while it steps from state t to state t+1. A pair is (state t+1, that screen),
both read from one emulator step. A pair never comes from writing RAM into a running game:
  * setRAM changes only RAM. The CPU, TIA and cartridge bank stay as the emulator left them, so the drawn frame
    belongs to neither state.
  * Even the dynamics-exact compact state of claws.ale is not enough. Some TIA registers are kept across frames
    and change only pixels, never RAM, so the live-field audit drops them. A spec lists them as screen_live; they
    are found by `python -m claws.ale.repair --screen`.
Renderer state = RAM128 + the values at `fields` (the game's live offsets and screen_live, sorted). The model reads
only the spec's `input` columns of it: the bytes that change the screen (claws.render.scan --write).

Natural pairs: whole traces replayed from the standard episode start (loadROM, reset_game) in one ALE. Traces are
'actions' + 'states' (python -m claws.mpc.play) or a study's bank sources ('raw_actions' + 'full_states').
Counterfactual pairs:
  1. Take a natural state t >= 1 of a train trace.
  2. Resample each pixel byte with probability p, uniformly over the values that byte takes in the train traces.
     --p 1 resamples every pixel byte (uniform sampling); by default p ~ U(0, 1) per sample.
     Then, for each group of coupled bytes in the spec (bytes the game keeps equal), with probability 1/2 copy the
     value of a random member to every member whose natural values include it.
  3. Rebuild the state into the warm template and step it 2-5 frames with random legal actions. The last step
     gives the pair.
  4. Reject the sample (and draw a new one) if, after the last step, a sanity byte leaves its natural values.
Resampling breaks the natural correlations between bytes.

Why at least 2 frames: a byte can be read while the frame is drawn and then overwritten later in the same frame.
After one step from a resampled state, its effect is in the screen but not in the next state, so equal states get
different screens. After one full emulated frame, every byte was written by the game itself, as in natural play.
Why the sanity check: some resampled values (pointers, stack) send the game off its normal code path. Torn frames
and wiped RAM follow. Sanity bytes are the CPU, RIOT (timer), System and cartridge
snapshot bytes with at most 8 values when unperturbed natural train states go through the same path (rebuild, step
2-5 frames): the CPU registers at the frame boundary, the bank, the timer. The reference uses that path, not the
natural replay, because a few timer fields always differ between the two. TIA bytes are not used: TIA registers
hold colors and graphics, which take new values legitimately when pixel bytes are resampled.

  python -m claws.render.data --game qbert --traces 'DIR/qbert_*.npz' --test 7 --counterfactual 600000 --out DIR

prep.npz holds what sampling needs (bases, support, sanity bytes), so claws.render.stream can draw fresh pairs
during training instead of from disk.
"""
import argparse
import glob
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

from ..ale import load_game
from ..ale.state import episode_start, payload, reconstruct
from ..utils import seed_int, sha256

SPECS = Path(__file__).resolve().parent / 'specs'
H, W = 210, 160


class RenderSim:
    def __init__(self, name):
        self.name = name
        self.spec = json.loads((SPECS / f'{name}.json').read_text())
        self.game = load_game(name)
        self.rom = self.game.spec['rom']
        self.fields = sorted(set(self.game.live) | {int(i) for i in self.spec['screen_live']})
        self.width = 128 + len(self.fields)
        self.pixel_bytes = [int(i) for i in self.spec.get('pixel_bytes', [])]
        self.coupled = [[int(i) for i in g] for g in self.spec.get('coupled_bytes', [])]
        self.input = [int(i) for i in self.spec['input']] if 'input' in self.spec else list(range(self.width))
        self._codec = self.game._codec
        self._ale = None

    def compact(self, ale):
        words = np.frombuffer(payload(ale), 'u1')
        return np.r_[words[self._codec.ram_bytes], words[self.fields]].astype('u1')

    def natural(self, actions):
        """Replay from the episode start: states[t] for t = 0..T, screens[t] drawn while stepping into t (screens[0] is 0)."""
        ale = episode_start(self.rom)
        states = np.zeros((len(actions) + 1, self.width), 'u1')
        screens = np.zeros((len(actions) + 1, H, W), 'u1')
        states[0] = self.compact(ale)
        for t, a in enumerate(actions):
            ale.act(int(a))
            states[t + 1], screens[t + 1] = self.compact(ale), ale.getScreen()
        return states, screens

    def step(self, state, actions, sane=None, prev=False):
        """Rebuild a state (t >= 1, never the reset frame) in the warm template with the simulator's canonical restore
        (claws.ale.game: template, one NOOP frame, then the state), act each action: last (state, screen) and
        whether the sanity bytes (offsets, allowed[offset, value]) of the last state are natural."""
        self._ale = self.game._warm()
        self.game._canonical(self._ale, reconstruct(self.game._template, self._codec, self.fields, state))
        pre = None
        for j, a in enumerate(actions):
            if prev and j == len(actions) - 1:
                pre = self.compact(self._ale)  # the state the last frame is drawn from
            self._ale.act(int(a))
        ok = True
        if sane is not None:
            offsets, allowed = sane
            ok = bool(allowed[np.arange(len(offsets)), self.payload()[offsets]].all())
        if prev:
            return self.compact(self._ale), self._ale.getScreen(), ok, pre
        return self.compact(self._ale), self._ale.getScreen(), ok

    def payload(self):
        return np.frombuffer(payload(self._ale), 'u1')

    def rgb(self):
        """The current screen as palette indices and RGB (to build the palette)."""
        return self._ale.getScreen(), self._ale.getScreenRGB()


def palette_update(lut, seen, idx, rgb):
    new = np.setdiff1d(np.unique(idx), np.flatnonzero(seen))
    for i in new:
        y, x = np.argwhere(idx == i)[0]
        lut[i], seen[i] = rgb[y, x], True


# ---- natural ------------------------------------------------------------------------------------------------
def natural_job(job):
    name, path = job
    sim = RenderSim(name)
    z = np.load(path)
    actions = z['actions'] if 'actions' in z.files else z['raw_actions']
    recorded = z['states'] if 'states' in z.files else z['full_states']
    over = np.flatnonzero(recorded[:, -1])
    end = int(over[0]) if len(over) else len(actions)  # the adapter absorbs after game over / scope exit
    states, screens = sim.natural(actions[:end])
    # The pairs come from this free replay, so its RAM must be the recorded game's. Live fields are only compared
    # (recorded with this spec): a field the recorder's per-frame restore sets (Pong ALE+0) differs in free play.
    agree = np.array_equal(states[:, :128], recorded[:end + 1, :128])
    live_mismatch = None
    if recorded.shape[1] == 128 + len(sim.game.live) + 1:
        live = [sim.fields.index(o) for o in sim.game.live]
        live_mismatch = int((states[:, 128:][:, live] != recorded[:end + 1, 128:-1]).any(1).sum())
    # palette from one ALE replay of the first frames (getScreenRGB of the same frames)
    ale, lut, seen = episode_start(sim.rom), np.zeros((256, 3), 'u1'), np.zeros(256, bool)
    for t, a in enumerate(actions[:end]):
        ale.act(int(a))
        if t % 97 == 0:
            palette_update(lut, seen, ale.getScreen(), ale.getScreenRGB())
    return dict(path=str(path), frames=end, agree=bool(agree), states=states, screens=screens, lut=lut, seen=seen,
                over=recorded[:, -1].copy(), live_mismatch=live_mismatch)


# ---- counterfactual -------------------------------------------------------------------------------------------
G = {}  # bases, support, actions, out paths; set before forking


def sample(sim, rng, bases, support, sane, p=None, max_tries=1000, couple=True, prev=False):
    """One counterfactual pair: (state, screen, base row, frames stepped, resampled mask, rejected tries).
    couple=False (with p=0): the natural base as it is, only stepped (a near-natural sample). prev: also return the
    state before the last stepped frame (appended)."""
    legal = np.asarray(sim.game.actions)
    P = len(sim.pixel_bytes)
    for tries in range(max_tries):
        b = int(rng.integers(len(bases)))
        s = bases[b].copy()
        mask = rng.random(P) < (rng.random() if p is None else p)
        for m in np.flatnonzero(mask):
            vals = support[m]
            s[sim.pixel_bytes[m]] = vals[rng.integers(len(vals))]
        for group in (sim.coupled if couple else ()):
            if rng.random() < .5:
                v = s[group[rng.integers(len(group))]]
                for b in group:
                    if v in support[sim.pixel_bytes.index(b)]:
                        s[b] = v
        k = int(rng.integers(2, 6))
        out = sim.step(s, rng.choice(legal, k), sane, prev=prev)
        if out[2]:
            return (out[0], out[1], b, k, mask, tries) + ((out[3],) if prev else ())
    raise RuntimeError(f'{sim.name}: sanity check rejects almost every counterfactual sample')


def counterfactual_job(job):
    name, split, start, count = job
    sim = RenderSim(name)
    bases, support = G[split]['bases'], G['support']
    states = np.load(G[split]['states'], mmap_mode='r+')
    screens = np.load(G[split]['screens'], mmap_mode='r+')
    info = np.load(G[split]['info'], mmap_mode='r+')
    masks = np.load(G[split]['mask'], mmap_mode='r+')
    rng = np.random.default_rng(seed_int('render-cf', name, split, start))
    lut, seen = np.zeros((256, 3), 'u1'), np.zeros(256, bool)
    rejected = 0
    for j in range(count):
        nxt, scr, b, k, mask, tries = sample(sim, rng, bases, support, G['sane'], G['p'])
        rejected += tries
        states[start + j], screens[start + j] = nxt, scr
        info[start + j], masks[start + j] = (b, k), mask
        if not seen[np.unique(scr)].all():
            palette_update(lut, seen, *sim.rgb())
    for m in (states, screens, info, masks):
        m.flush()
    return lut, seen, rejected


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--game', required=True)
    p.add_argument('--traces', required=True, help='glob of trace npz files from reset (actions, states)')
    p.add_argument('--test', type=int, nargs='+', default=[7], help='indices (in sorted order) of held-out traces')
    p.add_argument('--counterfactual', type=int, default=600000, help='train counterfactual pairs')
    p.add_argument('--test-counterfactual', type=int, default=20000)
    p.add_argument('--p', type=float, help='resampling probability of each pixel byte (default: U(0, 1) per sample)')
    p.add_argument('--chunk', type=int, default=2000)
    p.add_argument('--workers', type=int, default=48)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sim = RenderSim(a.game)
    files = sorted(glob.glob(a.traces))
    if not files or not set(a.test) < set(range(len(files))):
        p.error('Choose at least one held-out trace and leave at least one training trace')
    t0 = time.time()
    ctx = mp.get_context('fork')
    with ctx.Pool(min(a.workers, len(files))) as pool:
        rows = pool.map(natural_job, [(a.game, f) for f in files], chunksize=1)
    lut, seen = np.zeros((256, 3), 'u1'), np.zeros(256, bool)
    splits = {}
    for i, r in enumerate(rows):
        if not r['agree']:
            raise RuntimeError(f"{r['path']}: replay differs from the recorded trace")
        lut[r['seen']] = r['lut'][r['seen']]
        seen |= r['seen']
        split = 'test' if i in a.test else 'train'
        splits.setdefault(split, []).append(r)
    meta = dict(game=a.game, rom=sim.rom, width=sim.width, fields=sim.fields, pixel_bytes=sim.pixel_bytes, input=sim.input,
                spec_sha256=sha256(SPECS / f'{a.game}.json'), data_sha256=sha256(__file__),
                pair='(state t+1, screen drawn while stepping t -> t+1)', traces={})
    for split, rs in splits.items():
        # pairs t = 1..T of each trace (the reset frame has no drawn screen of its own)
        np.save(out / f'{split}_natural_states.npy', np.concatenate([r['states'][1:] for r in rs]))
        np.save(out / f'{split}_natural_screens.npy', np.concatenate([r['screens'][1:] for r in rs]))
        meta['traces'][split] = [dict(path=r['path'], frames=r['frames'], live_mismatch_frames=r['live_mismatch'])
                                 for r in rs]
    print(f'natural: {sum(r["frames"] for r in rows)} frames in {time.time() - t0:.0f}s', flush=True)

    def reference(split, n, seed):
        bases = np.concatenate([r['states'][1:r['frames']] for r in splits[split]])
        rng, out = np.random.default_rng(seed), []
        if len(bases) < n:
            raise ValueError(f'{split} needs at least {n} reference frames, got {len(bases)}. '
                             'Collect longer traces or add more episodes.')
        for b in rng.choice(len(bases), n, replace=False):
            sim.step(bases[b], rng.choice(sim.game.actions, int(rng.integers(2, 6))))
            out.append(sim.payload().copy())
        return np.asarray(out)

    bodies = reference('train', 6000, 0)
    offsets = np.setdiff1d(np.flatnonzero([len(np.unique(c)) <= 8 for c in bodies.T]), sim._codec.ram_bytes)
    offsets = np.asarray([o for o in offsets if not sim._codec.label(int(o)).startswith(('TIA', 'ALE'))])
    allowed = np.zeros((len(offsets), 256), bool)
    for i, o in enumerate(offsets):
        allowed[i, np.unique(bodies[:, o])] = True
    G['sane'] = (offsets, allowed)
    held = reference('test', 2000, 1)
    meta['sanity'] = dict(bytes=len(offsets), fields=sorted({sim._codec.label(sim._codec.word(int(o))[0]) for o in offsets}),
                          test_natural_violations=float((~allowed[np.arange(len(offsets)), held[:, offsets]]).any(1).mean()))
    print('sanity', meta['sanity']['bytes'], 'bytes; held-out natural frames violating:',
          meta['sanity']['test_natural_violations'], flush=True)
    train_states = np.concatenate([r['states'][1:] for r in splits['train']])
    support = [np.unique(train_states[:, i]) for i in sim.pixel_bytes]
    meta['support'] = {str(i): v.tolist() for i, v in zip(sim.pixel_bytes, support)}
    meta['p'] = a.p
    G['support'], G['p'] = support, a.p
    supported = np.zeros((len(support), 256), bool)
    for m, v in enumerate(support):
        supported[m, v] = True
    bases = {}
    for split in splits:
        b = np.concatenate([r['states'][1:] for r in splits[split]])
        recorded_over = np.concatenate([r['over'][1:r['frames'] + 1] for r in splits[split]])
        bases[split] = b[recorded_over == 0]  # never start from a terminal frame
    np.savez(out / 'prep.npz', train_bases=bases['train'], test_bases=bases['test'], support=supported,
             sane_offsets=offsets, sane_allowed=allowed)
    jobs = []
    for split, n in (('train', a.counterfactual), ('test', a.test_counterfactual)):
        if not n:
            continue
        paths = {k: out / f'{split}_cf_{k}.npy' for k in ('states', 'screens', 'info', 'mask')}
        np.lib.format.open_memmap(paths['states'], 'w+', 'u1', (n, sim.width))
        np.lib.format.open_memmap(paths['screens'], 'w+', 'u1', (n, H, W))
        np.lib.format.open_memmap(paths['info'], 'w+', 'u4', (n, 2))  # base row, frames stepped
        np.lib.format.open_memmap(paths['mask'], 'w+', 'u1', (n, len(sim.pixel_bytes)))  # resampled pixel bytes
        G[split] = dict(bases=bases[split], **{k: str(v) for k, v in paths.items()})
        jobs += [(a.game, split, s, min(a.chunk, n - s)) for s in range(0, n, a.chunk)]
    t0, rejected = time.time(), 0
    with ctx.Pool(a.workers) as pool:
        for i, (l, s, r) in enumerate(pool.imap_unordered(counterfactual_job, jobs)):
            lut[s] = l[s]
            seen |= s
            rejected += r
            if i % 50 == 0:
                print(f'counterfactual chunks {i + 1}/{len(jobs)} {time.time() - t0:.0f}s rejected {rejected}', flush=True)
    meta['counterfactual_rejected'] = rejected
    meta['palette'] = {str(i): lut[i].tolist() for i in np.flatnonzero(seen)}
    (out / 'meta.json').write_text(json.dumps(meta, indent=1))
    print('done', flush=True)


if __name__ == '__main__':
    main()
