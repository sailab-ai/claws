"""Fresh counterfactual pairs during training, never stored: every batch is new data.

Each DataLoader worker owns one ALE and draws whole batches with data.sample() from prep.npz (written by
claws.render.data): natural train bases, the natural values of each pixel byte, the sanity bytes. With p = 1
every pixel byte is resampled uniformly over its natural values (uniform sampling); with p = None each sample draws
its own p ~ U(0, 1) (data.sample), so samples range from near-natural to uniform.

Hard regions (hard=(states, count), shared-memory tensors filled by the trainer with the post-states of samples it
still draws wrong): with probability hard_frac a sample starts from one of those states instead of a natural base and
resamples each pixel byte with probability hard_p, so it is a new sample near a hard one. No sample is reused.

Near-natural share: with probability natural_frac (of the non-hard samples) a natural base is only stepped 2-5 random
frames, with no byte resampled and no coupled group equalized.
"""
import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

from ..utils import seed_int
from .data import H, W, RenderSim, sample


class Stream(IterableDataset):
    def __init__(self, game, prep, batch, p=1.0, seed=0, hard=None, hard_frac=0., hard_p=.3, natural_frac=0., prev=False):
        self.game, self.prep, self.batch, self.p, self.seed = game, str(prep), batch, p, seed
        self.natural_frac, self.prev = natural_frac, prev
        self.hard, self.hard_frac, self.hard_p = hard, hard_frac, hard_p

    def __iter__(self):
        info = get_worker_info()
        z = np.load(self.prep)
        bases = z['train_bases']
        support = [np.flatnonzero(row).astype('u1') for row in z['support']]
        sane = (z['sane_offsets'], z['sane_allowed'])
        sim = RenderSim(self.game)
        if len(support) != len(sim.pixel_bytes):
            raise RuntimeError('prep.npz was written for a different render spec')
        rng = np.random.default_rng(seed_int('render-stream', self.game, self.seed, info.id if info else 0))
        while True:
            hard = None
            if self.hard is not None and int(self.hard[1]) >= 256:
                hard = self.hard[0][:min(int(self.hard[1]), len(self.hard[0]))].numpy().copy()
            states = np.empty((self.batch, sim.width), 'u1')
            screens = np.empty((self.batch, H, W), 'u1')
            pres = np.empty((self.batch, sim.width), 'u1')
            for j in range(self.batch):
                if hard is not None and rng.random() < self.hard_frac:
                    try:
                        out = sample(sim, rng, hard, support, sane, self.hard_p, max_tries=20, prev=self.prev)
                    except RuntimeError:  # no sane sample near the hard states drawn: a natural base instead
                        out = sample(sim, rng, bases, support, sane, self.p, prev=self.prev)
                elif self.natural_frac and rng.random() < self.natural_frac:
                    out = sample(sim, rng, bases, support, sane, 0., couple=False, prev=self.prev)
                else:
                    out = sample(sim, rng, bases, support, sane, self.p, prev=self.prev)
                states[j], screens[j] = out[:2]
                if self.prev:
                    pres[j] = out[-1]
            if self.prev:  # (state before the last frame, state, screen)
                yield torch.from_numpy(pres), torch.from_numpy(states), torch.from_numpy(screens)
            else:
                yield torch.from_numpy(states), torch.from_numpy(screens)
