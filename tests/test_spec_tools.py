"""The spec tools: the exhaustive per-frame check passes a shipped spec on a fresh trajectory and catches a removed field."""
import random

import numpy as np

from claws.ale.repair import scan, spec_live
from claws.ale.state import make_ale


def test_repair_scan(tmp_path):
    rom = 'qbert'
    ale = make_ale(rom, warm=False)
    legal, rng, actions = list(ale.getMinimalActionSet()), random.Random(0), []
    while len(actions) < 600:
        actions += [rng.choice(legal)] * rng.randint(1, 32)
    path = tmp_path / 'trace.npz'
    np.savez(path, actions=np.asarray(actions[:600], 'u1'))
    _, live = spec_live(rom)
    assert scan((rom, str(path), live))['failures'] == []
    broken = scan((rom, str(path), [o for o in live if not 6826 <= o < 6830]))  # drop the CPU field M6502Low+20
    assert len(broken['failures']) > 500 and 6826 in broken['fixes']  # and the scan names it as the fix
