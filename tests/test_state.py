"""ALE snapshot encoding: payloads restore exactly and RAM sits where the codec says."""
import random

import numpy as np
import pytest

from claws.ale import games, load_game
from claws.ale.state import Codec, make_ale, payload


@pytest.mark.parametrize('rom', ['kung_fu_master', 'qbert', 'pong'])
def test_payload_roundtrip_and_ram_offset(rom):
    ale = make_ale(rom)
    codec, template = Codec(ale), payload(ale)
    rng = random.Random(0)
    acts = list(ale.getMinimalActionSet())
    for _ in range(300):
        ale.act(rng.choice(acts))
    body = payload(ale)
    assert np.array_equal(np.frombuffer(body, 'u1')[codec.ram_bytes], np.asarray(ale.getRAM()))
    seq = [rng.choice(acts) for _ in range(100)]
    runs = []
    for _ in range(2):
        ale.restoreState(codec.state(template))
        ale.act(acts[0])
        ale.restoreState(codec.state(body))
        runs.append((sum(ale.act(a) for a in seq), bytes(ale.getRAM())))
    assert runs[0] == runs[1]


def test_every_spec_loads():
    assert len(games()) == 19
    for name in games():
        game = load_game(name)
        assert game.reset_state().shape == (game.state_width,)
