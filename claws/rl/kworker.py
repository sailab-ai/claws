"""Shadow-ALE workers of kenv.KWMEnv: they play the same actions as the WM and return each frame's k. No torch here."""
import numpy as np

from claws.ale.state import Codec, episode_start
from claws.rl.models import layout
from claws.rl.traces import full_state, rom

FRAMES = 4
NOOP_MAX = 30


def run(conn, game, seeds, hardware, entry):
    """Serve one KWMEnv worker: 'reset' [env indices] -> start states; 'step' actions -> per env (k [FRAMES, w],
    ALE state, first frame, ALE game over, ALE reward, ALE states of the frames up to the entry or None). k is the
    `hardware` positions of the full state before the frame; a finished game is not stepped."""
    target, live, actions = layout(game)
    envs = [dict(rng=np.random.default_rng(s)) for s in seeds]

    def start(e):
        """New game: 1 + (0..29) + 4 NOOP frames from the episode start; e['frame'] = frames since the start."""
        e['ale'] = ale = episode_start(rom(game), int(e['rng'].integers(1 << 30)))
        e['codec'] = Codec(ale)
        e['frame'] = 1 + int(e['rng'].integers(NOOP_MAX)) + FRAMES
        for _ in range(e['frame']):
            ale.act(actions[0])
        return full_state(ale, e['codec'], live)[target], e['frame']

    while True:
        try:
            cmd, data = conn.recv()
        except EOFError:  # the environment's process ended without close()
            return
        if cmd == 'reset':
            conn.send([start(envs[i]) for i in data])
        elif cmd == 'step':
            out = []
            for e, a in zip(envs, data):
                ale, f0, ks, r, pre = e['ale'], e['frame'], [], 0, []
                s = full_state(ale, e['codec'], live)
                for f in range(FRAMES):
                    ks.append(s[hardware])
                    if not ale.game_over():
                        r += ale.act(actions[int(a)])
                        s = full_state(ale, e['codec'], live)
                    if f0 + f <= entry:  # before the domain entry the WM takes ALE's next state
                        pre.append(s[target])
                e['frame'] = f0 + FRAMES
                out.append((np.stack(ks), s[target], f0, ale.game_over(), r, np.stack(pre) if pre else None))
            conn.send(out)
        elif cmd == 'close':
            return
