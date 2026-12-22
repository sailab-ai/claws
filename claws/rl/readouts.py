"""ALE 0.10.1's own reward, game-over and lives as functions of RAM, following src/ale/games/supported/<Game>.cpp
(the Arcade Learning Environment, GPL-2.0; see THIRD_PARTY_NOTICES.md).

r(x) reads RAM byte x (address & 0x7F) of a batch: an int64 tensor [N]. Each game gives
  score(r)            ALE's score; the reward of a frame is score(next) - score(prev) (Freeway / Crazy Climber clip it)
  terminal(r)         ALE's terminal flag (Breakout / Chopper Command: plus a started flag, see STARTED)
  lives(r) or None    ALE's lives
and BYTES, the RAM bytes they read. The world model's state S must contain every one of them; readouts on S use the
same functions through the column map of S.
"""
import torch


def dec(v):
    return (v >> 4) * 10 + (v & 15)


def dec2(r, lo, hi):
    return dec(r(lo)) + 100 * dec(r(hi))


def dec3(r, lo, mid, hi):
    return dec2(r, lo, mid) + 10000 * dec(r(hi))


def _boxing_points(v):
    return torch.where(v == 0xC0, 100, dec(v))


def _boxing_score(r):
    return _boxing_points(r(18)) - _boxing_points(r(19))


def _boxing_terminal(r):
    mine, theirs = _boxing_points(r(18)), _boxing_points(r(19))
    return (mine == 100) | (theirs == 100) | (((r(16) >> 4) == 0) & (dec(r(17)) == 0))


_GOPHER_LIVES = torch.tensor([0, 1, 1, 2, 1, 2, 2, 3])


def _alien_digit(v):
    return torch.where(v == 0x80, 0, v >> 3)


def _alien_score(r, top=True):
    s = _alien_digit(r(11)) + 10 * _alien_digit(r(9)) + 100 * _alien_digit(r(7)) + 1000 * _alien_digit(r(5))
    return 10 * (s + (10000 * _alien_digit(r(3)) if top else 0))


def _signed(v):
    return torch.where(v > 127, v - 256, v)


GAMES = {
    'asterix': dict(score=lambda r: dec3(r, 96, 95, 94), terminal=lambda r: (r(71) == 1) & ((r(83) & 15) == 1),
                    lives=lambda r: r(83) & 15, bytes=(94, 95, 96, 71, 83)),
    'bank_heist': dict(score=lambda r: dec3(r, 90, 89, 88), terminal=lambda r: (r(78) == 1) & (r(85) == 0),
                       lives=lambda r: r(85), bytes=(88, 89, 90, 78, 85)),
    'boxing': dict(score=_boxing_score, terminal=_boxing_terminal, lives=None, bytes=(16, 17, 18, 19)),
    'breakout': dict(score=lambda r: (r(77) & 15) + 10 * (r(77) >> 4) + 100 * (r(76) & 15),
                     terminal=lambda r: r(57) == 0, lives=lambda r: r(57), bytes=(76, 77, 57)),
    'chopper_command': dict(score=lambda r: 100 * dec2(r, 110, 108), terminal=lambda r: (r(100) & 15) == 0,
                            lives=lambda r: r(100) & 15, bytes=(108, 110, 100, 66)),
    'crazy_climber': dict(score=lambda r: 100 * (r(2) + 10 * r(3) + 100 * r(4) + 1000 * r(5)),
                          terminal=lambda r: r(42) == 0, lives=lambda r: r(42), bytes=(2, 3, 4, 5, 42)),
    'freeway': dict(score=lambda r: dec(r(103)), terminal=lambda r: r(22) == 1, lives=None, bytes=(103, 22)),
    'frostbite': dict(score=lambda r: dec3(r, 74, 73, 72),
                      terminal=lambda r: ((r(76) & 15) == 0) & ((r(113) & 0x80) != 0),
                      lives=lambda r: (r(76) & 15) + 1, bytes=(72, 73, 74, 76, 113)),
    'gopher': dict(score=lambda r: dec3(r, 50, 49, 48), terminal=lambda r: (r(52) & 7) == 0,
                   lives=lambda r: _GOPHER_LIVES.to(r(52).device)[r(52) & 7], bytes=(48, 49, 50, 52)),
    'kangaroo': dict(score=lambda r: 100 * dec2(r, 40, 39), terminal=lambda r: r(45) == 0xFF,
                     lives=lambda r: (r(45) & 7) + 1, bytes=(39, 40, 45)),
    'pong': dict(score=lambda r: r(14) - r(13), terminal=lambda r: (r(13) == 21) | (r(14) == 21), lives=None,
                 bytes=(13, 14)),
    'private_eye': dict(score=lambda r: dec3(r, 74, 73, 72), terminal=lambda r: (r(66) != 0) & (r(66) != 1),
                        lives=None, bytes=(72, 73, 74, 66)),
    'seaquest': dict(score=lambda r: dec3(r, 58, 57, 56), terminal=lambda r: r(35) != 0, lives=lambda r: r(59) + 1,
                     bytes=(56, 57, 58, 35, 59)),
    'upndown': dict(score=lambda r: dec3(r, 2, 1, 0), terminal=lambda r: (r(20) > 0x40) & ((r(6) & 15) == 0),
                    lives=lambda r: (r(6) & 15) + 1, bytes=(0, 1, 2, 6, 20)),
    # games whose world model also reads per-frame hardware values (k)
    'alien': dict(score=_alien_score, terminal=lambda r: (r(64) & 15) == 0, lives=lambda r: r(64) & 15,
                  bytes=(11, 9, 7, 5, 3, 64)),
    'hero': dict(score=lambda r: dec3(r, 57, 56, 55), terminal=lambda r: r(51) == 0, lives=lambda r: r(51),
                 bytes=(57, 56, 55, 51)),
    'krull': dict(score=lambda r: dec3(r, 30, 29, 28), terminal=lambda r: (r(31) == 0) & (r(34) == 3) & (r(0) == 0x80),
                  lives=lambda r: (r(31) & 7) + 1, bytes=(30, 29, 28, 31, 34, 0)),
    'kungfumaster': dict(score=lambda r: dec3(r, 26, 25, 24), terminal=lambda r: r(29) == 0xFF,
                         lives=lambda r: (r(29) & 7) + 1, bytes=(26, 25, 24, 29)),
    # ALE also ends Q*bert when the lives byte goes 0xFF -> 0x02 in one frame (die and reset at once): prev_terminal
    'qbert': dict(score=lambda r: dec3(r, 91, 90, 89), terminal=lambda r: r(8) == 0xFE,
                  prev_terminal=lambda rp, rn: (rn(8) == 0x02) & (rp(8) == 0xFF),
                  lives=lambda r: _signed(r(8)) + 2, bytes=(91, 90, 89, 8)),
}
# Used when a byte above is not in the world model's state S.
#  score: the score without its highest byte, and the reward is the difference mod `mod` (exact while one frame's
#         reward is in [0, mod)). terminal: an equivalent condition on S, equal to ALE's terminal on every frame of
#         the random-macro traces (traces.py, 32 games each); check it on the evaluation games too.
SUBSTITUTE = {
    'bank_heist': dict(score=lambda r: dec2(r, 90, 89), mod=10000, bytes=(89, 90, 78, 85)),
    'chopper_command': dict(score=lambda r: 100 * dec(r(110)), mod=10000, bytes=(110, 100, 66)),
    'kangaroo': dict(score=lambda r: 100 * dec(r(40)), mod=10000, bytes=(40, 45)),
    'freeway': dict(terminal=lambda r: r(105) == 32, bytes=(103, 105)),        # game clock; ALE reads RAM22
    'seaquest': dict(terminal=lambda r: r(97) == 0, bytes=(56, 57, 58, 97, 59)),  # ALE reads RAM35
    'private_eye': dict(terminal=lambda r: r(61) != 0, bytes=(72, 73, 74, 61)),  # ALE reads RAM66
    'alien': dict(score=lambda r: _alien_score(r, top=False), mod=100000, bytes=(11, 9, 7, 5, 64)),
}
CLIP = {'freeway': (0, 1), 'crazy_climber': (0, None)}
ZERO_ON_TERMINAL = {'qbert'}  # ALE gives no reward on the terminal frame
# terminal counts only after this flag has been seen in the episode: Breakout RAM57 == 5, Chopper Command RAM66 & 1
STARTED = {'breakout': lambda r: r(57) == 5, 'chopper_command': lambda r: (r(66) & 1) == 1}


class Readout:
    """ALE's reward / game over / lives for batches of a state layout (columns = full-state indices)."""

    def __init__(self, game, columns, substitute=None):
        """substitute: None = only if a byte is missing; False = never (raise); True = always."""
        self.game, self.g, self.mod = game, dict(GAMES[game]), None
        self.col = {int(c): i for i, c in enumerate(columns)}
        missing = [b for b in self.g['bytes'] if b not in self.col]
        if substitute or (missing and substitute is None and game in SUBSTITUTE):
            sub = SUBSTITUTE[game]
            self.g.update({k: v for k, v in sub.items() if k in ('score', 'terminal', 'bytes')})
            self.mod = sub.get('mod')
            missing = [b for b in self.g['bytes'] if b not in self.col]
        self.substituted = self.g['bytes'] != GAMES[game]['bytes']
        if missing:
            raise KeyError(f'{game}: readout bytes {missing} are not in the state')

    def _r(self, s):
        return lambda x: s[:, self.col[x]].long()

    def reward(self, prev, nxt):
        rew = self.g['score'](self._r(nxt)) - self.g['score'](self._r(prev))
        if self.mod:
            rew = rew % self.mod
        if self.game in ZERO_ON_TERMINAL:
            rew = torch.where(self.terminal(nxt, prev), 0, rew)
        lo, hi = CLIP.get(self.game, (None, None))
        return rew.clamp(min=lo, max=hi) if (lo is not None or hi is not None) else rew

    def started(self, s):
        f = STARTED.get(self.game)
        return f(self._r(s)) if f else torch.ones(len(s), dtype=torch.bool, device=s.device)

    def terminal(self, s, prev=None):
        """ALE's terminal flag of state s; prev = the state one step earlier, for a game whose ALE rule also reads the
        previous frame (Q*bert's m_last_lives)."""
        t = self.g['terminal'](self._r(s))
        if prev is not None and 'prev_terminal' in self.g:
            t = t | self.g['prev_terminal'](self._r(prev), self._r(s))
        return t

    def lives(self, s):
        f = self.g['lives']
        return f(self._r(s)) if f else torch.zeros(len(s), dtype=torch.long, device=s.device)
