"""ALE 0.10.1 snapshots as the complete simulator state, with compact-state reconstruction.

An ALE snapshot payload (ALEState pickle body) has a fixed length per ROM. It holds, in order: the ALE
header (frame counters, ROM md5), Stella System (RNG text), M6502, M6532 (RAM as 4-byte words), TIA,
TIASound, the cartridge, and the ROM settings (score / lives / terminal bookkeeping).

compact state = the 128 RAM words + the values at audited live offsets (the live-field audit).
reconstruct() writes a compact state into one fixed template payload; every other byte keeps the
template value.
"""
import pickle

import numpy as np

SECTIONS = (b'System', b'M6502', b'M6532', b'TIA', b'TIASound', b'Cartridge')


def make_ale(rom, seed=0, warm=True):
    import ale_py
    import ale_py.roms
    if ale_py.__version__ != '0.10.1':
        raise RuntimeError('ALE snapshot layout is pinned to ale_py 0.10.1')
    ale_py.ALEInterface.setLoggerMode(ale_py.LoggerMode.Error)
    ale = ale_py.ALEInterface()
    ale.setInt('random_seed', int(seed))
    ale.setInt('frame_skip', 1)
    ale.setInt('max_num_frames_per_episode', 0)
    ale.setFloat('repeat_action_probability', 0.0)
    ale.loadROM(ale_py.roms.get_rom_path(rom))
    # Stella's "frame in progress" flag is not serialized. After loadROM it can be set (Q*bert stops
    # mid-frame); after any completed act it is clear. Snapshots of completed frames therefore restore
    # exactly only in a warm instance (Q*bert: 72/72 cold first steps differ, 0/432 warm). The reset frame
    # itself is reproduced only by a cold instance playing on from loadROM (warm=False), never by restore.
    if warm:
        ale.act(ale.getMinimalActionSet()[0])
    return ale


def episode_start(rom, seed=0):
    """A cold instance at the standard episode start: loadROM, then reset_game, as every Gym/ALE episode begins.
    In some ROMs (e.g. Boxing, Freeway) it differs from the bare loadROM state."""
    ale = make_ale(rom, seed, warm=False)
    ale.reset_game()
    return ale


def payload(ale):
    return ale.cloneState().__getstate__()[0]


class Codec:
    """Payload <-> ALEState for one ROM, plus the byte layout used by the audit."""

    def __init__(self, ale):
        state = ale.cloneState()
        body = state.__getstate__()[0]
        whole = pickle.dumps(state)
        at = whole.index(body)
        if whole.count(body) != 1:
            raise RuntimeError('Snapshot payload is not unique inside its pickle')
        self.prefix, self.suffix, self.width = whole[:at], whole[at + len(body):], len(body)
        self.sections = []
        for name in SECTIONS:
            # Stella strings are a little-endian int32 length followed by the bytes.
            hits = [i for i in range(len(body)) if body.startswith(name, i)
                    and int.from_bytes(body[i - 4:i], 'little') >= len(name)]
            if name == b'TIA':
                hits = [i for i in hits if not body.startswith(b'TIASound', i)]
            if len(hits) != 1:
                raise RuntimeError(f'Cannot locate section {name!r} in the snapshot')
            self.sections.append((hits[0], body[hits[0]:hits[0] + int.from_bytes(body[hits[0] - 4:hits[0]], 'little')].decode()))
        self.sections.sort()
        ram = np.asarray(ale.getRAM(), 'u1')
        words = np.frombuffer(body, 'u1')
        # M6532::save writes its name, one int, then the 128 RAM bytes as 4-byte words.
        m6532 = next(i for i, name in self.sections if name == 'M6532')
        self.ram_offset = m6532 + len('M6532') + 4
        if not (words[self.ram_offset:self.ram_offset + 512:4] == ram).all():
            raise RuntimeError('RAM words are not where M6532 should have written them')
        self.ram_bytes = np.arange(self.ram_offset, self.ram_offset + 512, 4)

    def state(self, body):
        if len(body) != self.width:
            raise ValueError('Snapshot payload has the wrong length')
        return pickle.loads(self.prefix + bytes(body) + self.suffix)

    def word(self, offset):
        """The 4-byte serializer field holding an offset (ints and bool patterns are 4-byte words that
        start right after each section name; the ALE header is aligned from 0)."""
        base = 0
        for start, name in self.sections:
            if start <= offset:
                base = start + len(name)
        first = base + (offset - base) // 4 * 4
        return tuple(range(first, first + 4))

    def label(self, offset):
        """Section-relative name of a payload offset (offsets after the cartridge name include ROM settings)."""
        if self.ram_offset <= offset < self.ram_offset + 512:
            return f'RAM[{(offset - self.ram_offset) // 4}]+{(offset - self.ram_offset) % 4}'
        base, section = 0, 'ALE'
        for start, name in self.sections:
            if start <= offset:
                base, section = start + len(name), name
        return f'{section}+{offset - base}'


def compact(body, codec, live):
    """RAM128 + the live offsets of a payload, as one uint8 vector."""
    words = np.frombuffer(body, 'u1')
    return np.r_[words[codec.ram_bytes], words[list(live)]].astype('u1')


def reconstruct(template, codec, live, values):
    """Template payload with RAM (values[:128]) and the live offsets (values[128:]) overwritten."""
    out = np.frombuffer(template, 'u1').copy()
    out[codec.ram_bytes] = values[:128]
    out[list(live)] = values[128:]
    return out.tobytes()
