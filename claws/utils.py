import hashlib
from pathlib import Path


def seed_int(*parts):
    """Stable 64-bit seed from a namespace path."""
    text = '/'.join(str(p) for p in parts)
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], 'little')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
