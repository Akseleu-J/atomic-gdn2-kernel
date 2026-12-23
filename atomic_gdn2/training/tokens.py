"""Deterministic batches from pre-tokenised `.npy` files, with a position that can be saved and restored.

Each file is a 1-D array of token ids. It is cut into non-overlapping windows of `length` tokens (the tail shorter
than a window is dropped); windows are shuffled per epoch with a seed. Documents are not masked: a window may span a
document boundary, as in most language-model pretraining with separator tokens.
"""
import numpy as np


class TokenStream:
    def __init__(self, files, length, batch, seed=0):
        self.data = [np.load(f, mmap_mode="r") for f in files]
        if any(d.ndim != 1 for d in self.data):
            raise ValueError("token files must be 1-D arrays")
        self.length, self.batch, self.seed = length, batch, seed
        counts = [len(d) // length for d in self.data]
        self.index = np.concatenate([np.stack([np.full(n, i), np.arange(n) * length], 1) for i, n in enumerate(counts) if n])
        if len(self.index) < batch:
            raise ValueError(f"{len(self.index)} windows of {length} tokens, fewer than one batch of {batch}")
        self.epoch, self.pos = 0, 0
        self._shuffle()

    def _shuffle(self):
        self.order = np.random.default_rng([self.seed, self.epoch]).permutation(len(self.index))

    def next(self):
        """int32 array (batch, length)."""
        if self.pos + self.batch > len(self.order):
            self.epoch, self.pos = self.epoch + 1, 0
            self._shuffle()
        rows = self.index[self.order[self.pos:self.pos + self.batch]]
        self.pos += self.batch
        return np.stack([self.data[f][s:s + self.length] for f, s in rows]).astype(np.int32)

    def state(self):
        return {"epoch": int(self.epoch), "pos": int(self.pos), "seed": int(self.seed), "windows": int(len(self.index))}

    def set_state(self, st):
        if st["seed"] != self.seed or st["windows"] != len(self.index):
            raise ValueError(f"stream state {st} was saved for other data or another seed")
        self.epoch, self.pos = st["epoch"], st["pos"]
        self._shuffle()
