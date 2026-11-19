"""
Small sequence datasets for language-model experiments.

Provides:
- load_tiny_shakespeare: character-level corpus (auto-downloaded to data/)
- get_lm_batch: random (input, target) windows from a token tensor
- RecallTask: synthetic key-value recall batches (store pairs, then query them)
"""

import urllib.request
from pathlib import Path

import torch

TINY_SHAKESPEARE_URL = ("https://raw.githubusercontent.com/karpathy/char-rnn/master/"
                        "data/tinyshakespeare/input.txt")


def load_tiny_shakespeare(data_dir="data", val_fraction=0.1):
    """
    Load Tiny Shakespeare as character ids, downloading it on first use.

    Returns:
        train, val: 1-D LongTensors of character ids
        vocab: list of characters (index = id)
    """
    path = Path(data_dir) / "tinyshakespeare.txt"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(TINY_SHAKESPEARE_URL, path)
    text = path.read_text()
    vocab = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(vocab)}
    data = torch.tensor([stoi[ch] for ch in text], dtype=torch.long)
    split = int(len(data) * (1 - val_fraction))
    return data[:split], data[split:], vocab


def get_lm_batch(data, block_size, batch_size, generator=None):
    """Sample `batch_size` windows; targets are the inputs shifted by one token."""
    starts = torch.randint(0, len(data) - block_size - 1, (batch_size,), generator=generator)
    offsets = torch.arange(block_size + 1)
    windows = data[starts.unsqueeze(1) + offsets]
    return windows[:, :-1], windows[:, 1:]


class RecallTask:
    """
    Key-value recall. Each sequence stores `n_pairs` (key, value) pairs and then
    asks for the values of `n_queries` of those keys:

        k1 v1 k2 v2 ... kP vP  SEP  q1 a1 q2 a2 ... qQ aQ

    Keys are unique within a sequence, so every query has exactly one right
    answer and can only be solved by looking it up in the context. The model is
    trained and scored only on the answer positions.

    Queries are drawn with replacement and earlier queries stay in the context
    with their answers, so a repeated query can also be answered from the query
    section a few tokens back (about 10% of queries at 32 pairs, a third at 8).

    Longer contexts (more pairs) stress two different limits: how far back a
    layer can see, and how many associations a fixed-size state can hold.

    With `gap > 0`, every stored pair is followed by `gap` random filler tokens:

        k1 v1 f f f  k2 v2 f f f  ...  SEP  q1 a1 ...

    The fillers carry no information. They make the context longer without adding
    keys, so the same number of associations has to be found among more tokens
    (and, for a recurrent state, kept intact while irrelevant tokens stream past).

    Token ids: keys [0, n_keys), values [n_keys, n_keys + n_values), then SEP,
    then `n_fillers` filler ids (only when gap > 0).
    """

    def __init__(self, n_keys=64, n_values=64, n_queries=8, gap=0, n_fillers=32):
        self.n_keys, self.n_values, self.n_queries = n_keys, n_values, n_queries
        self.gap, self.n_fillers = gap, (n_fillers if gap else 0)
        self.sep = n_keys + n_values
        self.vocab_size = n_keys + n_values + 1 + self.n_fillers

    def store_len(self, n_pairs):
        return (2 + self.gap) * n_pairs

    def seq_len(self, n_pairs):
        return self.store_len(n_pairs) + 1 + 2 * self.n_queries - 1  # input length (last answer is only a target)

    def batch(self, n_pairs, batch_size, generator=None):
        """
        Returns:
            x: [B, T] inputs, y: [B, T] next-token targets,
            answer_mask: [B, T] True where the target is an answer
        """
        B, P, Q = batch_size, n_pairs, self.n_queries
        assert P <= self.n_keys, "n_pairs cannot exceed the number of distinct keys"
        keys = torch.rand(B, self.n_keys, generator=generator).argsort(dim=1)[:, :P]   # unique per row
        values = torch.randint(0, self.n_values, (B, P), generator=generator) + self.n_keys
        asked = torch.randint(0, P, (B, Q), generator=generator)

        pairs = torch.stack([keys, values], dim=2)                                      # [B, P, 2]
        if self.gap:
            fillers = torch.randint(0, self.n_fillers, (B, P, self.gap), generator=generator) + self.sep + 1
            pairs = torch.cat([pairs, fillers], dim=2)
        pairs = pairs.reshape(B, self.store_len(P))
        queries = torch.stack([keys.gather(1, asked), values.gather(1, asked)], dim=2).reshape(B, 2 * Q)
        seq = torch.cat([pairs, torch.full((B, 1), self.sep), queries], dim=1)

        x, y = seq[:, :-1], seq[:, 1:]
        answer_mask = torch.zeros_like(y, dtype=torch.bool)
        answer_mask[:, self.store_len(P) + 1::2] = True   # input position of each query key predicts its answer
        return x, y, answer_mask
