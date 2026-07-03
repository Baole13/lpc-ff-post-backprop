import json
from pathlib import Path

import torch
from torch.utils.data import Dataset


def make_negative_labels(y, vocab_size):
    offset = torch.randint(1, vocab_size, y.shape, device=y.device)
    return (y + offset) % vocab_size


class RuleNextTokenDataset(Dataset):
    """Benchmark 1: y = token[-1] + delta mod vocab_size."""

    def __init__(self, n_samples, seq_len, vocab_size, delta=7, seed=42):
        g = torch.Generator().manual_seed(seed)
        self.x = torch.randint(0, vocab_size, (n_samples, seq_len - 1), generator=g)
        self.y = (self.x[:, -1] + delta) % vocab_size

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]


class TwoTokenRuleDataset(Dataset):
    """Benchmark 2: y = (2*x[-1] + 3*x[-2] + delta) mod vocab_size."""

    def __init__(self, n_samples, seq_len, vocab_size, delta=7, seed=42):
        g = torch.Generator().manual_seed(seed)
        self.x = torch.randint(0, vocab_size, (n_samples, seq_len - 1), generator=g)
        self.y = (2 * self.x[:, -1] + 3 * self.x[:, -2] + delta) % vocab_size

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]


def load_public_jsonl_corpus(paths, text_key="text", max_docs=None, min_chars=20):
    if isinstance(paths, (str, Path)):
        paths = [paths]

    resolved_paths = [Path(p) for p in paths]
    texts = []
    for path in resolved_paths:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if max_docs is not None and len(texts) >= max_docs:
                    break
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                text = row.get(text_key, "")
                if isinstance(text, str) and len(text.strip()) >= min_chars:
                    texts.append(text.strip())
        if max_docs is not None and len(texts) >= max_docs:
            break
    return texts


class ByteNextTokenDataset(Dataset):
    """
    Byte-level next-token dataset with deterministic UTF-8 byte tokenization.
    """

    def __init__(self, texts, seq_len=64, n_samples=20000, seed=42):
        raw = "\n".join(texts).encode("utf-8", errors="ignore")
        ids = torch.tensor(list(raw), dtype=torch.long)
        if len(ids) <= seq_len + 1:
            raise ValueError("Corpus sample is too short for the requested seq_len.")

        self.ids = ids
        self.seq_len = seq_len
        self.n_samples = n_samples
        g = torch.Generator().manual_seed(seed)
        max_start = len(ids) - seq_len - 1
        self.starts = torch.randint(low=0, high=max_start, size=(n_samples,), generator=g)

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        start = self.starts[idx].item()
        x = self.ids[start : start + self.seq_len]
        y = self.ids[start + self.seq_len]
        return x, y
