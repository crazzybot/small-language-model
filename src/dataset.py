"""
Dataset utilities for language model training.

The core idea is a sliding-window dataset: a long token sequence is split
into fixed-length windows, each used as one training example. The target for
each position is the token that follows it (next-token prediction).
"""

import random
from typing import List, Optional, Tuple

import torch
from torch.utils.data import Dataset, DataLoader

from .tokenizer import BPETokenizer


class TextDataset(Dataset):
    """
    Sliding-window language-modelling dataset.

    Given a flat list of token ids, produces (input, target) pairs of length
    *seq_len* where target[i] = input[i+1] (standard next-token prediction).

    Args:
        token_ids: Flat list of encoded token ids for the entire corpus.
        seq_len:   Length of each training sequence.
        stride:    Step size between consecutive windows.
                   stride == seq_len  → no overlap (maximum throughput)
                   stride < seq_len   → overlapping windows (more examples)
    """

    def __init__(
        self,
        token_ids: List[int],
        seq_len: int,
        stride: Optional[int] = None,
    ):
        self.token_ids = token_ids
        self.seq_len = seq_len
        self.stride = stride if stride is not None else seq_len

        # Pre-compute window start positions
        self.starts: List[int] = list(
            range(0, len(token_ids) - seq_len, self.stride)
        )
        if not self.starts:
            raise ValueError(
                f"Corpus too short ({len(token_ids)} tokens) "
                f"for seq_len={seq_len}. Add more documents."
            )

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        start = self.starts[idx]
        end = start + self.seq_len + 1          # one extra token for the label
        chunk = self.token_ids[start:end]

        x = torch.tensor(chunk[:-1], dtype=torch.long)   # input
        y = torch.tensor(chunk[1:], dtype=torch.long)    # target (shifted by 1)
        return x, y


def build_dataset(
    texts: List[str],
    tokenizer: BPETokenizer,
    seq_len: int,
    stride: Optional[int] = None,
    add_eos_between_docs: bool = True,
    verbose: bool = True,
) -> TextDataset:
    """
    Tokenise a list of text strings and construct a :class:`TextDataset`.

    Args:
        texts:                 Raw text strings (one per document / chunk).
        tokenizer:             Trained :class:`BPETokenizer`.
        seq_len:               Sequence length for training windows.
        stride:                Sliding-window stride (default: seq_len).
        add_eos_between_docs:  Insert an <eos> token between documents.
        verbose:               Print corpus statistics.

    Returns:
        A ready-to-use :class:`TextDataset`.
    """
    all_ids: List[int] = []
    sep = [tokenizer.eos_token_id] if add_eos_between_docs else []

    for i, text in enumerate(texts):
        ids = tokenizer.encode(text, add_special_tokens=True)
        all_ids.extend(ids)
        if sep and i < len(texts) - 1:
            all_ids.extend(sep)

    if verbose:
        print(
            f"Corpus: {len(texts):,} documents → {len(all_ids):,} tokens "
            f"({len(all_ids) / 1e6:.2f} M)"
        )

    return TextDataset(all_ids, seq_len=seq_len, stride=stride)


def build_dataloader(
    dataset: TextDataset,
    batch_size: int,
    shuffle: bool = True,
    num_workers: int = 0,
) -> DataLoader:
    """Wrap a :class:`TextDataset` in a :class:`DataLoader`."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )
