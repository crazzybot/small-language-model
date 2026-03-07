"""
Byte-Pair Encoding (BPE) tokenizer trained from scratch.

Learns subword merges from a training corpus, starting from a character-level
vocabulary. The </w> marker distinguishes word-final tokens.
"""

import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple


class BPETokenizer:
    """
    BPE tokenizer that learns merge rules from training text.

    Special tokens:
        <pad> (0): padding
        <unk> (1): unknown token
        <bos> (2): beginning of sequence
        <eos> (3): end of sequence
        <sep> (4): separator (used between context and query)
    """

    SPECIAL_TOKENS = ["<pad>", "<unk>", "<bos>", "<eos>", "<sep>"]
    PAD_ID = 0
    UNK_ID = 1
    BOS_ID = 2
    EOS_ID = 3
    SEP_ID = 4

    def __init__(self, vocab_size: int = 8000):
        self.vocab_size = vocab_size
        self.token_to_id: Dict[str, int] = {}
        self.id_to_token: Dict[int, str] = {}
        self.merges: List[Tuple[str, str]] = []
        self._merge_ranks: Dict[Tuple[str, str], int] = {}
        self._trained = False

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    @staticmethod
    def _word_to_chars(word: str) -> Tuple[str, ...]:
        """Split a word into characters with an end-of-word marker."""
        return tuple(list(word) + ["</w>"])

    @staticmethod
    def _get_pair_counts(
        word_freq: Dict[Tuple[str, ...], int]
    ) -> Counter:
        """Count every adjacent pair across all words weighted by frequency."""
        pairs: Counter = Counter()
        for word_tokens, freq in word_freq.items():
            for i in range(len(word_tokens) - 1):
                pairs[(word_tokens[i], word_tokens[i + 1])] += freq
        return pairs

    @staticmethod
    def _apply_merge(
        pair: Tuple[str, str],
        word_freq: Dict[Tuple[str, ...], int],
    ) -> Dict[Tuple[str, ...], int]:
        """Merge all occurrences of *pair* in every word."""
        a, b = pair
        merged = a + b
        new_word_freq: Dict[Tuple[str, ...], int] = {}

        for word_tokens, freq in word_freq.items():
            new_tokens: List[str] = []
            i = 0
            while i < len(word_tokens):
                if (
                    i < len(word_tokens) - 1
                    and word_tokens[i] == a
                    and word_tokens[i + 1] == b
                ):
                    new_tokens.append(merged)
                    i += 2
                else:
                    new_tokens.append(word_tokens[i])
                    i += 1
            key = tuple(new_tokens)
            new_word_freq[key] = new_word_freq.get(key, 0) + freq

        return new_word_freq

    def train(self, texts: List[str], verbose: bool = True) -> None:
        """
        Learn BPE merges from a list of text strings.

        Args:
            texts:   Raw text corpus (list of strings).
            verbose: Show a progress bar while learning merges.
        """
        # ---- Count word frequencies -----------------------------------
        word_freq: Dict[Tuple[str, ...], int] = Counter()
        for text in texts:
            words = re.findall(r"\w+|[^\w\s]", text.lower())
            for word in words:
                word_freq[self._word_to_chars(word)] += 1

        # ---- Build initial character vocabulary -----------------------
        char_vocab: set = set()
        for word_tokens in word_freq:
            char_vocab.update(word_tokens)

        self.token_to_id = {}
        self.id_to_token = {}
        for tok in self.SPECIAL_TOKENS:
            idx = len(self.token_to_id)
            self.token_to_id[tok] = idx
            self.id_to_token[idx] = tok
        for char in sorted(char_vocab):
            if char not in self.token_to_id:
                idx = len(self.token_to_id)
                self.token_to_id[char] = idx
                self.id_to_token[idx] = char

        # ---- Learn merges ---------------------------------------------
        num_merges = max(0, self.vocab_size - len(self.token_to_id))

        pbar = None
        if verbose:
            try:
                from tqdm import tqdm
                pbar = tqdm(total=num_merges, desc="Learning BPE merges")
            except ImportError:
                print(f"Learning {num_merges} BPE merges...")

        self.merges = []
        self._merge_ranks = {}

        for i in range(num_merges):
            pair_counts = self._get_pair_counts(word_freq)
            if not pair_counts or pair_counts.most_common(1)[0][1] < 2:
                break  # no pair appears more than once

            best_pair = max(pair_counts, key=pair_counts.get)
            self.merges.append(best_pair)
            self._merge_ranks[best_pair] = i

            merged = best_pair[0] + best_pair[1]
            if merged not in self.token_to_id:
                idx = len(self.token_to_id)
                self.token_to_id[merged] = idx
                self.id_to_token[idx] = merged

            word_freq = self._apply_merge(best_pair, word_freq)

            if pbar is not None:
                pbar.update(1)

        if pbar is not None:
            pbar.close()

        self._trained = True
        print(f"Tokenizer trained. Vocabulary size: {len(self.token_to_id):,}")

    # ------------------------------------------------------------------
    # Encoding / Decoding
    # ------------------------------------------------------------------

    def _tokenize_word(self, word: str) -> List[str]:
        """Apply all learned merges to a single word."""
        tokens = list(word) + ["</w>"]
        for merge_a, merge_b in self.merges:
            merged = merge_a + merge_b
            i = 0
            new_tokens: List[str] = []
            while i < len(tokens):
                if (
                    i < len(tokens) - 1
                    and tokens[i] == merge_a
                    and tokens[i + 1] == merge_b
                ):
                    new_tokens.append(merged)
                    i += 2
                else:
                    new_tokens.append(tokens[i])
                    i += 1
            tokens = new_tokens
        return tokens

    def encode(
        self,
        text: str,
        add_special_tokens: bool = False,
        max_length: Optional[int] = None,
    ) -> List[int]:
        """
        Encode *text* into a list of token ids.

        Args:
            text:               Input string.
            add_special_tokens: Wrap with <bos> / <eos>.
            max_length:         Truncate to this many tokens (after special tokens).
        """
        if not self._trained:
            raise RuntimeError("Tokenizer must be trained before encoding.")

        ids: List[int] = []
        if add_special_tokens:
            ids.append(self.BOS_ID)

        for chunk in re.findall(r"\w+|[^\w\s]", text.lower()):
            for token in self._tokenize_word(chunk):
                ids.append(self.token_to_id.get(token, self.UNK_ID))

        if add_special_tokens:
            ids.append(self.EOS_ID)

        if max_length is not None:
            ids = ids[:max_length]

        return ids

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        """Decode a list of token ids back to a string."""
        tokens: List[str] = []
        for id_ in ids:
            tok = self.id_to_token.get(id_)
            if tok is None:
                continue
            if skip_special_tokens and tok in self.SPECIAL_TOKENS:
                continue
            tokens.append(tok)

        text = "".join(tokens)
        # Replace end-of-word marker with a space
        text = text.replace("</w>", " ")
        return text.strip()

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def pad_token_id(self) -> int:
        return self.PAD_ID

    @property
    def bos_token_id(self) -> int:
        return self.BOS_ID

    @property
    def eos_token_id(self) -> int:
        return self.EOS_ID

    def __len__(self) -> int:
        return len(self.token_to_id)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        """Save the tokenizer vocabulary and merges to *path* (JSON)."""
        data = {
            "vocab_size": self.vocab_size,
            "token_to_id": self.token_to_id,
            "merges": [list(m) for m in self.merges],
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"Tokenizer saved to {path}")

    @classmethod
    def load(cls, path: str) -> "BPETokenizer":
        """Load a previously saved tokenizer from *path*."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        tok = cls(vocab_size=data["vocab_size"])
        tok.token_to_id = data["token_to_id"]
        tok.id_to_token = {v: k for k, v in data["token_to_id"].items()}
        tok.merges = [tuple(m) for m in data["merges"]]
        tok._merge_ranks = {tuple(m): i for i, m in enumerate(tok.merges)}
        tok._trained = True
        return tok
