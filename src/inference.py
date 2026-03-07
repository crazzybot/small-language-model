"""
Inference pipeline: text generation and retrieval-augmented QA.

Two modes are provided:

1. ``generate()`` — unconstrained next-token generation with temperature,
   top-k, and top-p (nucleus) sampling.

2. ``answer_question()`` — retrieval-augmented generation (RAG):
   the most relevant document chunks are retrieved with TF-IDF cosine
   similarity and prepended as context before generation.
"""

from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn.functional as F

from .model import GPTLanguageModel
from .tokenizer import BPETokenizer


# ---------------------------------------------------------------------------
# Token-level sampling helpers
# ---------------------------------------------------------------------------


def _top_k_logits(logits: torch.Tensor, k: int) -> torch.Tensor:
    """Zero out all logits except the top-k."""
    if k == 0:
        return logits
    values, _ = torch.topk(logits, k)
    threshold = values[..., -1, None]
    return logits.masked_fill(logits < threshold, float("-inf"))


def _top_p_logits(logits: torch.Tensor, p: float) -> torch.Tensor:
    """Nucleus (top-p) filtering: keep the smallest set that sums to >= p."""
    if p >= 1.0:
        return logits
    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

    # Remove tokens with cumulative probability above threshold
    sorted_indices_to_remove = cumulative_probs - F.softmax(sorted_logits, dim=-1) > p
    sorted_logits[sorted_indices_to_remove] = float("-inf")

    # Scatter back to original ordering
    logits = torch.scatter(logits, 0, sorted_indices, sorted_logits)
    return logits


# ---------------------------------------------------------------------------
# Generator class
# ---------------------------------------------------------------------------


class TextGenerator:
    """
    Wraps a trained :class:`~src.model.GPTLanguageModel` for inference.

    Args:
        model:     Trained language model (on any device).
        tokenizer: Matching :class:`~src.tokenizer.BPETokenizer`.
        device:    Target device (auto-detected if None).
    """

    def __init__(
        self,
        model: GPTLanguageModel,
        tokenizer: BPETokenizer,
        device: Optional[str] = None,
    ):
        if device is None:
            device = (
                "cuda" if torch.cuda.is_available()
                else "mps" if torch.backends.mps.is_available()
                else "cpu"
            )
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.tokenizer = tokenizer

    # ------------------------------------------------------------------
    # Core generation
    # ------------------------------------------------------------------

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 200,
        temperature: float = 0.8,
        top_k: int = 50,
        top_p: float = 0.95,
        repetition_penalty: float = 1.1,
    ) -> str:
        """
        Generate text continuing from *prompt*.

        Args:
            prompt:             Seed text.
            max_new_tokens:     Maximum tokens to generate.
            temperature:        Sampling temperature (lower = more deterministic).
            top_k:              Keep only the top-k most likely tokens (0 = disabled).
            top_p:              Nucleus sampling threshold (1.0 = disabled).
            repetition_penalty: Penalise tokens that already appear in the context.

        Returns:
            Generated string (prompt included).
        """
        ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        max_seq = self.model.config.max_seq_len
        input_ids = torch.tensor([ids], dtype=torch.long, device=self.device)

        generated: List[int] = list(ids)

        for _ in range(max_new_tokens):
            # Truncate context to model's max sequence length
            context = input_ids[:, -max_seq:]
            logits, _ = self.model(context)
            next_logits = logits[0, -1, :]  # logits for the last position

            # Repetition penalty
            if repetition_penalty != 1.0:
                for token_id in set(generated[-max_seq:]):
                    if next_logits[token_id] > 0:
                        next_logits[token_id] /= repetition_penalty
                    else:
                        next_logits[token_id] *= repetition_penalty

            # Temperature
            if temperature != 1.0:
                next_logits = next_logits / temperature

            # Top-k and top-p filtering
            next_logits = _top_k_logits(next_logits, top_k)
            next_logits = _top_p_logits(next_logits, top_p)

            probs = F.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

            token_id = next_token.item()

            # Stop at end-of-sequence
            if token_id == self.tokenizer.eos_token_id:
                break

            generated.append(token_id)
            input_ids = torch.cat(
                [input_ids, next_token.unsqueeze(0)], dim=1
            )

        return self.tokenizer.decode(generated)

    # ------------------------------------------------------------------
    # Retrieval-augmented QA
    # ------------------------------------------------------------------

    def answer_question(
        self,
        question: str,
        document_chunks: List[str],
        top_k_chunks: int = 3,
        max_new_tokens: int = 200,
        temperature: float = 0.7,
        top_k: int = 40,
        top_p: float = 0.9,
    ) -> str:
        """
        Answer *question* using relevant passages from *document_chunks*.

        The most relevant chunks are found with TF-IDF cosine similarity and
        prepended as context before the model generates an answer.

        Args:
            question:        User question.
            document_chunks: All text chunks from the training documents.
            top_k_chunks:    Number of context chunks to retrieve.
            max_new_tokens:  Maximum tokens to generate.
            temperature:     Sampling temperature.
            top_k:           Top-k filtering.
            top_p:           Nucleus sampling threshold.

        Returns:
            Model-generated answer string.
        """
        relevant = self._retrieve(question, document_chunks, top_k_chunks)

        context = "\n---\n".join(relevant)
        prompt = (
            f"Based on the following information:\n\n"
            f"{context}\n\n"
            f"Question: {question}\n\n"
            f"Answer:"
        )

        response = self.generate(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        )

        # Return only the part after "Answer:"
        if "Answer:" in response:
            return response.split("Answer:", 1)[-1].strip()
        return response.strip()

    # ------------------------------------------------------------------
    # Retrieval (TF-IDF cosine similarity)
    # ------------------------------------------------------------------

    def _retrieve(
        self, query: str, chunks: List[str], top_k: int
    ) -> List[str]:
        """Return the *top_k* most relevant chunks for *query*."""
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.metrics.pairwise import cosine_similarity
        except ImportError as exc:
            raise ImportError(
                "scikit-learn is required for retrieval. "
                "Install it with: pip install scikit-learn"
            ) from exc

        if not chunks:
            return []

        all_texts = chunks + [query]
        vectorizer = TfidfVectorizer(
            max_features=10_000,
            stop_words="english",
            ngram_range=(1, 2),
        )
        tfidf_matrix = vectorizer.fit_transform(all_texts)

        query_vec = tfidf_matrix[-1]
        chunk_vecs = tfidf_matrix[:-1]

        scores = cosine_similarity(query_vec, chunk_vecs).flatten()
        top_indices = scores.argsort()[::-1][:top_k]

        return [chunks[i] for i in top_indices]
