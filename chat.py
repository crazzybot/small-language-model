#!/usr/bin/env python3
"""
chat.py — Interactive QA / text-generation interface for the trained model.

Two modes:
  • qa    (default) — retrieval-augmented question answering using the PDF corpus.
  • gen              — free-form text generation from a prompt.

Usage examples
--------------
# QA mode (recommended after training on documents)
python chat.py \\
    --checkpoint checkpoints/checkpoint_best.pt \\
    --tokenizer  checkpoints/tokenizer.json \\
    --pdf_dir    ./documents

# Generation mode
python chat.py \\
    --checkpoint checkpoints/checkpoint_best.pt \\
    --tokenizer  checkpoints/tokenizer.json \\
    --mode gen

# Adjust generation parameters
python chat.py \\
    --checkpoint checkpoints/checkpoint_best.pt \\
    --tokenizer  checkpoints/tokenizer.json \\
    --mode gen \\
    --max_tokens 300 --temperature 0.9 --top_k 50
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.tokenizer import BPETokenizer
from src.trainer import load_model_from_checkpoint
from src.inference import TextGenerator
from src.pdf_loader import load_pdfs_from_directory, chunks_to_texts


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Chat with a trained small language model.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to a model checkpoint (.pt file).",
    )
    parser.add_argument(
        "--tokenizer",
        required=True,
        help="Path to the tokenizer JSON file.",
    )
    parser.add_argument(
        "--pdf_dir",
        default=None,
        help="PDF directory for retrieval context (required for qa mode).",
    )
    parser.add_argument(
        "--mode",
        choices=["qa", "gen"],
        default="qa",
        help="Interaction mode: 'qa' (retrieval-augmented) or 'gen' (free generation).",
    )

    # Generation parameters
    parser.add_argument("--max_tokens", type=int, default=200, help="Max new tokens to generate.")
    parser.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature.")
    parser.add_argument("--top_k", type=int, default=50, help="Top-k filtering (0 = off).")
    parser.add_argument("--top_p", type=float, default=0.95, help="Nucleus sampling p.")
    parser.add_argument(
        "--top_k_chunks",
        type=int,
        default=3,
        help="Number of document chunks to retrieve for context (qa mode).",
    )

    # PDF chunking (should match training settings)
    parser.add_argument("--chunk_size", type=int, default=512)
    parser.add_argument("--chunk_overlap", type=int, default=64)

    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    args = parse_args()

    # ------------------------------------------------------------------ #
    # Load model and tokenizer
    # ------------------------------------------------------------------ #
    print("Loading tokenizer ...", end=" ", flush=True)
    tokenizer = BPETokenizer.load(args.tokenizer)
    print(f"OK  (vocab size: {len(tokenizer):,})")

    print("Loading model checkpoint ...", end=" ", flush=True)
    model = load_model_from_checkpoint(args.checkpoint)
    print(f"OK  ({model.parameter_summary()})")

    generator = TextGenerator(model, tokenizer)

    # ------------------------------------------------------------------ #
    # Load document chunks for QA mode
    # ------------------------------------------------------------------ #
    document_chunks: list = []
    if args.mode == "qa":
        if args.pdf_dir is None:
            print(
                "Error: --pdf_dir is required for qa mode.\n"
                "Use --mode gen for free-form text generation."
            )
            sys.exit(1)

        print(f"\nLoading documents from {args.pdf_dir} for retrieval ...")
        chunks = load_pdfs_from_directory(
            args.pdf_dir,
            chunk_size=args.chunk_size,
            overlap=args.chunk_overlap,
            verbose=True,
        )
        document_chunks = chunks_to_texts(chunks)

    # ------------------------------------------------------------------ #
    # Interactive loop
    # ------------------------------------------------------------------ #
    mode_label = "QA" if args.mode == "qa" else "Generation"
    print(f"\n{'=' * 60}")
    print(f"  Small Language Model — {mode_label} Mode")
    print(f"{'=' * 60}")
    if args.mode == "qa":
        print("  Ask questions about your documents.")
    else:
        print("  Enter a prompt to generate text.")
    print("  Type 'quit' or press Ctrl-C to exit.\n")

    while True:
        try:
            if args.mode == "qa":
                user_input = input("Question: ").strip()
            else:
                user_input = input("Prompt: ").strip()

            if not user_input:
                continue
            if user_input.lower() in {"quit", "exit", "q"}:
                print("Goodbye!")
                break

            print()

            if args.mode == "qa":
                answer = generator.answer_question(
                    question=user_input,
                    document_chunks=document_chunks,
                    top_k_chunks=args.top_k_chunks,
                    max_new_tokens=args.max_tokens,
                    temperature=args.temperature,
                    top_k=args.top_k,
                    top_p=args.top_p,
                )
                print(f"Answer: {answer}")
            else:
                output = generator.generate(
                    prompt=user_input,
                    max_new_tokens=args.max_tokens,
                    temperature=args.temperature,
                    top_k=args.top_k,
                    top_p=args.top_p,
                )
                print(output)

            print()

        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as exc:
            print(f"[Error] {exc}\n")


if __name__ == "__main__":
    main()
