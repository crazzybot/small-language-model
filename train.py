#!/usr/bin/env python3
"""
train.py — Train a small language model on a folder of PDF documents.

Usage examples
--------------
# Train with defaults (small model, 10 epochs)
python train.py --pdf_dir ./documents

# Train a medium model for 20 epochs, custom output dir
python train.py --pdf_dir ./documents --model_size medium --epochs 20 --output_dir ./my_checkpoints

# Resume or inspect options
python train.py --help
"""

import argparse
import sys
from pathlib import Path

# Allow running from the project root without installing the package
sys.path.insert(0, str(Path(__file__).parent))

from torch.utils.data import random_split

from src.pdf_loader import load_pdfs_from_directory, chunks_to_texts
from src.tokenizer import BPETokenizer
from src.model import GPTLanguageModel, ModelConfig
from src.dataset import build_dataset, build_dataloader
from src.trainer import Trainer, TrainingConfig, load_model_from_checkpoint


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a small GPT language model on PDF documents.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # --- Input ---
    parser.add_argument(
        "--pdf_dir",
        required=True,
        help="Directory containing PDF files for training.",
    )

    # --- Model ---
    parser.add_argument(
        "--model_size",
        choices=["small", "medium", "large"],
        default="small",
        help="Model size preset (small ~5M, medium ~25M, large ~85M params).",
    )
    parser.add_argument(
        "--vocab_size",
        type=int,
        default=8000,
        help="BPE vocabulary size.",
    )
    parser.add_argument(
        "--seq_len",
        type=int,
        default=256,
        help="Training sequence length (tokens).",
    )

    # --- Training ---
    parser.add_argument(
        "--epochs", type=int, default=10, help="Number of training epochs."
    )
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size.")
    parser.add_argument("--lr", type=float, default=3e-4, help="Peak learning rate.")
    parser.add_argument(
        "--warmup_steps", type=int, default=200, help="LR warmup steps."
    )
    parser.add_argument(
        "--val_fraction",
        type=float,
        default=0.05,
        help="Fraction of data reserved for validation.",
    )

    # --- Output ---
    parser.add_argument(
        "--output_dir",
        default="checkpoints",
        help="Directory for checkpoints and tokenizer.",
    )
    parser.add_argument(
        "--save_every",
        type=int,
        default=1,
        help="Save a checkpoint every N epochs.",
    )

    # --- PDF chunking ---
    parser.add_argument(
        "--chunk_size",
        type=int,
        default=512,
        help="Character length of each PDF text chunk.",
    )
    parser.add_argument(
        "--chunk_overlap",
        type=int,
        default=64,
        help="Character overlap between adjacent chunks.",
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to a model checkpoint (.pt file).",
    )

    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ #
    # 1. Load PDF documents
    # ------------------------------------------------------------------ #
    print("\n=== Step 1: Loading PDF documents ===")
    chunks = load_pdfs_from_directory(
        args.pdf_dir,
        chunk_size=args.chunk_size,
        overlap=args.chunk_overlap,
    )
    texts = chunks_to_texts(chunks)

    if not texts:
        print("Error: no text extracted from PDFs. Check the --pdf_dir path.")
        sys.exit(1)

    # ------------------------------------------------------------------ #
    # 2. Train tokenizer
    # ------------------------------------------------------------------ #
    print("\n=== Step 2: Training BPE tokenizer ===")
    tokenizer = BPETokenizer(vocab_size=args.vocab_size)
    tokenizer.train(texts)
    tokenizer_path = output_dir / "tokenizer.json"
    tokenizer.save(str(tokenizer_path))

    # ------------------------------------------------------------------ #
    # 3. Build dataset
    # ------------------------------------------------------------------ #
    print("\n=== Step 3: Building dataset ===")
    full_dataset = build_dataset(
        texts,
        tokenizer=tokenizer,
        seq_len=args.seq_len,
        stride=args.seq_len // 2,  # 50 % overlap for richer training signal
    )

    val_size = max(1, int(len(full_dataset) * args.val_fraction))
    train_size = len(full_dataset) - val_size
    train_ds, val_ds = random_split(full_dataset, [train_size, val_size])

    print(f"  Train windows: {len(train_ds):,}")
    print(f"  Val   windows: {len(val_ds):,}")

    train_loader = build_dataloader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = build_dataloader(val_ds, batch_size=args.batch_size, shuffle=False)

    # ------------------------------------------------------------------ #
    # 4. Build model
    # ------------------------------------------------------------------ #
    print("\n=== Step 4: Building model ===")
    model_config_fn = {
        "small": ModelConfig.small,
        "medium": ModelConfig.medium,
        "large": ModelConfig.large,
    }[args.model_size]
    model_config = model_config_fn(vocab_size=len(tokenizer))
    # Override seq_len if user asked for a shorter one
    model_config.max_seq_len = max(args.seq_len, model_config.max_seq_len)

    if args.checkpoint is not None:
        print(
            f"Loading model checkpoint from {args.checkpoint} ...", end=" ", flush=True
        )
        model = load_model_from_checkpoint(args.checkpoint)
        print(f"OK  ({model.parameter_summary()})")
    else:
        print(
            f"Initializing new model with size preset '{args.model_size}' ...",
            end=" ",
            flush=True,
        )
        model = GPTLanguageModel(model_config)
        print(f"OK  ({model.parameter_summary()})")

    # ------------------------------------------------------------------ #
    # 5. Train
    # ------------------------------------------------------------------ #
    print("\n=== Step 5: Training ===")
    training_config = TrainingConfig(
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        num_epochs=args.epochs,
        warmup_steps=args.warmup_steps,
        val_fraction=args.val_fraction,
        output_dir=str(output_dir),
        save_every_epochs=args.save_every,
    )

    trainer = Trainer(
        model=model,
        tokenizer=tokenizer,
        train_loader=train_loader,
        val_loader=val_loader,
        config=training_config,
    )
    trainer.train()

    print(f"\nDone! Checkpoints saved to: {output_dir}")
    print(f"Tokenizer saved to: {tokenizer_path}")
    print(
        "\nTo chat with the trained model run:\n"
        f"  python chat.py --checkpoint {output_dir}/checkpoint_best.pt "
        f"--tokenizer {tokenizer_path} --pdf_dir {args.pdf_dir}"
    )


if __name__ == "__main__":
    main()
