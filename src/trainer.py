"""
Training pipeline for the GPT language model.

Features:
  - AdamW optimiser with cosine LR schedule and linear warmup
  - Gradient clipping
  - Periodic checkpoint saving and best-checkpoint tracking
  - Optional mixed-precision training (torch.cuda.amp)
  - Evaluation loop on a held-out validation split
"""

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

from .model import GPTLanguageModel, ModelConfig
from .tokenizer import BPETokenizer


# ---------------------------------------------------------------------------
# Training configuration
# ---------------------------------------------------------------------------


@dataclass
class TrainingConfig:
    # Data
    seq_len: int = 256
    batch_size: int = 16
    val_fraction: float = 0.05   # fraction of data used for validation

    # Optimisation
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0

    # Schedule
    num_epochs: int = 10
    warmup_steps: int = 200
    min_lr_fraction: float = 0.1  # lr drops to this fraction of peak lr

    # Checkpointing
    output_dir: str = "checkpoints"
    save_every_epochs: int = 1
    keep_best: bool = True        # keep a separate "best" checkpoint

    # Hardware
    use_amp: bool = True          # automatic mixed precision (GPU only)
    num_workers: int = 0


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------


class Trainer:
    """
    Manages the full training loop.

    Usage::

        trainer = Trainer(model, tokenizer, train_loader, val_loader, config)
        trainer.train()
    """

    def __init__(
        self,
        model: GPTLanguageModel,
        tokenizer: BPETokenizer,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader],
        config: TrainingConfig,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config

        self.device = torch.device(
            "cuda" if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available()
            else "cpu"
        )
        print(f"Training on: {self.device}")
        self.model.to(self.device)

        self.optimizer = self._build_optimizer()
        total_steps = len(train_loader) * config.num_epochs
        self.scheduler = self._build_scheduler(total_steps)

        self.scaler: Optional[torch.cuda.amp.GradScaler] = None
        if config.use_amp and self.device.type == "cuda":
            self.scaler = torch.cuda.amp.GradScaler()

        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.best_val_loss = float("inf")
        self.global_step = 0

    # ------------------------------------------------------------------
    # Optimiser & scheduler
    # ------------------------------------------------------------------

    def _build_optimizer(self) -> torch.optim.AdamW:
        # Separate weight-decay from bias / LayerNorm parameters
        decay_params = []
        no_decay_params = []
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                if "bias" in name or "norm" in name:
                    no_decay_params.append(param)
                else:
                    decay_params.append(param)

        return torch.optim.AdamW(
            [
                {"params": decay_params, "weight_decay": self.config.weight_decay},
                {"params": no_decay_params, "weight_decay": 0.0},
            ],
            lr=self.config.learning_rate,
            betas=(self.config.beta1, self.config.beta2),
        )

    def _build_scheduler(self, total_steps: int):
        warmup = self.config.warmup_steps
        min_lr = self.config.learning_rate * self.config.min_lr_fraction

        def lr_lambda(step: int) -> float:
            if step < warmup:
                return step / max(1, warmup)
            progress = (step - warmup) / max(1, total_steps - warmup)
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return self.config.min_lr_fraction + (1 - self.config.min_lr_fraction) * cosine

        return torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)

    # ------------------------------------------------------------------
    # Training / evaluation steps
    # ------------------------------------------------------------------

    def _train_epoch(self, epoch: int) -> float:
        self.model.train()
        total_loss = 0.0
        num_batches = len(self.train_loader)

        try:
            from tqdm import tqdm
            batches = tqdm(
                self.train_loader,
                desc=f"Epoch {epoch}",
                leave=False,
            )
        except ImportError:
            batches = self.train_loader

        for batch_idx, (x, y) in enumerate(batches):
            x, y = x.to(self.device), y.to(self.device)

            if self.scaler is not None:
                with torch.cuda.amp.autocast():
                    _, loss = self.model(x, targets=y)
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.config.grad_clip
                )
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                _, loss = self.model(x, targets=y)
                loss.backward()
                nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.config.grad_clip
                )
                self.optimizer.step()

            self.scheduler.step()
            self.optimizer.zero_grad(set_to_none=True)

            total_loss += loss.item()
            self.global_step += 1

            if hasattr(batches, "set_postfix"):
                batches.set_postfix(
                    loss=f"{loss.item():.4f}",
                    lr=f"{self.scheduler.get_last_lr()[0]:.2e}",
                )

        return total_loss / num_batches

    @torch.no_grad()
    def _evaluate(self) -> float:
        if self.val_loader is None:
            return float("inf")
        self.model.eval()
        total_loss = 0.0
        for x, y in self.val_loader:
            x, y = x.to(self.device), y.to(self.device)
            _, loss = self.model(x, targets=y)
            total_loss += loss.item()
        return total_loss / len(self.val_loader)

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    def _save_checkpoint(self, epoch: int, val_loss: float, tag: str = "") -> Path:
        suffix = f"_epoch{epoch:03d}" if not tag else f"_{tag}"
        ckpt_path = self.output_dir / f"checkpoint{suffix}.pt"
        torch.save(
            {
                "epoch": epoch,
                "global_step": self.global_step,
                "model_state": self.model.state_dict(),
                "optimizer_state": self.optimizer.state_dict(),
                "val_loss": val_loss,
                "model_config": asdict(self.model.config),
                "training_config": asdict(self.config),
            },
            ckpt_path,
        )
        return ckpt_path

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def train(self) -> None:
        """Run the full training loop."""
        cfg = self.config
        print(self.model.parameter_summary())
        print(
            f"Training for {cfg.num_epochs} epoch(s), "
            f"{len(self.train_loader)} batches/epoch"
        )

        history = []
        t0 = time.time()

        for epoch in range(1, cfg.num_epochs + 1):
            train_loss = self._train_epoch(epoch)
            val_loss = self._evaluate()

            elapsed = time.time() - t0
            lr = self.scheduler.get_last_lr()[0]
            print(
                f"Epoch {epoch:3d}/{cfg.num_epochs} | "
                f"train_loss={train_loss:.4f} | "
                f"val_loss={val_loss:.4f} | "
                f"lr={lr:.2e} | "
                f"elapsed={elapsed:.0f}s"
            )

            history.append(
                {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss}
            )

            # Save periodic checkpoint
            if epoch % cfg.save_every_epochs == 0:
                ckpt = self._save_checkpoint(epoch, val_loss)
                print(f"  Checkpoint saved: {ckpt.name}")

            # Save best checkpoint
            if cfg.keep_best and val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                ckpt = self._save_checkpoint(epoch, val_loss, tag="best")
                print(f"  New best model: val_loss={val_loss:.4f}")

        # Save training history
        with open(self.output_dir / "training_history.json", "w") as f:
            json.dump(history, f, indent=2)

        # Save final checkpoint
        final_ckpt = self._save_checkpoint(cfg.num_epochs, val_loss, tag="final")
        print(f"\nTraining complete. Final checkpoint: {final_ckpt}")


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def load_checkpoint(
    checkpoint_path: str,
    device: Optional[str] = None,
) -> dict:
    """Load a checkpoint dict from disk."""
    if device is None:
        device = (
            "cuda" if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available()
            else "cpu"
        )
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    return ckpt


def load_model_from_checkpoint(
    checkpoint_path: str,
    device: Optional[str] = None,
) -> GPTLanguageModel:
    """Reconstruct and return a model from a checkpoint file."""
    ckpt = load_checkpoint(checkpoint_path, device)
    config = ModelConfig(**ckpt["model_config"])
    model = GPTLanguageModel(config)
    model.load_state_dict(ckpt["model_state"])
    return model
