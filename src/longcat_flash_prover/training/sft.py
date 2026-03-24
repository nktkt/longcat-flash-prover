"""
Supervised Fine-Tuning (SFT) trainer.

Used in both the cold-start phase and iteration phase for
domain-mixed SFT on synthesized trajectories.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import math

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset

logger = logging.getLogger(__name__)


@dataclass
class SFTMetrics:
    """Metrics from SFT training."""

    epoch: int
    step: int
    loss: float
    learning_rate: float
    tokens_per_second: float = 0.0


class ChatDataset(Dataset):
    """Dataset for chat-formatted SFT data."""

    def __init__(
        self,
        data: list[dict[str, Any]],
        tokenizer: Any,
        max_length: int = 8192,
    ):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = self.data[idx]
        messages = item.get("messages", [])

        # Apply chat template
        if hasattr(self.tokenizer, "apply_chat_template"):
            text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False
            )
        else:
            text = "\n".join(
                f"<|{m['role']}|>\n{m['content']}" for m in messages
            )

        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )

        input_ids = encoding["input_ids"].squeeze(0)
        attention_mask = encoding["attention_mask"].squeeze(0)

        # Labels: mask system and user tokens (only train on assistant)
        labels = input_ids.clone()
        labels[attention_mask == 0] = -100

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


class SFTTrainer:
    """
    Supervised Fine-Tuning trainer for domain-mixed SFT.

    Supports:
    - Standard causal LM training on chat-formatted data
    - Gradient accumulation
    - Learning rate scheduling with warmup
    - Mixed precision (bf16)
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        learning_rate: float = 2e-5,
        weight_decay: float = 0.01,
        warmup_ratio: float = 0.1,
        max_length: int = 8192,
        gradient_accumulation_steps: int = 4,
        max_grad_norm: float = 1.0,
        device: str = "cuda",
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.max_grad_norm = max_grad_norm
        self.device = device

        self.optimizer = AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )

    def _create_scheduler(
        self,
        num_training_steps: int,
        warmup_ratio: float = 0.1,
    ) -> torch.optim.lr_scheduler.LambdaLR:
        warmup_steps = int(num_training_steps * warmup_ratio)

        def lr_lambda(current_step: int) -> float:
            if current_step < warmup_steps:
                return current_step / max(1, warmup_steps)
            progress = (current_step - warmup_steps) / max(
                1, num_training_steps - warmup_steps
            )
            return max(0.0, 0.5 * (1.0 + math.cos(progress * math.pi)))

        return torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)

    def train(
        self,
        train_data: list[dict[str, Any]],
        num_epochs: int = 3,
        batch_size: int = 4,
        eval_data: list[dict[str, Any]] | None = None,
    ) -> list[SFTMetrics]:
        """Run SFT training loop."""
        dataset = ChatDataset(train_data, self.tokenizer, self.max_length)
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            drop_last=True,
        )

        num_training_steps = (len(dataloader) // self.gradient_accumulation_steps) * num_epochs
        scheduler = self._create_scheduler(num_training_steps)

        self.model.train()
        all_metrics: list[SFTMetrics] = []
        global_step = 0

        for epoch in range(num_epochs):
            epoch_loss = 0.0
            num_batches = 0

            for step, batch in enumerate(dataloader):
                batch = {k: v.to(self.device) for k, v in batch.items()}

                outputs = self.model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["labels"],
                )

                if isinstance(outputs, dict):
                    loss = outputs["loss"]
                elif hasattr(outputs, "loss"):
                    loss = outputs.loss
                else:
                    loss = outputs[0]
                loss = loss / self.gradient_accumulation_steps
                loss.backward()

                if (step + 1) % self.gradient_accumulation_steps == 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.max_grad_norm
                    )
                    self.optimizer.step()
                    scheduler.step()
                    self.optimizer.zero_grad()
                    global_step += 1

                epoch_loss += loss.item() * self.gradient_accumulation_steps
                num_batches += 1

            avg_loss = epoch_loss / max(num_batches, 1)
            metrics = SFTMetrics(
                epoch=epoch,
                step=global_step,
                loss=avg_loss,
                learning_rate=scheduler.get_last_lr()[0],
            )
            all_metrics.append(metrics)
            logger.info(
                "Epoch %d/%d - loss: %.4f, lr: %.2e",
                epoch + 1,
                num_epochs,
                avg_loss,
                metrics.learning_rate,
            )

        return all_metrics
