"""Measuring the loss during training, shared by the notebooks."""

import math
from collections.abc import Mapping

import torch
import torch.nn as nn

from data import get_batch


@torch.no_grad()
def estimate_loss(
    model: nn.Module,
    splits: Mapping[str, torch.Tensor],
    block_size: int,
    batch_size: int,
    eval_batches: int,
    device: str | torch.device = 'cpu',
) -> dict[str, float]:
    """Average the loss over eval_batches random batches from each split, with dropout off."""
    averages = {}
    was_training = model.training
    model.eval()
    try:
        for split, tokens in splits.items():
            losses = torch.zeros(eval_batches)
            for k in range(eval_batches):
                x, y = get_batch(tokens, block_size, batch_size, device)
                losses[k] = model(x, y)[1].item()
            averages[split] = losses.mean().item()
    finally:
        model.train(was_training)  # back to the mode it was in, even after an error
    return averages


def record_loss(history: dict[str, list], step: int, losses: Mapping[str, float]) -> None:
    """Add the losses to history and print them."""
    history.setdefault('step', []).append(step)
    for split, loss in losses.items():
        history.setdefault(split, []).append(loss)
    print(
        f"step: {step}, train loss: {losses['train']:.3f}, val loss: {losses['val']:.3f}, "
        f"perplexity: {math.exp(losses['val']):.1f}"
    )
