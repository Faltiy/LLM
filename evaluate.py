"""Measuring the loss during training, shared by the notebooks."""

import math
import os
import random
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager

import torch
import torch.nn as nn

from data import get_batch, get_random_chunk

Batch = tuple[torch.Tensor, torch.Tensor]


def fixed_batches(tokens: torch.Tensor, block_size: int, batch_size: int, count: int, seed: int) -> list[Batch]:
    """Pick count batches from tokens once, with their own seed; return them to score on every time.

    Random batches give each loss report different text, so two reports differ by chance as
    well as by training. Fixed ones make the reports, and two runs with the same seed, comparable.
    The batches stay on the CPU; estimate_loss moves each one to the device when it needs it.
    """
    generator = torch.Generator().manual_seed(seed)  # PyTorch's own sequence, and so training, is untouched
    return [get_batch(tokens, block_size, batch_size, generator=generator) for _ in range(count)]


def fixed_file_batches(
    path: str | os.PathLike[str],
    block_size: int,
    batch_size: int,
    count: int,
    seed: int,
    encode: Callable[[str], list[int]],
) -> list[Batch]:
    """Like fixed_batches, but each batch comes from its own chunk of a big file, as in training."""
    rng = random.Random(seed)
    generator = torch.Generator().manual_seed(seed)
    batches = []
    for _ in range(count):
        chunk = get_random_chunk(path, block_size, batch_size, encode, rng=rng)
        batches.append(get_batch(chunk, block_size, batch_size, generator=generator))
    return batches


@contextmanager
def evaluating(model: nn.Module) -> Iterator[None]:
    """Turn off dropout and gradients, restoring the previous mode even on interruption."""
    was_training = model.training
    try:
        model.eval()
        with torch.no_grad():
            yield
    finally:
        model.train(was_training)


def estimate_loss(
    model: nn.Module,
    splits: Mapping[str, torch.Tensor | Callable[[], Batch]],
    block_size: int,
    batch_size: int,
    eval_batches: int,
    device: str | torch.device = 'cpu',
    fixed: Mapping[str, Sequence[Batch]] | None = None,
) -> dict[str, float]:
    """Average the loss over batches from each split, with dropout off.

    A split in splits gets eval_batches random batches: from its tokens, or from calling it
    when it is a function that returns a batch. A split in fixed is scored on its batches,
    the same ones every time (see fixed_batches).
    """
    averages = {}
    with evaluating(model):
        for split, source in splits.items():
            losses = torch.zeros(eval_batches)
            for k in range(eval_batches):
                if callable(source):
                    x, y = source()
                else:
                    x, y = get_batch(source, block_size, batch_size, device)
                losses[k] = model(x.to(device), y.to(device))[1].item()
            averages[split] = losses.mean().item()
        for split, batches in (fixed or {}).items():
            if split in averages:
                raise ValueError(f'{split!r} is in both splits and fixed')
            total = sum(model(x.to(device), y.to(device))[1].item() for x, y in batches)
            averages[split] = total / len(batches)
    if not all(math.isfinite(value) for value in averages.values()):
        raise FloatingPointError('Nonfinite loss. Check the model before saving or continuing.')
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
