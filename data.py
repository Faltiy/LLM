"""The character-level tokenizer and the batch sampler, shared by the notebooks and scripts."""

from collections.abc import Callable, Iterable

import torch


def make_tokenizer(
    chars: Iterable[str],
) -> tuple[Callable[[str], list[int]], Callable[[Iterable[int] | torch.Tensor], str]]:
    """Return encode() and decode() for a vocabulary; a character's position in chars is its id."""
    chars = list(chars)  # chars is read twice below, and a generator can only be read once
    if len(set(chars)) != len(chars):
        raise ValueError('chars has duplicates, so some ids would never be used')

    string_to_int = {ch: i for i, ch in enumerate(chars)}
    int_to_string = dict(enumerate(chars))

    def encode(s: str) -> list[int]:
        return [string_to_int[c] for c in s]

    def decode(ids: Iterable[int] | torch.Tensor) -> str:
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()  # looping over a tensor gives tensors, which aren't keys of int_to_string
        return ''.join([int_to_string[i] for i in ids])

    return encode, decode


def split_data(data: torch.Tensor, train_share: float = 0.8) -> dict[str, torch.Tensor]:
    """Cut data in two: the first part for training ('train'), the rest for validation ('val')."""
    n = int(train_share * len(data))
    return {'train': data[:n], 'val': data[n:]}


def get_batch(
    tokens: torch.Tensor,
    block_size: int,
    batch_size: int,
    device: str | torch.device = 'cpu',
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pick random blocks from tokens: inputs x and targets y, both (batch_size, block_size).

    generator is an optional source of random numbers, separate from PyTorch's global one.
    """
    if block_size < 1 or batch_size < 1:
        raise ValueError(f'block_size and batch_size must be at least 1, not {block_size} and {batch_size}')
    if len(tokens) <= block_size:
        raise ValueError(f'a block of {block_size} needs at least {block_size + 1} tokens, not {len(tokens)}')

    # The last start position leaves room for the extra character y needs at the end
    ix = torch.randint(len(tokens) - block_size, (batch_size,), generator=generator)
    # Row i holds the positions ix[i], ix[i] + 1, ..., ix[i] + block_size
    chunks = tokens[ix[:, None] + torch.arange(block_size + 1)]
    return chunks[:, :-1].to(device), chunks[:, 1:].to(device)
