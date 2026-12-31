"""The character-level tokenizer and the batch samplers, shared by the notebooks and scripts."""

import mmap
import os
import random
from collections.abc import Callable, Iterable
from typing import Literal

import torch


def make_tokenizer(
    chars: Iterable[str],
    unknown: Literal['error', 'skip'] = 'error',
) -> tuple[Callable[[str], list[int]], Callable[[Iterable[int] | torch.Tensor], str]]:
    """Return encode() and decode() for a vocabulary; a character's position in chars is its id.

    unknown says what encode() does with a character that isn't in chars: 'error' raises
    KeyError, 'skip' leaves it out.
    """
    if unknown not in ('error', 'skip'):
        raise ValueError(f"unknown must be 'error' or 'skip', not {unknown!r}")
    chars = list(chars)  # chars is read twice below, and a generator can only be read once
    if len(set(chars)) != len(chars):
        raise ValueError('chars has duplicates, so some ids would never be used')

    string_to_int = {ch: i for i, ch in enumerate(chars)}
    int_to_string = dict(enumerate(chars))

    def encode(s: str) -> list[int]:
        if unknown == 'skip':
            return [string_to_int[c] for c in s if c in string_to_int]
        return [string_to_int[c] for c in s]

    def decode(ids: Iterable[int] | torch.Tensor) -> str:
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()  # looping over a tensor gives tensors, which aren't keys of int_to_string
        return ''.join([int_to_string[i] for i in ids])

    return encode, decode


def load_vocab(path: str | os.PathLike[str]) -> list[str]:
    """Read the characters that data_extract.py wrote to vocab.txt; return them sorted.

    The file has one character per line, and one of those characters is the newline itself,
    so splitting on newlines would lose it. Like the course, take the set of the whole text.
    """
    with open(path, encoding='utf-8', newline='') as f:
        return sorted(set(f.read()))


def get_random_chunk(
    path: str | os.PathLike[str],
    block_size: int,
    batch_size: int,
    encode: Callable[[str], list[int]],
    rng: random.Random | None = None,
) -> torch.Tensor:
    """Read block_size * batch_size - 1 bytes from a random place in a big text file; return them encoded.

    mmap lets the operating system read just those bytes, so the file is never loaded whole.
    A random byte can land inside a character that takes several bytes, so bytes that don't
    decode are dropped, and the chunk can come out a few characters short. rng is an optional
    source of random numbers; without one, Python's random module picks the start.
    """
    chunk_bytes = block_size * batch_size - 1
    with open(path, 'rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        if len(mm) < chunk_bytes:
            raise ValueError(f'{path} has {len(mm)} bytes, fewer than the {chunk_bytes} a chunk needs')
        start = (rng or random).randint(0, len(mm) - chunk_bytes)
        mm.seek(start)
        block = mm.read(chunk_bytes)
    text = block.decode('utf-8', errors='ignore').replace('\r', '')
    return torch.tensor(encode(text), dtype=torch.long)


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
    # The two slices overlap. Masking a target in place must not change an input.
    return chunks[:, :-1].to(device), chunks[:, 1:].to(device, copy=True)
