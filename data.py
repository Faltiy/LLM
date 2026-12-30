"""The character-level tokenizer and the batch sampler, shared by the notebooks and scripts."""

import torch


def make_tokenizer(chars):
    """Return encode() and decode() for a vocabulary; a character's position in chars is its id."""
    string_to_int = {ch: i for i, ch in enumerate(chars)}
    int_to_string = {i: ch for i, ch in enumerate(chars)}

    def encode(s):
        return [string_to_int[c] for c in s]

    def decode(ids):
        return ''.join([int_to_string[i] for i in ids])

    return encode, decode


def get_batch(split_data, block_size, batch_size, device='cpu'):
    """Pick random blocks from split_data: inputs x and targets y, both (batch_size, block_size)."""
    # The last start position leaves room for the extra character y needs at the end
    ix = torch.randint(len(split_data) - block_size, (batch_size,))
    x = torch.stack([split_data[i:i + block_size] for i in ix])
    y = torch.stack([split_data[i + 1:i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)
