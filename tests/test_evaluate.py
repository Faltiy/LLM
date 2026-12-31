import pytest
import torch

from data import make_tokenizer
from evaluate import estimate_loss, fixed_batches, fixed_file_batches
from model import GPTConfig, GPTLanguageModel

CONFIG = GPTConfig(vocab_size=11, block_size=8, n_embd=12, n_head=3, n_layer=2)
TOKENS = torch.arange(200) % 11


def test_the_fixed_validation_loss_is_the_same_every_time():
    model = GPTLanguageModel(CONFIG).train()
    val = fixed_batches(TOKENS, 8, 4, 3, seed=1)
    first = estimate_loss(model, {'train': TOKENS}, 8, 4, 2, fixed={'val': val})
    second = estimate_loss(model, {'train': TOKENS}, 8, 4, 2, fixed={'val': val})
    assert first['val'] == second['val']
    assert set(first) == {'train', 'val'}
    assert model.training  # back in training mode


def test_fixed_batches_repeat_with_the_seed_and_leave_torch_alone():
    state = torch.random.get_rng_state()
    a = fixed_batches(TOKENS, 8, 4, 3, seed=1)
    assert torch.equal(torch.random.get_rng_state(), state)  # training's random batches don't change
    b = fixed_batches(TOKENS, 8, 4, 3, seed=1)
    c = fixed_batches(TOKENS, 8, 4, 3, seed=2)
    assert len(a) == 3
    assert all(torch.equal(x1, x2) and torch.equal(y1, y2) for (x1, y1), (x2, y2) in zip(a, b))
    assert not all(torch.equal(x1, x2) for (x1, _), (x2, _) in zip(a, c))
    for x, y in a:
        assert x.shape == y.shape == (4, 8)
        assert torch.equal(x[:, 1:], y[:, :-1])


def test_fixed_file_batches_repeat_with_the_seed(tmp_path):
    path = tmp_path / 'val.txt'
    path.write_text('abcdefghij' * 200, encoding='utf-8')
    encode, _ = make_tokenizer('abcdefghij')
    a = fixed_file_batches(path, 8, 4, 3, 1, encode)
    b = fixed_file_batches(path, 8, 4, 3, 1, encode)
    assert all(torch.equal(x1, x2) for (x1, _), (x2, _) in zip(a, b))
    assert a[0][0].shape == (4, 8)


def test_estimate_loss_takes_a_function_for_a_split():
    model = GPTLanguageModel(CONFIG)
    batch = fixed_batches(TOKENS, 8, 4, 1, seed=1)[0]
    losses = estimate_loss(model, {'train': lambda: batch}, 8, 4, 2, fixed={'val': [batch]})
    assert losses['train'] == pytest.approx(losses['val'])


def test_a_split_cannot_be_both_random_and_fixed():
    model = GPTLanguageModel(CONFIG)
    with pytest.raises(ValueError):
        estimate_loss(model, {'val': TOKENS}, 8, 4, 1, fixed={'val': fixed_batches(TOKENS, 8, 4, 1, seed=1)})
