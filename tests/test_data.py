from pathlib import Path

import pytest
import torch

from data import get_batch, make_tokenizer

BOOK = Path(__file__).parent.parent / 'wizard_of_oz.txt'


@pytest.fixture(scope='module')
def text():
    return BOOK.read_text(encoding='utf-8')


@pytest.fixture(scope='module')
def tokenizer(text):
    return make_tokenizer(sorted(set(text)))


@pytest.mark.parametrize('s', ['', 'hello', 'Dorothy and Toto\n'])
def test_decode_reverses_encode(tokenizer, s):
    encode, decode = tokenizer
    assert decode(encode(s)) == s


def test_decode_reverses_encode_for_the_whole_book(tokenizer, text):
    encode, decode = tokenizer
    assert decode(encode(text)) == text


def test_ids_are_positions_in_the_vocabulary():
    encode, decode = make_tokenizer(['a', 'b', 'c'])
    assert encode('cab') == [2, 0, 1]
    assert decode([2, 0, 1]) == 'cab'


def test_encode_rejects_a_character_outside_the_vocabulary():
    encode, _ = make_tokenizer(['a', 'b', 'c'])
    with pytest.raises(KeyError):
        encode('abz')


@pytest.mark.parametrize('block_size, batch_size', [(8, 4), (64, 128), (1, 1)])
def test_batch_shapes(block_size, batch_size):
    x, y = get_batch(torch.arange(1000), block_size, batch_size)
    assert x.shape == (batch_size, block_size)
    assert y.shape == (batch_size, block_size)
    assert x.dtype == y.dtype == torch.int64


def test_targets_are_the_inputs_shifted_by_one():
    # Each value is its own position, so the character after x[t] is x[t] + 1
    x, y = get_batch(torch.arange(1000), block_size=8, batch_size=64)
    assert torch.equal(x[:, 1:], y[:, :-1])
    assert torch.equal(y, x + 1)


def test_batches_reach_both_ends_of_the_data():
    # 10 characters and blocks of 8 leave two start positions, 0 and 1.
    # With 200 blocks, the chance of missing one of them is about 1 in 10**60.
    x, y = get_batch(torch.arange(10), block_size=8, batch_size=200)
    assert set(x[:, 0].tolist()) == {0, 1}
    assert y.max() == 9
