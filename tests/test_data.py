from pathlib import Path

import pytest
import torch

from data import get_batch, load_vocab, make_tokenizer, split_data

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


def test_decode_rejects_an_unknown_id():
    _, decode = make_tokenizer(['a', 'b', 'c'])
    with pytest.raises(KeyError):
        decode([0, 3])


def test_decode_accepts_a_tensor():
    _, decode = make_tokenizer(['a', 'b', 'c'])
    assert decode(torch.tensor([2, 0, 1])) == 'cab'


def test_tokenizer_rejects_duplicates():
    with pytest.raises(ValueError, match='duplicates'):
        make_tokenizer(['a', 'b', 'a'])


def test_tokenizer_accepts_a_generator():
    encode, decode = make_tokenizer(ch for ch in 'abc')
    assert decode(encode('cab')) == 'cab'


def test_split_keeps_every_token_in_order():
    splits = split_data(torch.arange(10))
    assert splits['train'].tolist() == [0, 1, 2, 3, 4, 5, 6, 7]
    assert splits['val'].tolist() == [8, 9]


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


@pytest.mark.parametrize('length, block_size, batch_size', [(8, 8, 4), (0, 1, 1), (10, 0, 4), (10, 8, 0), (10, -1, 4)])
def test_batch_rejects_impossible_sizes(length, block_size, batch_size):
    with pytest.raises(ValueError):
        get_batch(torch.arange(length), block_size, batch_size)


def test_batch_goes_to_the_device():
    x, y = get_batch(torch.arange(10), block_size=8, batch_size=2, device='meta')
    assert x.device.type == y.device.type == 'meta'


def test_a_generator_repeats_batches_and_leaves_the_global_one_alone():
    before = torch.get_rng_state()
    first, second = (
        get_batch(torch.arange(1000), 8, 4, generator=torch.Generator().manual_seed(1))[0] for _ in range(2)
    )
    assert torch.equal(first, second)
    assert torch.equal(torch.get_rng_state(), before)


def test_skip_leaves_out_characters_outside_the_vocabulary():
    encode, decode = make_tokenizer(['a', 'b', 'c'], unknown='skip')
    assert encode('abz☃c') == [0, 1, 2]
    assert decode(encode('abz☃c')) == 'abc'


def test_unknown_must_be_error_or_skip():
    with pytest.raises(ValueError):
        make_tokenizer(['a'], unknown='replace')  # type: ignore[arg-type]


def test_load_vocab_keeps_the_newline(tmp_path):
    # data_extract.py writes one character per line, and the newline is one of them
    chars = sorted(['\n', ' ', 'a', 'é', '☃'])
    path = tmp_path / 'vocab.txt'
    path.write_bytes(''.join(c + '\n' for c in chars).encode('utf-8'))
    assert load_vocab(path) == chars

