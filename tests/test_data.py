import random
from pathlib import Path

import pytest
import torch

from data import get_batch, get_random_chunk, load_vocab, make_tokenizer, split_data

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


def test_cpu_inputs_and_targets_can_be_masked_independently():
    tokens = torch.arange(12)
    x, y = get_batch(tokens, block_size=4, batch_size=2)
    original_x, original_y = x.clone(), y.clone()
    x[:, 1] = -1
    assert torch.equal(y, original_y)
    y[:, 1] = -100
    assert torch.equal(x[:, 2], original_x[:, 2])
    assert torch.equal(tokens, torch.arange(12))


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


SAMPLE = 'café ☃ naïve\n'  # most characters take two or three bytes in UTF-8


@pytest.fixture
def big_file(tmp_path):
    """About 200 KB of SAMPLE, with Windows line endings."""
    path = tmp_path / 'output_train.txt'
    path.write_bytes((SAMPLE.replace('\n', '\r\n') * 12000).encode('utf-8'))
    return path


def test_random_chunk_has_at_most_block_size_times_batch_size_characters(big_file):
    encode, _ = make_tokenizer(sorted(set(SAMPLE)))
    chunk = get_random_chunk(big_file, block_size=8, batch_size=4, encode=encode)
    assert chunk.dtype == torch.int64
    # 31 bytes; characters of two or three bytes make it fewer characters, never more
    assert 10 <= len(chunk) <= 31


def test_random_chunks_decode_and_drop_carriage_returns(big_file):
    # Random offsets land inside multi-byte characters; those bytes are dropped, not an error
    encode, decode = make_tokenizer(sorted(set(SAMPLE)))
    rng = random.Random(1337)
    for _ in range(200):
        text = decode(get_random_chunk(big_file, block_size=16, batch_size=8, encode=encode, rng=rng))
        assert '\r' not in text
        assert text in SAMPLE * 20  # a piece of the real text, nothing invented


def test_random_chunks_come_from_all_over_the_file(tmp_path):
    path = tmp_path / 'digits.txt'
    raw = ''.join(f'{i:06d}' for i in range(20000)).encode('ascii')  # 120,000 bytes
    path.write_bytes(raw)
    encode, decode = make_tokenizer([str(d) for d in range(10)])

    # Draw the start positions from a copy of the same generator, so we know where each chunk began
    starts_rng = random.Random(7)
    starts = []
    rng = random.Random(7)
    for _ in range(300):
        text = decode(get_random_chunk(path, block_size=4, batch_size=4, encode=encode, rng=rng))
        start = starts_rng.randint(0, len(raw) - 15)
        starts.append(start)
        assert text.encode('ascii') == raw[start:start + 15]  # the bytes at that place
    assert min(starts) < 12000 and max(starts) > 108000


def test_random_chunk_rejects_a_file_shorter_than_a_chunk(tmp_path):
    path = tmp_path / 'short.txt'
    path.write_bytes(b'abc')
    encode, _ = make_tokenizer(['a', 'b', 'c'])
    with pytest.raises(ValueError, match='fewer than'):
        get_random_chunk(path, block_size=4, batch_size=4, encode=encode)


def test_random_chunks_repeat_with_the_same_seed(big_file):
    encode, _ = make_tokenizer(sorted(set(SAMPLE)))
    first, second = (
        get_random_chunk(big_file, 16, 8, encode, rng=random.Random(3)) for _ in range(2)
    )
    assert torch.equal(first, second)


def test_batches_from_a_random_chunk(big_file):
    encode, _ = make_tokenizer(sorted(set(SAMPLE)))
    chunk = get_random_chunk(big_file, block_size=8, batch_size=32, encode=encode)
    x, y = get_batch(chunk, block_size=8, batch_size=32)
    assert x.shape == y.shape == (32, 8)
    assert torch.equal(x[:, 1:], y[:, :-1])
