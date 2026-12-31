import numpy as np

from corpus_check import check_sample, count_characters, piece_bounds, split_edges


def test_split_edges_drops_only_characters_cut_by_the_chunk():
    text = 'aé€😀b'.encode()  # 1, 2, 3 and 4 bytes
    assert split_edges(text) == (0, len(text))
    assert split_edges(text[2:]) == (1, len(text) - 2)  # starts inside é
    assert split_edges(text[:-2]) == (0, len(text) - 5)  # ends inside 😀
    assert split_edges(b'\x80\x80\x80\x80a') == (3, 5)  # never skips more than a character's tail


def test_check_sample_counts_carriage_returns_and_bad_bytes(tmp_path):
    path = tmp_path / 'text.txt'
    path.write_bytes(b'ab\r\ncd\xffef\r\n' * 100)
    report = check_sample(path, 50, 20, seed=1)
    assert report.bytes == 1000
    assert report.edge_bytes == 0  # all ASCII, so a chunk never cuts a character
    assert 170 <= report.carriage_returns <= 190  # 2 in every 11 bytes
    assert 85 <= report.bad_bytes <= 95  # 1 in every 11


def test_count_characters_counts_across_pieces(tmp_path):
    path = tmp_path / 'text.txt'
    path.write_text('é' * 7 + 'x\n', encoding='utf-8', newline='')
    bounds = piece_bounds(path, piece_bytes=3)
    assert bounds[0] == (0, 4)  # moved off the middle of an é
    assert bounds[-1][1] == path.stat().st_size
    counts = count_characters([path], workers=1)
    assert counts[ord('é')] == 7 and counts[ord('x')] == 1 and counts[ord('\n')] == 1
    assert counts.sum() == 9
    assert counts.dtype == np.int64
