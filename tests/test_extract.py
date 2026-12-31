import io
import lzma
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

import data_extract

SCRIPT = Path(__file__).parent.parent / 'data_extract.py'


def write_subset(path, pages):
    """Write pages as an xz-compressed tar of .txt files, the way OpenWebText stores them."""
    with tarfile.open(path, 'w:xz') as archive:
        for i, page in enumerate(pages):
            raw = page.encode('utf-8')
            info = tarfile.TarInfo(f'{i:07d}-page.txt')
            info.size = len(raw)
            archive.addfile(info, io.BytesIO(raw))


@pytest.fixture
def corpus(tmp_path):
    """Twenty subset files of three pages each; every page names its file and its number."""
    folder = tmp_path / 'openwebtext'
    folder.mkdir()
    for n in range(20):
        write_subset(folder / f'urlsf_subset{n:02d}_data.xz',
                     [f'File {n}, page {p}: café ☃ naïve\r\nSecond line.' for p in range(3)])
    (folder / 'openwebtext.tar.xz').write_bytes(b'not a subset')  # the download itself
    (folder / 'notes.txt').write_text('not an .xz file')
    return folder


def test_lists_only_the_subset_files(corpus):
    files = data_extract.xz_files_in(corpus)
    assert len(files) == 20
    assert 'openwebtext.tar.xz' not in files


def test_split_is_90_10_with_no_file_in_both():
    files = [f'{n}.xz' for n in range(100)]
    train, val = data_extract.split_files(files)
    assert (len(train), len(val)) == (90, 10)
    assert set(train).isdisjoint(val)
    assert set(train) | set(val) == set(files)


def test_split_is_the_same_every_time():
    files = [f'{n}.xz' for n in range(100)]
    assert data_extract.split_files(files) == data_extract.split_files(files)


def test_sample_rate_keeps_that_share_of_the_files():
    files = [f'{n}.xz' for n in range(1000)]
    train, val = data_extract.split_files(files, sample_rate=0.01)
    assert (len(train), len(val)) == (9, 1)


def test_a_tiny_sample_still_has_both_splits():
    train, val = data_extract.split_files([f'{n}.xz' for n in range(20)], sample_rate=0.01)
    assert len(train) >= 1 and len(val) >= 1


def test_reads_pages_without_tar_headers(tmp_path):
    path = tmp_path / 'subset.xz'
    write_subset(path, ['First page.', 'Second page.\n'])
    text, chars, documents, cp1252, broken = data_extract.read_xz(path)
    assert text == 'First page.\nSecond page.\n'
    assert '\0' not in text and 'page.txt' not in text  # nothing from the tar headers
    assert chars == set(text)
    assert (documents, cp1252, broken) == (2, 0, 0)


def test_reads_a_plain_xz_text_file(tmp_path):
    path = tmp_path / 'plain.xz'
    with lzma.open(path, 'wt', encoding='utf-8') as f:
        f.write('Just text,\r\nno tar.')
    text, _, documents, _, _ = data_extract.read_xz(path)
    assert text == 'Just text,\nno tar.\n'
    assert documents == 1


def write_raw_pages(path, pages):
    """Like write_subset, but the pages are bytes, so they can be in any encoding."""
    with tarfile.open(path, 'w:xz') as archive:
        for i, raw in enumerate(pages):
            info = tarfile.TarInfo(f'{i:07d}-page.txt')
            info.size = len(raw)
            archive.addfile(info, io.BytesIO(raw))


def test_reads_a_windows_1252_page_with_its_quotes(tmp_path):
    path = tmp_path / 'cp1252.xz'
    page = '\u201cThat\u2019s not for me to do,\u201d he said \u2013 for \u00a35, no more.'
    write_raw_pages(path, [page.encode('cp1252')])
    text, _, _, cp1252, broken = data_extract.read_xz(path)
    assert text == page + '\n'
    assert '\ufffd' not in text
    assert (cp1252, broken) == (1, 0)


def test_keeps_real_utf8_on_a_page_with_one_windows_1252_byte():
    raw = 'café ☃ '.encode('utf-8') + b"don\x92t"
    assert data_extract.decode(raw) == ('café ☃ don\u2019t', 'cp1252')


def test_keeps_a_replacement_character_the_page_already_had():
    raw = 'Cuf\ufffdn '.encode('utf-8') + b'it\x92s'
    assert data_extract.decode(raw) == ('Cuf\ufffdn it\u2019s', 'cp1252')


def test_utf8_pages_take_the_utf8_path():
    assert data_extract.decode('naïve ☃'.encode('utf-8')) == ('naïve ☃', 'utf-8')


def test_another_encoding_is_replaced_not_turned_into_nonsense():
    raw = 'Привет, мир'.encode('cp1251')  # Cyrillic letters are bytes that fail several in a row
    text, how = data_extract.decode(raw)
    assert how == 'replaced'
    assert text.startswith('\ufffd') and text.endswith('\ufffd')
    assert ', ' in text


def test_bytes_undefined_in_windows_1252_become_replacement_characters():
    assert data_extract.decode(b'a\x81b') == ('a\ufffdb', 'cp1252')


def test_counts_pages_with_broken_utf8(tmp_path):
    path = tmp_path / 'broken.xz'
    write_raw_pages(path, [b'Fine.', 'Мир'.encode('cp1251'), b'caf\xc3'])  # the last ends inside a character
    text, _, documents, cp1252, broken = data_extract.read_xz(path)
    assert (documents, cp1252, broken) == (3, 1, 1)
    assert 'caf\u00c3' in text  # a lone byte, read as Windows-1252


def test_script_writes_both_splits_and_the_vocabulary(corpus, tmp_path):
    out = tmp_path / 'out'
    result = subprocess.run(
        [sys.executable, str(SCRIPT), '--input', str(corpus), '--output-dir', str(out), '--workers', '2'],
        capture_output=True, text=True, encoding='utf-8', timeout=120,
    )
    assert result.returncode == 0, result.stderr

    train = (out / 'output_train.txt').read_text(encoding='utf-8')
    val = (out / 'output_val.txt').read_text(encoding='utf-8')
    train_files = {line.split(',')[0] for line in train.splitlines() if line.startswith('File')}
    val_files = {line.split(',')[0] for line in val.splitlines() if line.startswith('File')}
    assert (len(train_files), len(val_files)) == (18, 2)
    assert train_files.isdisjoint(val_files)
    assert train.count('page') == 18 * 3 and val.count('page') == 2 * 3  # every page, once

    # Each page is written whole: its two lines stay together
    for text in (train, val):
        lines = text.splitlines()
        for i, line in enumerate(lines):
            if line.startswith('File'):
                assert lines[i + 1] == 'Second line.'
        assert '\r' not in text and '\0' not in text

    # One character per line, and the newline is one of them, so take the set of the whole text
    vocab = sorted(set((out / 'vocab.txt').read_text(encoding='utf-8')))
    assert vocab == sorted(set(train + val))
    assert '\n' in vocab and '☃' in vocab


def test_script_refuses_a_folder_without_subset_files(tmp_path):
    result = subprocess.run(
        [sys.executable, str(SCRIPT), '--input', str(tmp_path), '--output-dir', str(tmp_path)],
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode != 0
    assert 'need at least two .xz files' in result.stderr
