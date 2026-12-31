"""Look for problems in the OpenWebText files before training on them.

Run: python corpus_check.py
For each file it reports the size, the carriage returns ('\\r') and the bytes that aren't UTF-8,
both in 1,000 random chunks like the ones training reads. Then it counts every character in the
two files and lists the rarest ones in vocab.txt.
"""

import argparse
import codecs
import mmap
import os
import random
import sys
import unicodedata
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np

from data import load_vocab

PIECE_BYTES = 64 * 2**20  # how much one worker counts at a time


@dataclass
class SampleReport:
    chunks: int
    bytes: int
    carriage_returns: int
    edge_bytes: int  # bytes of a character cut in two by the start or end of a chunk
    bad_bytes: int  # bytes inside a chunk that aren't UTF-8


def _count_bad(error: UnicodeError) -> tuple[str, int]:
    """A codecs error handler that counts the bytes it drops."""
    if not isinstance(error, UnicodeDecodeError):
        raise error
    _count_bad.bytes += error.end - error.start  # type: ignore[attr-defined]
    return '', error.end


_count_bad.bytes = 0  # type: ignore[attr-defined]
codecs.register_error('corpus_check_count', _count_bad)


def split_edges(block: bytes) -> tuple[int, int]:
    """Return where the whole characters in block start and end.

    A random start can land on the continuation bytes of a character (0b10xxxxxx), and the
    end can cut off the last character. Those bytes are only broken by the cut, not in the file.
    """
    start = 0
    while start < len(block) and start < 3 and block[start] & 0xC0 == 0x80:
        start += 1
    end = len(block)
    # Walk back over at most 3 continuation bytes to the lead byte of the last character
    lead = end - 1
    while lead > start and end - lead < 4 and block[lead] & 0xC0 == 0x80:
        lead -= 1
    if lead >= start:
        first = block[lead]
        need = 2 if first & 0xE0 == 0xC0 else 3 if first & 0xF0 == 0xE0 else 4 if first & 0xF8 == 0xF0 else 1
        if end - lead < need:
            end = lead  # the last character is cut off
    return start, end


def check_sample(path: str | os.PathLike[str], chunk_bytes: int, chunks: int, seed: int) -> SampleReport:
    """Read chunks random blocks of chunk_bytes, the way get_random_chunk does, and count what is odd."""
    rng = random.Random(seed)
    report = SampleReport(chunks, 0, 0, 0, 0)
    with open(path, 'rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        if len(mm) < chunk_bytes:
            raise ValueError(f'{path} has {len(mm)} bytes, fewer than one chunk of {chunk_bytes}')
        for _ in range(chunks):
            start = rng.randint(0, len(mm) - chunk_bytes)
            block = mm[start : start + chunk_bytes]
            first, last = split_edges(block)
            _count_bad.bytes = 0  # type: ignore[attr-defined]
            text = block[first:last].decode('utf-8', errors='corpus_check_count')
            report.bytes += len(block)
            report.edge_bytes += len(block) - (last - first)
            report.bad_bytes += _count_bad.bytes  # type: ignore[attr-defined]
            report.carriage_returns += text.count('\r')
    return report


def count_piece(path: str, start: int, end: int) -> np.ndarray:
    """Count each code point in bytes start to end of path; both ends are on character boundaries."""
    with open(path, 'rb') as f:
        f.seek(start)
        text = f.read(end - start).decode('utf-8', errors='replace')
    codes = np.frombuffer(text.encode('utf-32-le', errors='surrogatepass'), dtype=np.uint32)
    return np.bincount(codes, minlength=0x110000)


def piece_bounds(path: str | os.PathLike[str], piece_bytes: int = PIECE_BYTES) -> list[tuple[int, int]]:
    """Cut the file into pieces of about piece_bytes that don't split a character."""
    size = os.path.getsize(path)
    bounds = []
    with open(path, 'rb') as f:
        start = 0
        while start < size:
            end = min(start + piece_bytes, size)
            if end < size:
                f.seek(end)
                ahead = f.read(4)
                for byte in ahead:  # move forward off any continuation bytes
                    if byte & 0xC0 != 0x80:
                        break
                    end += 1
            bounds.append((start, end))
            start = end
    return bounds


def count_characters(paths: Sequence[str | os.PathLike[str]], workers: int) -> np.ndarray:
    """Count every code point in the files, with workers processes."""
    jobs = [(os.fspath(path), start, end) for path in paths for start, end in piece_bounds(path)]
    total = np.zeros(0x110000, dtype=np.int64)
    with ProcessPoolExecutor(workers) as pool:
        for counts in pool.map(count_piece, *zip(*jobs)):
            total += counts
    return total


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Report problems in the OpenWebText files.')
    parser.add_argument('--files', nargs='+', default=['output_train.txt', 'output_val.txt'])
    parser.add_argument('--vocab', default='vocab.txt')
    parser.add_argument('--chunks', type=int, default=1000, help='random chunks to read from each file')
    parser.add_argument('--chunk-bytes', type=int, default=64 * 128 - 1, help='block_size * batch_size - 1')
    parser.add_argument('--rarest', type=int, default=50, help='how many of the rarest characters to list')
    parser.add_argument('--seed', type=int, default=1337)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--no-count', action='store_true', help='skip counting every character (the slow part)')
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    sys.stdout.reconfigure(encoding='utf-8')  # type: ignore[union-attr]  # the Windows console can't show most of them
    print('| File | Bytes | Chunks | `\\r` in chunks | Cut characters (bytes) | Bad UTF-8 (bytes) |')
    print('| --- | --- | --- | --- | --- | --- |')
    for path in args.files:
        r = check_sample(path, args.chunk_bytes, args.chunks, args.seed)
        print(
            f'| `{os.path.basename(path)}` | {os.path.getsize(path):,} | {r.chunks:,} | {r.carriage_returns:,} '
            f'| {r.edge_bytes:,} | {r.bad_bytes:,} |'
        )
    if args.no_count:
        return

    counts = count_characters(args.files, args.workers)
    chars = load_vocab(args.vocab)
    in_files = {chr(c) for c in np.flatnonzero(counts)}
    print(f'\nCharacters in vocab.txt: {len(chars):,}; in the files: {len(in_files):,}')
    print(f'In vocab.txt but not in the files: {len(set(chars) - in_files):,}')
    print(f'In the files but not in vocab.txt: {len(in_files - set(chars)):,}')
    print(f'Carriage returns in the files: {counts[ord(chr(13))]:,}')
    print(f'U+FFFD (replacement character) in the files: {counts[0xFFFD]:,}')

    rarest = sorted(chars, key=lambda ch: (counts[ord(ch)], ord(ch)))[: args.rarest]
    print(f'\nThe {args.rarest} rarest characters in vocab.txt:\n')
    print('| Code point | Character | Count |')
    print('| --- | --- | --- |')
    for ch in rarest:
        shown = ch if ch.isprintable() and not ch.isspace() else ''
        print(f'| U+{ord(ch):04X} | {shown.replace("|", chr(92) + "|")} | {counts[ord(ch)]:,} |')
    total = int(counts.sum())
    print(f'\nAll characters in the files: {total:,}')
    print('\n| Appears | Characters | Share of vocab.txt | Share of the text |')
    print('| --- | --- | --- | --- |')
    for most in (1, 10, 100, 1000):
        rare = [ch for ch in chars if counts[ord(ch)] <= most]
        share = sum(int(counts[ord(ch)]) for ch in rare) / total
        print(f'| at most {most:,} times | {len(rare):,} | {len(rare) / len(chars):.1%} | {share:.6%} |')
    unassigned = [ch for ch in chars if unicodedata.category(ch) == 'Cn']
    version = unicodedata.unidata_version
    print(f'\nCode points with no character assigned (category Cn, Unicode {version}): {len(unassigned):,}')


if __name__ == '__main__':
    main()
