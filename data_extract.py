"""Turn the OpenWebText .xz files into output_train.txt, output_val.txt and vocab.txt.

Usage, from the repo folder:

    python data_extract.py                      # every file: about 40 GB of text
    python data_extract.py --sample-rate 0.01   # 1% of the files, for a quick first run

The file list is shuffled with a fixed seed and split 90/10, so the same files always land in
the same split. Worker processes read and decompress the files; only the main process writes,
so two texts can never be mixed together in the output.
"""

import argparse
import lzma
import os
import random
import tarfile
from collections.abc import Sequence
from multiprocessing import Pool

from tqdm import tqdm


def xz_files_in(folder: str | os.PathLike[str]) -> list[str]:
    """The .xz files directly in folder, sorted; the downloaded .tar.xz archive is left out."""
    return sorted(
        name for name in os.listdir(folder)
        if name.endswith('.xz') and not name.endswith('.tar.xz') and os.path.isfile(os.path.join(folder, name))
    )


def split_files(
    files: Sequence[str], sample_rate: float = 1.0, seed: int = 1337
) -> tuple[list[str], list[str]]:
    """Shuffle the files, keep sample_rate of them and split those 90/10; return (train, val)."""
    files = list(files)
    random.Random(seed).shuffle(files)
    keep = max(2, round(len(files) * sample_rate)) if len(files) >= 2 else len(files)
    files = files[:keep]
    split_index = int(len(files) * 0.9)
    if len(files) >= 2:
        split_index = min(max(split_index, 1), len(files) - 1)  # at least one file in each split
    return files[:split_index], files[split_index:]


def decode(raw: bytes) -> tuple[str, bool]:
    """Decode UTF-8; return (text, True) if some bytes were broken and had to be replaced."""
    try:
        return raw.decode('utf-8'), False
    except UnicodeDecodeError:
        return raw.decode('utf-8', errors='replace'), True


def read_xz(path: str | os.PathLike[str]) -> tuple[str, set[str], int, int]:
    """Return (text, characters, documents, broken) for one .xz file.

    OpenWebText's .xz files are tar archives of .txt files, one per web page. Reading one as
    plain text, as the course does, would put the tar headers (file names, runs of null
    bytes) into the training text, so the pages are taken out one by one. A plain .xz text
    file works too.
    """
    pieces: list[str] = []
    broken = 0
    try:
        with tarfile.open(path, 'r:xz') as archive:
            for member in archive:
                if not member.isfile():
                    continue
                page = archive.extractfile(member)
                assert page is not None  # isfile() members always have contents
                text, was_broken = decode(page.read())
                broken += was_broken
                pieces.append(text if text.endswith('\n') else text + '\n')
    except tarfile.ReadError:
        with lzma.open(path, 'rb') as f:
            text, was_broken = decode(f.read())
        broken += was_broken
        pieces = [text if text.endswith('\n') else text + '\n']
    text = ''.join(pieces).replace('\r', '')
    return text, set(text), len(pieces), broken


def write_split(paths: Sequence[str], output_path: str, workers: int, label: str) -> tuple[set[str], int, int]:
    """Read the files in parallel and write their text to output_path in order; return the stats."""
    characters: set[str] = set()
    documents = broken = 0
    with open(output_path, 'w', encoding='utf-8', newline='') as out, Pool(workers) as pool:
        for text, chars, docs, bad in tqdm(pool.imap(read_xz, paths, chunksize=4), total=len(paths), desc=label):
            out.write(text)
            characters |= chars
            documents += docs
            broken += bad
    return characters, documents, broken


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or '').split('\n')[0])
    parser.add_argument('--input', default=os.path.join('openwebtext', 'openwebtext'),
                        help='folder that holds the .xz files (default: %(default)s)')
    parser.add_argument('--output-dir', default='.',
                        help='where to write the three files (default: the current folder)')
    parser.add_argument('--sample-rate', type=float, default=1.0,
                        help='share of the files to use, from 0 to 1 (default: %(default)s)')
    parser.add_argument('--workers', type=int, default=4, help='processes that read files (default: %(default)s)')
    parser.add_argument('--seed', type=int, default=1337,
                        help='seed for shuffling the file list (default: %(default)s)')
    args = parser.parse_args()

    if not 0 < args.sample_rate <= 1:
        parser.error('--sample-rate must be above 0 and at most 1')
    files = xz_files_in(args.input)
    if len(files) < 2:
        parser.error(f'need at least two .xz files in {args.input}, found {len(files)}')

    train_files, val_files = split_files(files, args.sample_rate, args.seed)
    print(f'{len(files)} .xz files in {args.input}; '
          f'using {len(train_files)} for training and {len(val_files)} for validation')

    os.makedirs(args.output_dir, exist_ok=True)
    vocab: set[str] = set()
    for label, split, name in (('train', train_files, 'output_train.txt'), ('val', val_files, 'output_val.txt')):
        output_path = os.path.join(args.output_dir, name)
        paths = [os.path.join(args.input, f) for f in split]
        chars, documents, broken = write_split(paths, output_path, args.workers, label)
        vocab |= chars
        size = os.path.getsize(output_path)
        print(f'{name}: {size:,} bytes, {documents:,} documents, {broken:,} with broken UTF-8')

    vocab_path = os.path.join(args.output_dir, 'vocab.txt')
    with open(vocab_path, 'w', encoding='utf-8', newline='') as f:
        for char in sorted(vocab):
            f.write(char + '\n')
    print(f'vocab.txt: {len(vocab):,} characters')


if __name__ == '__main__':
    main()
