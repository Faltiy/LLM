"""Try out argparse: read the batch size from the command line and print it.

Run: python arg_parsing.py --batch-size 32
"""

import argparse
from collections.abc import Sequence


def positive_int(value: str) -> int:
    number = int(value)  # argparse turns the ValueError for 'abc' into a usage message
    if number < 1:
        raise argparse.ArgumentTypeError(f'must be at least 1, not {number}')
    return number


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Read the flags in argv, or the ones given on the command line."""
    parser = argparse.ArgumentParser(description='Print the batch size given on the command line.')
    # The value is stored under the long flag's name, so --batch-size becomes args.batch_size
    parser.add_argument('-b', '--batch-size', type=positive_int, required=True, help='blocks per training step')
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    print(f'batch size: {args.batch_size}')


if __name__ == '__main__':
    main()
