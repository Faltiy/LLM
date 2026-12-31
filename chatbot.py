"""Talk to the model that training.py saved: type a prompt and it writes the rest.

Run: python chatbot.py -batch_size 32
Add -temperature 0.8 -top_k 10 to change how it picks characters. Stop with Ctrl+C,
or Ctrl+Z then Enter on Windows (Ctrl+D elsewhere).
"""

import argparse
import sys
from collections.abc import Sequence

import torch

from arg_parsing import positive_int
from data import make_tokenizer
from model import load_model


def positive_float(value: str) -> float:
    number = float(value)  # argparse turns the ValueError for 'abc' into a usage message
    if not number > 0:  # also catches nan
        raise argparse.ArgumentTypeError(f'must be above 0, not {number}')
    return number


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Read the options in argv, or the ones given on the command line."""
    parser = argparse.ArgumentParser(description='Type prompts and let the trained GPT finish them.')
    # The course runs this with -batch_size too. Generating takes one prompt at a time, so it is only accepted
    parser.add_argument('-batch_size', '-b', '--batch-size', dest='batch_size', type=positive_int, default=None,
                        help="accepted so the course's command works; not used")
    parser.add_argument('-temperature', '--temperature', type=positive_float, default=1.0,
                        help='below 1 picks likely characters more often, above 1 less (default: 1.0)')
    parser.add_argument('-top_k', '--top-k', dest='top_k', type=positive_int, default=None,
                        help='only pick from the k likeliest characters (default: all of them)')
    parser.add_argument('--max-new-tokens', type=positive_int, default=150, help='characters to add (default: 150)')
    parser.add_argument('--model', default='model-owt.pt', help='the file training.py saved')
    parser.add_argument('--seed', type=int, default=None, help='repeat the same answers (default: new ones each run)')
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    # Web text has characters the Windows console can't show; print a ? for those instead of crashing
    sys.stdout.reconfigure(errors='replace')  # type: ignore[union-attr]
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if args.seed is not None:
        torch.manual_seed(args.seed)

    # The settings and the vocabulary come from the file, so they always match the weights
    model, saved = load_model(args.model, device)
    model.eval()  # dropout off, so the whole model writes the answer (#77)
    encode, decode = make_tokenizer(saved['chars'], unknown='skip')
    print(f"loaded {args.model}: trained for {saved.get('steps', 0)} steps, {len(saved['chars']):,} characters")
    del saved

    while True:
        try:
            prompt = input('Prompt:\n')
        except (EOFError, KeyboardInterrupt):
            print()
            return
        ids = encode(prompt)
        if not ids:
            print('The prompt needs at least one character the model knows.')
            continue
        context = torch.tensor(ids, dtype=torch.long, device=device)
        try:
            generated = model.generate(
                context.unsqueeze(0), max_new_tokens=args.max_new_tokens, temperature=args.temperature, top_k=args.top_k
            )
        except KeyboardInterrupt:
            print()
            return
        print(f'Completion:\n{decode(generated[0])}')


if __name__ == '__main__':
    main()
