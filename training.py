"""Train the GPT on OpenWebText from a terminal, without Jupyter.

Run: python training.py -batch_size 32
It reads output_train.txt, output_val.txt and vocab.txt (see "OpenWebText" in the README),
loads model-owt.pt if it is there, trains for --max-iters steps, prints the losses and
saves the model. python training.py --help lists the other options.
"""

import argparse
import math
import os
import sys
from collections.abc import Sequence
from dataclasses import asdict
from typing import Any

import torch
import torch.nn as nn

from arg_parsing import positive_int
from checkpoints import save_checkpoint
from data import get_batch, get_random_chunk, load_vocab, make_tokenizer
from evaluate import estimate_loss, fixed_file_batches, record_loss
from model import GPTConfig, GPTLanguageModel, load_model


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Read the options in argv, or the ones given on the command line."""
    parser = argparse.ArgumentParser(description='Train the GPT on OpenWebText.')
    # -batch_size is the course's spelling; the values are stored as args.batch_size either way
    parser.add_argument('-batch_size', '-b', '--batch-size', dest='batch_size', type=positive_int, default=32,
                        help='blocks per training step (default: 32)')
    parser.add_argument('--max-iters', type=positive_int, default=200, help='training steps in this run')
    parser.add_argument('--eval-interval', type=positive_int, default=100, help='steps between loss reports')
    parser.add_argument('--eval-batches', type=positive_int, default=20, help='batches per loss report')
    parser.add_argument('--learning-rate', type=float, default=3e-4)
    parser.add_argument('--data-dir', default='.', help='the folder with output_train.txt, output_val.txt, vocab.txt')
    parser.add_argument('--model', default='model-owt.pt', help='the checkpoint to load and save')
    parser.add_argument('--seed', type=int, default=1337)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    # Web text has characters the Windows console can't show; print a ? for those instead of crashing
    sys.stdout.reconfigure(errors='replace')  # type: ignore[union-attr]

    # Hyperparameters: the same model as gpt-v1.ipynb
    block_size = 64
    n_embd = 384
    n_head = 4
    n_layer = 4
    dropout = 0.2
    max_grad_norm = 1.0
    batch_size = args.batch_size
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(args.seed)
    print(f'device: {device}, batch size: {batch_size}')

    # Vocabulary and tokenizer
    files = {split: os.path.join(args.data_dir, f'output_{split}.txt') for split in ('train', 'val')}
    chars = load_vocab(os.path.join(args.data_dir, 'vocab.txt'))
    encode, decode = make_tokenizer(chars, unknown='skip')
    print(f'vocabulary: {len(chars):,} characters')

    # Batches: a random chunk of the file, then random blocks from the chunk
    def get_train_batch() -> tuple[torch.Tensor, torch.Tensor]:
        chunk = get_random_chunk(files['train'], block_size, batch_size, encode)
        return get_batch(chunk, block_size, batch_size, device)

    # The loss: random training batches, and the same validation batches at every report (#82)
    val_batches = fixed_file_batches(files['val'], block_size, batch_size, args.eval_batches, args.seed, encode)

    def report() -> dict[str, float]:
        return estimate_loss(
            model, {'train': get_train_batch}, block_size, batch_size, args.eval_batches, device, {'val': val_batches}
        )

    # The model
    config = GPTConfig(len(chars), block_size, n_embd, n_head, n_layer, dropout)
    model = GPTLanguageModel(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    print(f'{sum(p.numel() for p in model.parameters()):,} parameters')

    # Load the saved model if there is one, as gpt-v1.ipynb does
    steps_done = 0
    if os.path.exists(args.model):
        saved_model, saved = load_model(args.model, device)
        theirs = asdict(saved_model.config)
        different = [name for name, value in asdict(config).items() if name != 'dropout' and theirs[name] != value]
        if saved['chars'] != chars:
            different.append('chars')
        if different:
            raise SystemExit(
                f"{args.model} was saved with different settings ({', '.join(different)}). "
                'Change them back, or pass --model with a new file name.'
            )
        model.load_state_dict(saved_model.state_dict())
        optimizer.load_state_dict(saved['optimizer'])
        for group in optimizer.param_groups:
            group['lr'] = args.learning_rate
        steps_done = saved['steps']
        torch.manual_seed(args.seed + steps_done)  # new batches, not the ones from the last run
        del saved_model, saved
        print(f'loaded {args.model}, trained for {steps_done} steps so far')
    else:
        print(f'no {args.model} yet, starting with a new model')

    def checkpoint() -> dict[str, Any]:
        return {
            'config': asdict(config),
            'chars': chars,
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'steps': steps_done,
        }

    # Training
    history: dict[str, list] = {}
    steps_before = steps_done
    record_loss(history, 0, report())
    try:
        for step in range(1, args.max_iters + 1):
            xb, yb = get_train_batch()
            _, loss = model(xb, yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            steps_done += 1
            if step % args.eval_interval == 0 or step == args.max_iters:
                losses = report()
                record_loss(history, step, losses)
                if not all(math.isfinite(value) for value in losses.values()):
                    raise SystemExit('the loss is no longer a number; the model was not saved')
                save_checkpoint(checkpoint(), args.model)
    except KeyboardInterrupt:
        if steps_done > steps_before:
            save_checkpoint(checkpoint(), args.model)
        print(f'Stopped after {steps_done - steps_before} steps. The next run continues from step {steps_done}.')
        return

    # Save, and show what the model writes now
    size = os.path.getsize(args.model) / 1e6
    print(f'saved {args.model} ({size:.1f} MB) after {steps_done} steps in all')
    model.eval()
    context = torch.tensor([encode('\n')], device=device)
    print(decode(model.generate(context, max_new_tokens=200)[0]))


if __name__ == '__main__':
    main()
