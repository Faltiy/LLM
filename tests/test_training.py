import pytest
import torch

import training


@pytest.mark.parametrize('flag', ['-batch_size', '-b', '--batch-size'])
def test_the_batch_size_comes_from_the_command_line(flag):
    assert training.parse_args([flag, '32']).batch_size == 32


def test_a_bad_batch_size_is_refused():
    with pytest.raises(SystemExit):
        training.parse_args(['-batch_size', '0'])


def test_a_tiny_run_trains_saves_and_continues(tmp_path, capsys):
    text = 'the cat sat on the mat\n' * 400
    for split in ('train', 'val'):
        (tmp_path / f'output_{split}.txt').write_text(text, encoding='utf-8', newline='')
    (tmp_path / 'vocab.txt').write_text(''.join(sorted(set(text))), encoding='utf-8', newline='')
    model_path = tmp_path / 'model.pt'
    flags = ['-b', '2', '--max-iters', '2', '--eval-interval', '1', '--eval-batches', '1',
             '--data-dir', str(tmp_path), '--model', str(model_path)]

    training.main(flags)
    assert torch.load(model_path, weights_only=True)['steps'] == 2
    training.main(flags)
    out = capsys.readouterr().out
    assert 'loaded' in out and 'trained for 2 steps so far' in out
    assert torch.load(model_path, weights_only=True)['steps'] == 4
