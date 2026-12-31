import pytest

from arg_parsing import parse_args


@pytest.mark.parametrize('flag', ['-b', '--batch-size'])
def test_reads_the_batch_size(flag):
    assert parse_args([flag, '32']).batch_size == 32


@pytest.mark.parametrize('argv', [[], ['-b', '0'], ['-b', '-4'], ['-b', 'many']])
def test_rejects_a_missing_or_invalid_batch_size(argv, capsys):
    with pytest.raises(SystemExit):
        parse_args(argv)
    assert 'batch-size' in capsys.readouterr().err
