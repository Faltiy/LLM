import builtins
from dataclasses import asdict

import pytest
import torch

import chatbot
from model import GPTConfig, GPTLanguageModel

CHARS = sorted(set('the cat sat on the mat\n'))


@pytest.fixture
def model_path(tmp_path):
    config = GPTConfig(vocab_size=len(CHARS), block_size=8, n_embd=12, n_head=3, n_layer=2)
    path = tmp_path / 'model.pt'
    torch.save({'config': asdict(config), 'chars': CHARS, 'model': GPTLanguageModel(config).state_dict()}, path)
    return path


def chat(monkeypatch, capsys, flags, prompts):
    """Run chatbot.main with prompts typed in; return what it printed."""
    typed = iter(prompts)

    def fake_input(message):
        print(message, end='')
        try:
            return next(typed)
        except StopIteration:
            raise EOFError from None  # Ctrl+Z, Enter

    monkeypatch.setattr(builtins, 'input', fake_input)
    chatbot.main(flags)
    return capsys.readouterr().out


def test_it_answers_until_the_input_ends(model_path, monkeypatch, capsys):
    long_prompt = 'the cat sat on the mat'  # longer than block_size
    out = chat(monkeypatch, capsys, ['-batch_size', '32', '--model', str(model_path), '--max-new-tokens', '5'],
               ['cat', long_prompt])
    answers = out.split('Completion:\n')[1:]
    assert len(answers) == 2
    assert answers[0].startswith('cat') and answers[1].startswith(long_prompt)
    assert len(answers[1].split('\n')[0]) >= len(long_prompt)  # the prompt is kept in full


def test_temperature_and_top_k_reach_generate(model_path, monkeypatch, capsys):
    seen = []
    real = GPTLanguageModel.generate

    def spy(self, index, max_new_tokens, temperature=1.0, top_k=None):
        seen.append((temperature, top_k, self.training))
        return real(self, index, max_new_tokens, temperature, top_k)

    monkeypatch.setattr(GPTLanguageModel, 'generate', spy)
    flags = ['-batch_size', '32', '--model', str(model_path), '--max-new-tokens', '3']
    chat(monkeypatch, capsys, [*flags, '-temperature', '0.8', '-top_k', '10'], ['cat'])
    chat(monkeypatch, capsys, flags, ['cat'])
    assert seen == [(0.8, 10, False), (1.0, None, False)]  # dropout off both times


def test_an_empty_prompt_asks_again(model_path, monkeypatch, capsys):
    out = chat(monkeypatch, capsys, ['--model', str(model_path), '--max-new-tokens', '2'], ['', 'XYZ', 'cat'])
    assert out.count('needs at least one character') == 2  # nothing, and only unknown characters
    assert out.count('Completion:') == 1


@pytest.mark.parametrize('flags', [['-temperature', '0'], ['-temperature', 'nan'], ['-top_k', '0']])
def test_bad_settings_are_refused(flags):
    with pytest.raises(SystemExit):
        chatbot.parse_args(flags)


def test_the_same_seed_gives_the_same_answer(model_path, monkeypatch, capsys):
    flags = ['--model', str(model_path), '--max-new-tokens', '20', '--seed', '3']
    assert chat(monkeypatch, capsys, flags, ['cat']) == chat(monkeypatch, capsys, flags, ['cat'])
