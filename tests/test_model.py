import math
from dataclasses import asdict, replace

import pytest
import torch

from data import get_batch
from evaluate import estimate_loss
from model import GPTConfig, GPTLanguageModel, Head, SinusoidalPositions, load_model

CONFIG = GPTConfig(vocab_size=11, block_size=8, n_embd=12, n_head=3, n_layer=2)


@pytest.fixture(params=[False, True], ids=['post-norm', 'pre-norm'])
def model(request):
    return GPTLanguageModel(replace(CONFIG, pre_norm=request.param)).eval()


def test_logits_keep_their_shape_with_and_without_targets(model):
    x = torch.randint(11, (4, 8))
    logits, loss = model(x, x)
    assert logits.shape == (4, 8, 11)
    assert loss.isfinite()
    without, no_loss = model(x)
    assert torch.equal(logits, without)
    assert no_loss is None


def test_no_character_sees_the_ones_after_it(model):
    x = torch.randint(11, (2, 8))
    for t in range(1, 8):
        changed = x.clone()
        changed[:, t:] = (changed[:, t:] + 1) % 11
        assert torch.allclose(model(x)[0][:, :t], model(changed)[0][:, :t], atol=1e-6)


def test_uneven_heads_are_rejected():
    with pytest.raises(ValueError, match='n_head'):
        replace(CONFIG, n_head=5)


def test_a_long_input_is_rejected(model):
    with pytest.raises(ValueError, match='at most 8'):
        model(torch.zeros((1, 9), dtype=torch.long))


def test_the_model_follows_its_input_to_another_device():
    model = GPTLanguageModel(CONFIG).to('meta')
    assert model(torch.zeros((1, 8), dtype=torch.long, device='meta'))[0].device.type == 'meta'


def test_generate_crops_the_context_and_tracks_no_gradients(model):
    start = torch.randint(11, (1, 20))
    torch.manual_seed(1)
    long = model.generate(start, 5)
    torch.manual_seed(1)
    cropped = model.generate(start[:, -8:], 5)
    assert torch.equal(long[:, :20], start)
    assert torch.equal(long[:, -5:], cropped[:, -5:])

    calls = []
    model.register_forward_hook(lambda module, args, output: calls.append(output[0].requires_grad))
    model.generate(start, 3)
    assert calls == [False] * 3


@pytest.mark.parametrize('settings', [{'temperature': 0}, {'temperature': -1}, {'top_k': 0}])
def test_generate_rejects_bad_settings(model, settings):
    with pytest.raises(ValueError):
        model.generate(torch.zeros((1, 1), dtype=torch.long), 1, **settings)


def test_generate_rejects_an_empty_start(model):
    with pytest.raises(ValueError):
        model.generate(torch.zeros((1, 0), dtype=torch.long), 1)


def test_a_saved_model_gives_the_same_scores(model, tmp_path):
    path = tmp_path / 'model.pt'
    torch.save({'config': asdict(model.config), 'model': model.state_dict()}, path)
    saved = torch.load(path, weights_only=True)
    restored = GPTLanguageModel(GPTConfig(**saved['config'])).eval()
    restored.load_state_dict(saved['model'])
    x = torch.randint(11, (2, 8))
    assert torch.equal(model(x)[0], restored(x)[0])
    assert not [name for name in saved['model'] if 'tril' in name]


def test_a_short_training_run_lowers_the_loss():
    model = GPTLanguageModel(replace(CONFIG, dropout=0.0))
    tokens = torch.arange(200) % 11
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    first = None
    for _ in range(60):
        _, loss = model(*get_batch(tokens, 8, 16))
        first = first or loss.item()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert loss.item() < first / 2


@pytest.mark.parametrize('training', [True, False])
def test_estimate_loss_restores_the_mode_even_after_an_error(training):
    model = GPTLanguageModel(CONFIG).train(training)
    splits = {'train': torch.arange(50) % 11}
    assert set(estimate_loss(model, splits, 8, 4, 2)) == {'train'}
    assert model.training is training
    with pytest.raises(ValueError):
        estimate_loss(model, splits, 9, 4, 2)  # too long for the model
    assert model.training is training


def test_head_keeps_its_weights_only_when_asked():
    head = Head(GPTConfig(vocab_size=11, block_size=8, n_embd=16, n_head=2, n_layer=1)).eval()
    x = torch.randn(2, 5, 16)
    head(x)
    assert head.last_wei is None

    head.keep_wei = True
    head(x)
    assert head.last_wei.shape == (2, 5, 5)
    assert torch.all(head.last_wei.triu(1) == 0)
    assert torch.allclose(head.last_wei.sum(-1), torch.ones(2, 5))


def test_sinusoidal_positions_match_the_formula():
    config = GPTConfig(vocab_size=11, block_size=8, n_embd=16, n_head=2, n_layer=1, learned_positions=False)
    waves = SinusoidalPositions(config)
    encoding = waves(torch.arange(8))
    assert not list(waves.parameters())
    for pos, i in [(0, 0), (1, 0), (5, 3), (7, 7)]:
        angle = pos / 10000 ** (2 * i / 16)
        assert encoding[pos, 2 * i].item() == pytest.approx(math.sin(angle), abs=1e-5)
        assert encoding[pos, 2 * i + 1].item() == pytest.approx(math.cos(angle), abs=1e-5)
    logits, _ = GPTLanguageModel(config)(torch.zeros((2, 8), dtype=torch.long))
    assert logits.shape == (2, 8, 11)


@pytest.mark.parametrize('learned_positions', [True, False])
def test_load_model_gives_the_same_scores(tmp_path, learned_positions):
    config = GPTConfig(5, block_size=8, n_embd=16, n_head=2, n_layer=1, learned_positions=learned_positions)
    model = GPTLanguageModel(config).eval()
    path = tmp_path / 'model.pt'
    torch.save({'config': asdict(config), 'chars': list('abcde'), 'model': model.state_dict(), 'steps': 7}, path)

    loaded, saved = load_model(path)
    index = torch.tensor([[0, 3, 1]])
    assert loaded.config == config
    assert saved['steps'] == 7
    assert torch.equal(loaded.eval()(index)[0], model(index)[0])


def test_load_model_reads_files_from_before_model_py(tmp_path):
    config = GPTConfig(5, block_size=8, n_embd=16, n_head=2, n_layer=1)
    model = GPTLanguageModel(config).eval()
    weights = model.state_dict()
    for h in range(2):
        weights[f'blocks.0.sa.heads.{h}.tril'] = torch.tril(torch.ones(8, 8))
    settings = {k: v for k, v in asdict(config).items() if k not in ('vocab_size', 'learned_positions')}
    path = tmp_path / 'model.pt'
    torch.save({'config': settings, 'chars': list('abcde'), 'model': weights}, path)

    loaded, _ = load_model(path)
    index = torch.tensor([[0, 3, 1]])
    assert loaded.config == config
    assert torch.equal(loaded.eval()(index)[0], model(index)[0])
