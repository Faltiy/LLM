import pytest
import torch

from checkpoints import save_checkpoint


def train(model, optimizer, steps):
    for _ in range(steps):
        loss = model(torch.ones(4, 3)).pow(2).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()


def make_model():
    model = torch.nn.Linear(3, 2)
    return model, torch.optim.AdamW(model.parameters(), lr=0.01)


def test_training_goes_on_exactly_where_the_checkpoint_stopped(tmp_path):
    path = tmp_path / 'model.pt'
    model, optimizer = make_model()
    train(model, optimizer, 5)
    save_checkpoint({'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'steps': 5}, path)
    train(model, optimizer, 5)

    saved = torch.load(path, weights_only=True)
    resumed, resumed_optimizer = make_model()
    resumed.load_state_dict(saved['model'])
    resumed_optimizer.load_state_dict(saved['optimizer'])
    train(resumed, resumed_optimizer, 5)

    assert saved['steps'] == 5
    assert torch.equal(resumed.weight, model.weight)
    assert torch.equal(resumed.bias, model.bias)


def test_saving_replaces_the_old_file_and_leaves_no_temporary_one(tmp_path):
    path = tmp_path / 'model.pt'
    save_checkpoint({'steps': 1}, path)
    save_checkpoint({'steps': 2}, path)
    assert torch.load(path, weights_only=True) == {'steps': 2}
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize('error', [OSError, KeyboardInterrupt])
def test_a_save_that_is_cut_short_keeps_the_old_file(tmp_path, monkeypatch, error):
    path = tmp_path / 'model.pt'
    save_checkpoint({'steps': 1}, path)

    def write_half(checkpoint, f):
        f.write(b'half a checkpoint')
        raise error

    monkeypatch.setattr(torch, 'save', write_half)
    with pytest.raises(error):
        save_checkpoint({'steps': 2}, path)
    assert torch.load(path, weights_only=True) == {'steps': 1}
