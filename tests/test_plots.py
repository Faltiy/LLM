import matplotlib.pyplot as plt
import pytest
import torch

from plots import plot_attention, plot_grad_norms, plot_losses

HISTORY = {'step': [0, 500, 1000], 'train': [4.7, 2.6, 2.4], 'val': [4.8, 2.7, 2.5]}


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close('all')


def test_plot_shows_both_losses_against_the_step():
    ax = plot_losses(HISTORY)
    lines = {line.get_label(): line for line in ax.get_lines()}

    assert set(lines) == {'Training', 'Validation'}
    for label, split in [('Training', 'train'), ('Validation', 'val')]:
        assert list(lines[label].get_xdata()) == HISTORY['step']
        assert list(lines[label].get_ydata()) == HISTORY[split]
    assert ax.get_legend() is not None


def test_plot_uses_the_title():
    assert plot_losses(HISTORY, title='Run A').get_title() == 'Run A'


def test_plot_draws_in_the_axes_it_is_given():
    _, axes = plt.subplots(1, 2)
    assert plot_losses(HISTORY, ax=axes[1]) is axes[1]
    assert not axes[0].get_lines()
    assert len(plt.get_fignums()) == 1


def test_plot_accepts_other_split_names():
    ax = plot_losses({'step': [0, 1], 'test': [2.0, 1.0]})
    assert [line.get_label() for line in ax.get_lines()] == ['test']


@pytest.mark.parametrize(
    'history',
    [
        {'step': [0, 500], 'train': [4.7], 'val': [4.8, 2.7]},
        {'step': [0, 500], 'train': [4.7, 2.6], 'val': [4.8]},
        {'train': [4.7], 'val': [4.8]},
        {'step': [0]},
    ],
)
def test_plot_rejects_bad_history_without_leaving_a_figure_open(history):
    with pytest.raises(ValueError):
        plot_losses(history)
    assert not plt.get_fignums()


def test_attention_heatmaps_show_each_heads_weights():
    even = torch.tril(torch.ones(3, 3)) / torch.tensor([[1.0], [2.0], [3.0]])
    weights = {'Even': even, 'Itself': torch.eye(3), 'First': torch.tensor([[1.0, 0, 0]] * 3)}
    fig = plot_attention(weights, 'a \n')
    axes = {ax.get_title(): ax for ax in fig.axes if ax.get_title()}

    assert set(axes) == set(weights)
    for title, ax in axes.items():
        assert torch.equal(torch.tensor(ax.images[0].get_array()), weights[title])
        assert [t.get_text() for t in ax.get_xticklabels()] == ['a', '␣', '↵']
        assert [t.get_text() for t in ax.get_yticklabels()] == ['a', '␣', '↵']
        assert ax.images[0].get_clim() == (0, 1)  # one scale, so the heads can be compared
    plt.close(fig)


def test_attention_heatmaps_reject_the_wrong_number_of_characters():
    with pytest.raises(ValueError):
        plot_attention({'Head': torch.eye(3)}, 'ab')
    assert not plt.get_fignums()  # no empty figure left open


def test_grad_norm_plot_shows_every_step_and_the_limit():
    ax = plot_grad_norms([2.5, 0.8, 0.4], 1.0)
    norms, limit = ax.get_lines()

    assert list(norms.get_xdata()) == [0, 1, 2]
    assert list(norms.get_ydata()) == [2.5, 0.8, 0.4]
    assert set(limit.get_ydata()) == {1.0}
    assert ax.get_legend() is not None
    plt.close(ax.figure)
