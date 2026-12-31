import matplotlib

matplotlib.use('Agg')  # draw without opening a window

import matplotlib.pyplot as plt
import pytest
import torch

from plots import plot_attention, plot_grad_norms, plot_losses


def test_plot_shows_both_losses_against_the_step():
    history = {'step': [0, 500, 1000], 'train': [4.7, 2.6, 2.4], 'val': [4.8, 2.7, 2.5]}
    ax = plot_losses(history)
    lines = {line.get_label(): line for line in ax.get_lines()}

    assert set(lines) == {'Training', 'Validation'}
    for label, split in [('Training', 'train'), ('Validation', 'val')]:
        assert list(lines[label].get_xdata()) == history['step']
        assert list(lines[label].get_ydata()) == history[split]
    assert ax.get_legend() is not None
    plt.close(ax.figure)


def test_plot_rejects_lists_of_different_lengths():
    with pytest.raises(ValueError):
        plot_losses({'step': [0, 500], 'train': [4.7], 'val': [4.8, 2.7]})
    plt.close('all')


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
    plt.close('all')


def test_grad_norm_plot_shows_every_step_and_the_limit():
    ax = plot_grad_norms([2.5, 0.8, 0.4], 1.0)
    norms, limit = ax.get_lines()

    assert list(norms.get_xdata()) == [0, 1, 2]
    assert list(norms.get_ydata()) == [2.5, 0.8, 0.4]
    assert set(limit.get_ydata()) == {1.0}
    assert ax.get_legend() is not None
    plt.close(ax.figure)
