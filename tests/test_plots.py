import matplotlib

matplotlib.use('Agg')  # draw without opening a window

import matplotlib.pyplot as plt
import pytest

from plots import plot_losses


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
