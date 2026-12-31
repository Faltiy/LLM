import matplotlib.pyplot as plt
import pytest

from plots import plot_losses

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
