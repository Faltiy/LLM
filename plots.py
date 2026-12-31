"""Charts shared by the training notebooks."""

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
from matplotlib.axes import Axes

# Label, colour and line style for the splits we know; any other split gets Matplotlib's defaults
STYLES = {
    'train': {'label': 'Training', 'color': '#257de0', 'linestyle': '-'},
    'val': {'label': 'Validation', 'color': '#f47230', 'linestyle': '--'},
}


def plot_losses(
    history: Mapping[str, Sequence[float]],
    title: str = 'Loss during training',
    ax: Axes | None = None,
) -> Axes:
    """Plot the loss of every split against the step; return the axes.

    history has a list called 'step' and one list of the same length for each split, such as
    'train' and 'val'. Pass ax to draw in a figure that already exists.
    """
    # Check first, so that a mistake doesn't leave an empty figure open
    if 'step' not in history:
        raise ValueError("history has no 'step' list")
    splits = [name for name in history if name != 'step']
    if not splits:
        raise ValueError('history has no losses to plot')
    for name in splits:
        if len(history[name]) != len(history['step']):
            raise ValueError(f"'{name}' has {len(history[name])} values for {len(history['step'])} steps")

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4.5), layout='constrained')
    for name in splits:
        ax.plot(history['step'], history[name], linewidth=2, label=name)[0].set(**STYLES.get(name, {}))
    ax.set_title(title)
    ax.set_xlabel('Training step')
    ax.set_ylabel('Loss')
    ax.grid(axis='y', color='#dddddd', linewidth=0.8)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False)
    return ax
