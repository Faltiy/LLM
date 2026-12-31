"""Charts shared by the training notebooks."""

import math

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, PowerNorm


def plot_losses(history, title='Loss during training'):
    """Plot the training and validation loss against the step; return the figure's axes.

    history has three lists of the same length: 'step', 'train' and 'val'.
    """
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(history['step'], history['train'], color='#257de0', linewidth=2, label='Training')
    ax.plot(history['step'], history['val'], color='#f47230', linewidth=2, linestyle='--', label='Validation')
    ax.set_title(title)
    ax.set_xlabel('Training step')
    ax.set_ylabel('Loss')
    ax.grid(axis='y', color='#dddddd', linewidth=0.8)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False)
    return ax


def plot_attention(weights, characters):
    """Draw attention weights as heatmaps, two to a row; return the figure.

    weights maps a title to a (T, T) tensor, one for each head. characters is the text they belong to, T long.
    Row t shows where character t looks. All the heatmaps share one colour scale.
    """
    labels = [{' ': '␣', '\n': '↵'}.get(ch, ch) for ch in characters]  # spaces and newlines would be invisible
    ticks = range(len(labels))
    colours = LinearSegmentedColormap.from_list('weights', ['#ffffff', '#257de0', '#0b2f5c'])
    scale = PowerNorm(0.5, vmin=0, vmax=1)  # square root, so that small weights still differ from 0

    columns = min(2, len(weights))
    rows = math.ceil(len(weights) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(5.6 * columns, 5.4 * rows), squeeze=False, layout='constrained')
    for ax in axes.flat[len(weights):]:
        ax.set_visible(False)
    for ax, (title, wei) in zip(axes.flat, weights.items()):
        if wei.shape != (len(labels), len(labels)):
            raise ValueError(f'{title}: weights of shape {tuple(wei.shape)} for {len(labels)} characters')
        image = ax.imshow(wei.cpu().numpy(), cmap=colours, norm=scale)
        ax.set_title(title)
        ax.set_xticks(ticks, labels, fontsize=8)
        ax.set_yticks(ticks, labels, fontsize=8)
        ax.tick_params(length=0)
        ax.set_xlabel('Looked at')
        ax.set_ylabel('Looking')
        ax.spines[:].set_color('#dddddd')
    fig.colorbar(image, ax=axes, label='Weight', shrink=0.6, ticks=[0, 0.05, 0.2, 0.5, 1])
    return fig


def plot_grad_norms(grad_norms, max_norm, title='Gradient norm during training'):
    """Plot the gradient norm of every step and the clipping limit; return the figure's axes.

    grad_norms has one norm per step, measured before clipping.
    """
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(range(len(grad_norms)), grad_norms, color='#257de0', linewidth=1, label='Before clipping')
    ax.axhline(max_norm, color='#f47230', linewidth=2, linestyle='--', label=f'Limit ({max_norm:g})')
    ax.set_title(title)
    ax.set_xlabel('Training step')
    ax.set_ylabel('Gradient norm')
    ax.set_ylim(bottom=0)
    ax.grid(axis='y', color='#dddddd', linewidth=0.8)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False)
    return ax
