"""Charts shared by the training notebooks."""

import matplotlib.pyplot as plt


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
