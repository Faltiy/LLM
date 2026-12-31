"""Draws learning-rate.svg. Run it from the repo folder: py notes/images/learning_rate.py"""

from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# Keep the text as text, so it can be searched and selected, and make every run give the same file
plt.rcParams.update({'svg.fonttype': 'none', 'svg.hashsalt': 'learning-rate', 'font.family': 'sans-serif'})

RUNS = {'Too small': 0.01, 'About right': 0.3, 'Too big': 1.05}


def descend(learning_rate: float, w: float = 4.0, steps: int = 8) -> np.ndarray:
    """The weight before the first step and after each one, on the curve loss = w²."""
    path = [w]
    for _ in range(steps):
        w = w - learning_rate * 2 * w  # the slope is 2w
        path.append(w)
    return np.array(path)


def main() -> None:
    curve = np.linspace(-10, 10, 200)
    fig, axes = plt.subplots(1, len(RUNS), figsize=(10, 3.6), sharey=True, layout='constrained')

    for ax, (name, learning_rate) in zip(axes, RUNS.items()):
        path = descend(learning_rate)
        ax.plot(curve, curve**2, color='#c3c2b7', linewidth=2)
        ax.plot(path, path**2, color='#2a78d6', marker='o', markeredgecolor='white')
        ax.annotate('start', (path[0], path[0] ** 2), xytext=(8, -4), textcoords='offset points', color='#52514e')
        ax.set_title(f'{name}: learning rate {learning_rate}', fontsize=11)
        ax.set_xlabel('weight w')
        ax.set_ylim(-4, 90)
        ax.grid(color='#eeeeea')
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
    axes[0].set_ylabel('loss = w²')

    fig.savefig(Path(__file__).with_name('learning-rate.svg'), facecolor='white', metadata={'Date': None})
    plt.close(fig)


if __name__ == '__main__':
    main()
