"""Run with `python -m pytest -q tests/notebook_checks.py` in the notebook environment."""

import os
from pathlib import Path

from nbclient import NotebookClient
from nbformat import NotebookNode, read
from nbformat.v4 import new_code_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
TINY_TRAINING = """
assert device == 'cpu'
block_size, batch_size = 4, 2
max_iters, eval_interval, eval_batches = 3, 2, 1
learning_rate = 0.01
chars = ['a', 'b']
vocab_size = len(chars)
train_data = torch.zeros(32, dtype=torch.long)
val_data = train_data.clone()
splits = {'train': train_data, 'val': val_data}
"""


def execute(notebook: NotebookNode, workdir: Path) -> None:
    env = {
        **os.environ,
        'PYTHONPATH': str(ROOT),
        'CUDA_VISIBLE_DEVICES': '-1',
        'MPLBACKEND': 'Agg',
        'OMP_NUM_THREADS': '2',
        'MKL_NUM_THREADS': '2',
        'OPENBLAS_NUM_THREADS': '2',
    }
    NotebookClient(notebook, kernel_name='python3', timeout=300).execute(cwd=str(workdir), env=env)


def training_cells(name: str) -> dict[str, str]:
    notebook = read(ROOT / name, as_version=4)
    return {cell.id: cell.source for cell in notebook.cells if cell.cell_type == 'code'}


def execute_cells(workdir: Path, *cells: str) -> None:
    execute(new_notebook(cells=[new_code_cell(source) for source in cells]), workdir)


def test_bigram_reports_the_end_of_each_run(tmp_path: Path) -> None:
    cells = training_cells('bigram.ipynb')
    execute_cells(
        tmp_path,
        cells['gpu-check'], cells['hyperparameters'], TINY_TRAINING,
        cells['bigram-model'], cells['training-setup'],
        'max_iters = 1', cells['training-loop'], cells['loss-plot'],
        'assert history["step"] == [0, 1]',
        'max_iters = 3', cells['training-loop'], cells['loss-plot'],
        """
assert history['step'] == [0, 1, 2, 4]
assert all(line.get_xdata().tolist() == history['step'] for line in ax.lines)
assert history['val'][-1] < history['val'][0]
""",
    )


def test_gpt_rerun_and_resume_keep_steps_and_charts_in_sync(tmp_path: Path) -> None:
    cells = training_cells('gpt-v1.ipynb')
    setup = (
        cells['gpu-check'], cells['hyperparameters'], TINY_TRAINING,
        """
n_embd, n_head, n_layer = 8, 2, 1
config = GPTConfig(vocab_size, block_size, n_embd, n_head, n_layer, dropout)
""",
        cells['gpt-model'], cells['estimate-loss'], cells['load-model'], cells['training-setup'],
    )
    charts = (
        cells['save-model'], cells['loss-plot'],
        "assert all(line.get_xdata().tolist() == history['step'] for line in ax.lines)",
        cells['grad-norm-plot'],
        'assert len(ax.lines[0].get_xdata()) == new_steps',
    )
    execute_cells(
        tmp_path, *setup,
        cells['training-loop'], 'assert history["step"] == [0, 2, 3]',
        cells['training-loop'], *charts,
        """
assert history['step'] == [0, 2, 3, 4, 6]
assert history['val'][-1] < history['val'][0]
assert steps_done == 6
assert optimizer.state and all(state['step'].item() == 6 for state in optimizer.state.values())
""",
    )
    # A new kernel should restore both the saved step and the AdamW state, then chart only its own steps.
    execute_cells(
        tmp_path, *setup,
        """
assert steps_before == 6
assert optimizer.state and all(state['step'].item() == 6 for state in optimizer.state.values())
max_iters = 1
""",
        cells['training-loop'], *charts,
        """
assert history['step'] == [0, 1]
assert steps_done == 7
assert all(state['step'].item() == 7 for state in optimizer.state.values())
""",
    )


def test_torch_examples_runs_on_cpu(tmp_path: Path) -> None:
    notebook = read(ROOT / 'torch-examples.ipynb', as_version=4)
    notebook.cells.append(new_code_cell("assert device == 'cpu'"))
    execute(notebook, tmp_path)
