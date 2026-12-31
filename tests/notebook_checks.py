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


def gpt_setup(cells: dict[str, str]) -> tuple[str, ...]:
    return (
        cells['gpu-check'], cells['hyperparameters'], TINY_TRAINING,
        """
n_embd, n_head, n_layer = 8, 2, 1
config = GPTConfig(vocab_size, block_size, n_embd, n_head, n_layer, dropout)
""",
        cells['gpt-model'], cells['estimate-loss'], cells['load-model'], cells['training-setup'],
    )


def test_gpt_rerun_and_resume_keep_steps_and_charts_in_sync(tmp_path: Path) -> None:
    cells = training_cells('gpt-v1.ipynb')
    setup = gpt_setup(cells)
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


def test_gpt_rescores_legacy_best_before_replacing_it(tmp_path: Path) -> None:
    cells = training_cells('gpt-v1.ipynb')
    execute_cells(
        tmp_path, *gpt_setup(cells), cells['training-loop'],
        """
from pathlib import Path
# Simulate an older pair without IDs. The best model predicts the validation token
# better, but its stored loss was measured on different text.
latest = torch.load(model_path, weights_only=True)
assert latest['validation']['seed'] == seed
assert latest['run_id'] == torch.load(best_path, weights_only=True)['run_id']
del latest['validation'], latest['run_id']
save_checkpoint(latest, model_path)
latest['model']['lm_head.bias'][0] += 3
latest['best_val'] = 100.0
save_checkpoint(latest, best_path)
before = Path(best_path).read_bytes()
""",
        cells['load-model'], cells['training-setup'],
        """
current = report_and_save()
assert best_val < current['val'] < 100
assert Path(best_path).read_bytes() == before
# A genuine improvement must still replace the file.
with torch.no_grad():
    model.lm_head.bias[0] += 5
improved = estimate_loss(model, {}, block_size, batch_size, eval_batches, device, fixed)['val']
assert improved < best_val
""",
        cells['training-setup'],
        """
report_and_save()
assert torch.load(best_path, weights_only=True)['best_val'] == improved
""",
        # Only best.pt has been rewritten so far. The latest file still has no run ID.
        cells['load-model'],
        "assert run_id == torch.load(best_path, weights_only=True)['run_id']",
    )


def test_gpt_refuses_an_unrelated_or_orphaned_best(tmp_path: Path) -> None:
    cells = training_cells('gpt-v1.ipynb')
    execute_cells(
        tmp_path, *gpt_setup(cells), cells['training-loop'],
        f"""
from pathlib import Path
best = torch.load(best_path, weights_only=True)
best['run_id'] = 'another run'
save_checkpoint(best, best_path)
before = Path(best_path).read_bytes()
for remove_latest in (False, True):
    if remove_latest:
        Path(model_path).unlink()
    try:
        exec({cells['load-model']!r})
    except ValueError as error:
        assert 'best.pt' in str(error)
    else:
        raise AssertionError('unrelated best checkpoint accepted')
    assert Path(best_path).read_bytes() == before
""",
    )


def test_gpt_interrupts_restore_dropout_and_count_only_completed_updates(tmp_path: Path) -> None:
    cells = training_cells('gpt-v1.ipynb')
    execute_cells(
        tmp_path, *gpt_setup(cells), cells['training-loop'],
        f"""
from pathlib import Path
encode, decode = make_tokenizer(['\\n', 'b'])

def interrupt(*args):
    raise KeyboardInterrupt

def interrupt_cell(source, handle):
    try:
        exec(source, globals())
    except KeyboardInterrupt:
        pass
    else:
        raise AssertionError('expected an interrupt')
    finally:
        handle.remove()

interrupt_cell({cells['generated-text']!r}, model.register_forward_pre_hook(interrupt))
assert model.training
before = Path(model_path).read_bytes()
interrupt_cell({cells['training-loop']!r}, optimizer.register_step_pre_hook(interrupt))
assert Path(model_path).read_bytes() == before
assert steps_done == len(grad_norms) == 3
model.eval()  # an inspection cell may also leave the model in eval mode
modes = []

def record_mode(module, inputs):
    if torch.is_grad_enabled():
        modes.append(module.training)

hook = model.register_forward_pre_hook(record_mode)
""",
        cells['training-loop'], cells['loss-plot'], cells['grad-norm-plot'],
        """
hook.remove()
assert modes == [True, True, True]
assert steps_done == len(grad_norms) == 6
assert all(state['step'].item() == 6 for state in optimizer.state.values())
""",
    )


def test_gpt_nonfinite_update_preserves_both_checkpoints(tmp_path: Path) -> None:
    cells = training_cells('gpt-v1.ipynb')
    execute_cells(
        tmp_path, *gpt_setup(cells), cells['training-loop'],
        f"""
from pathlib import Path
before = {{p: Path(p).read_bytes() for p in (model_path, best_path)}}
optimizer.param_groups[0]['lr'] = float('nan')
max_iters = 1
try:
    exec({cells['training-loop']!r})
except FloatingPointError:
    pass
else:
    raise AssertionError('nonfinite update was accepted')
assert all(Path(p).read_bytes() == data for p, data in before.items())
""",
    )


def test_torch_examples_runs_on_cpu(tmp_path: Path) -> None:
    notebook = read(ROOT / 'torch-examples.ipynb', as_version=4)
    notebook.cells.append(new_code_cell("assert device == 'cpu'"))
    execute(notebook, tmp_path)
