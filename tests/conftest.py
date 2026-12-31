import os

os.environ['MPLBACKEND'] = 'Agg'  # draw without opening a window; read when Matplotlib is first imported

import pytest
import torch


@pytest.fixture(autouse=True)
def seeded():
    """Give every test the same random numbers, and put PyTorch's own sequence back afterwards."""
    with torch.random.fork_rng():
        torch.manual_seed(1337)
        yield
