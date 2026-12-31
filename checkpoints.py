"""Saving training checkpoints, shared by the notebooks and scripts."""

import os
from os import PathLike
from typing import Any

import torch


def save_checkpoint(checkpoint: dict[str, Any], path: str | PathLike[str]) -> None:
    """Write checkpoint to path without ever leaving a half-written file there.

    It is written to a temporary file next to path first and renamed once it is complete.
    If saving is cut short, the previous file at path is still whole.
    """
    root, extension = os.path.splitext(path)
    temporary = f'{root}.tmp{extension}'  # same extension, so git ignores it too
    with open(temporary, 'wb') as f:
        torch.save(checkpoint, f)
        f.flush()
        os.fsync(f.fileno())  # on the disk before the rename, in case the computer loses power
    os.replace(temporary, path)
