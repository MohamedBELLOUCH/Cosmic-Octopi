"""Atomic pickle checkpoints for resumable Box2D experiments."""

import os
from pathlib import Path
import pickle
from tempfile import NamedTemporaryFile
from time import sleep


def _retry_windows_lock(operation, *args, **kwargs):
    # Windows can refuse a rename or delete while another handle has the file open.
    delays = (0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 2.0, 2.0, 2.0)
    for delay in delays:
        try:
            return operation(*args, **kwargs)
        except OSError as error:
            code = getattr(error, "winerror", None)
            locked = code in (5, 32, 33) or (code is None and isinstance(error, PermissionError))
            if os.name != "nt" or not locked:
                raise
            sleep(delay)
    return operation(*args, **kwargs)


def remove_checkpoint(path):
    _retry_windows_lock(path.unlink, missing_ok=True)


def save_checkpoint(path, value):
    """Serialize once and publish atomically, retaining the previous file until replacement succeeds."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(dir=path.parent, delete=False)
    staged = Path(stream.name)
    try:
        with stream:
            pickle.dump(value, stream, protocol=pickle.HIGHEST_PROTOCOL)
        _retry_windows_lock(staged.replace, path)
    except BaseException as error:
        try:
            remove_checkpoint(staged)
        except OSError as cleanup_error:
            error.add_note(f"Could not remove temporary checkpoint {staged}: {cleanup_error}")
        raise
