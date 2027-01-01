"""What the solvers take from outside, checked and copied: signals, masks, steps and faces.

A solver keeps what it is given for the whole run. So it keeps a copy: the caller may use the array
again, or change it, and the run must not see it.
"""

from __future__ import annotations

import operator
from collections.abc import Iterable

import numpy as np

__all__ = ["check_faces", "first_step", "signal_samples", "solid_mask"]


def signal_samples(signal: np.ndarray, dtype: np.dtype) -> np.ndarray:
    """The samples of a source, as a copy.

    Raises:
        ValueError: If it has not one dimension, or holds a value that is not finite in ``dtype``:
            one would spread to the whole field.
    """
    samples = np.array(signal, dtype=dtype)
    if samples.ndim != 1:
        raise ValueError(f"a signal has one dimension, this one has the shape {samples.shape}")
    if not np.isfinite(samples).all():
        raise ValueError("the signal holds a value that is not finite")
    return samples


def solid_mask(rigid_cells: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """The mask of solid cells, as a copy in C order."""
    rigid = np.array(rigid_cells, dtype=bool, order="C")
    if rigid.shape != shape:
        raise ValueError(f"rigid_cells shape {rigid.shape} does not match the grid {shape}")
    return rigid


def first_step(start: int) -> int:
    """The step a window opens at: a whole number, not negative."""
    start = operator.index(start)
    if start < 0:
        raise ValueError(f"start must be non-negative, got {start}")
    return start


def check_faces(faces: Iterable[tuple[int, int]], allowed: tuple[tuple[int, int], ...]) -> None:
    """Refuse a face that does not exist: it would be left out without a word."""
    unknown = [face for face in faces if face not in allowed]
    if unknown:
        raise ValueError(f"faces must hold (axis, side) pairs among {allowed}, got {unknown}")
