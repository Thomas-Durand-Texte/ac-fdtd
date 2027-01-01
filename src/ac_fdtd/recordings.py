"""What the receivers of a solver have recorded, whichever way the solver keeps it.

A receiver added part-way through a run has a shorter recording than the others. Padding it would
put the recordings on different time bases without saying so, so a table of all of them exists only
when they have one length; otherwise each is read by itself.
"""

from __future__ import annotations

import operator
from collections.abc import Sequence

import numpy as np

__all__ = ["channel_of_chunks", "channel_of_lists", "table_of_chunks", "table_of_lists"]


def _refuse(quantity: str) -> ValueError:
    return ValueError(
        "the receivers were not all added at the same step, so their recordings have different "
        f"lengths: read each one with {quantity}_recording(channel)"
    )


def _channel(channel: int, count: int) -> int:
    channel = operator.index(channel)
    if not 0 <= channel < count:
        raise IndexError(f"there is no channel {channel}, the receivers are {count}")
    return channel


# -- one list of samples per receiver: the NumPy classes -------------------------------------------


def table_of_lists(recordings: Sequence[Sequence[float]], quantity: str) -> np.ndarray:
    """All the recordings, as ``(channel, sample)``."""
    if not recordings:
        return np.zeros((0, 0))
    if len({len(samples) for samples in recordings}) > 1:
        raise _refuse(quantity)
    return np.array(recordings)


def channel_of_lists(recordings: Sequence[Sequence[float]], channel: int) -> np.ndarray:
    return np.array(recordings[_channel(channel, len(recordings))])


# -- one array per run, of all the receivers there were: the compiled classes ----------------------


def table_of_chunks(
    chunks: Sequence[np.ndarray], count: int, dtype: np.dtype, quantity: str
) -> np.ndarray:
    """All the recordings of ``count`` receivers, as ``(channel, sample)``."""
    if not chunks:
        return np.zeros((count, 0), dtype=dtype)
    if any(len(chunk) != count for chunk in chunks):
        raise _refuse(quantity)
    return np.concatenate(chunks, axis=1)


def channel_of_chunks(
    chunks: Sequence[np.ndarray], count: int, channel: int, dtype: np.dtype
) -> np.ndarray:
    """A receiver is in the runs made since it was added."""
    channel = _channel(channel, count)
    parts = [chunk[channel] for chunk in chunks if channel < len(chunk)]
    return np.concatenate(parts) if parts else np.zeros(0, dtype=dtype)
