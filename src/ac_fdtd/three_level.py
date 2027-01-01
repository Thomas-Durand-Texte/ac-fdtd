"""What a pressure-only scheme must remember of a step when something other than the wave acts.

The three-level update takes ``p^n - p^{n-1}`` for the flow of the previous step. That is true only
if nothing else has changed ``p^n``: whatever a source or a held node has added to it must be taken
away in the next step. In the absorbing shell nothing is, for its update is the first-order one,
with its own velocity. The rules are here once, for the NumPy references and the compiled classes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["HeldNode", "hold", "refuse_after_start", "release", "source_increments"]


def source_increments(signal: np.ndarray, first_step: int, in_shell: bool) -> np.ndarray:
    """What a soft source adds at each step: ``S_n``, minus the ``S_{n-1}`` of the step before.

    ``first_step`` is the step before which the source was added: the sample before that one has
    never entered the field. One element longer than the signal, to take the last sample away.
    """
    if in_shell:
        return signal.copy()
    increments = np.diff(signal, prepend=signal.dtype.type(0), append=signal.dtype.type(0))
    if first_step < signal.size:
        increments[first_step] = signal[first_step]
    elif first_step == signal.size:
        increments[first_step] = 0
    return increments


@dataclass
class HeldNode:
    """A cell whose pressure is prescribed for a window of steps.

    ``added`` is what holding it has added to its last value, which the next step must take away. It
    stays at zero in the absorbing shell.
    """

    cell: tuple[int, ...]
    start: int
    samples: np.ndarray
    in_shell: bool
    added: np.floating


def release(nodes: list[HeldNode], pressure: np.ndarray) -> None:
    """Take away what the last step has added, for all the nodes before any is held again: two may
    be the same cell."""
    for node in nodes:
        pressure[node.cell] -= node.added


def hold(nodes: list[HeldNode], p_new: np.ndarray, step: int) -> None:
    """Give the nodes whose window is open their value; where two share a cell, the last wins."""
    for node in nodes:
        offset = step - node.start
        active = 0 <= offset < node.samples.size
        value = node.samples[offset] if active else p_new[node.cell]
        node.added = node.added * 0 if node.in_shell else value - p_new[node.cell]
        p_new[node.cell] = value


def refuse_after_start(step_index: int, what: str) -> None:
    """The velocity is not stored: what needs it must come before the first step."""
    if step_index > 0:
        raise ValueError(f"{what} before the first step: this scheme does not store the velocity")
