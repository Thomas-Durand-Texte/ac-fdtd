"""The folder of a run: what is in it, and how to read it.

::

    scene.json       the scene as given, but for the names of its files of samples
    samples/         a copy of these files, which scene.json names: the folder can be run again
    check.json       the report that allowed the run
    status.json      state, step, time left; rewritten about once a second
    meta.json        version, solver, dx, dt, duration, memory, sha256 of each file of samples
    mics.npz         pressure/<id> and velocity/<id>, with t_pressure and t_velocity
    membranes.npz    <id>/velocity, <id>/force, <id>/driver/<channel>, with t_velocity, t_force
    log.txt

The instants differ because the scheme is staggered: with ``n`` from 0, a pressure is at
``(n + 1) dt``, the velocity of a microphone at ``(n - 1/2) dt``, that of a membrane at
``(n + 1/2) dt`` and the force on it at ``n dt``. The channels of a driver are at the instant its
own documentation gives. A run that was stopped has all of it up to its last step.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np

from .registry import active_runs
from .schema import Quantity

__all__ = [
    "MembraneRecording",
    "Recording",
    "Results",
    "RunState",
    "RunStatus",
    "load_results",
    "read_status",
]

#: The usual reference of sound pressure levels, in Pa.
_REFERENCE_PRESSURE = 20e-6

#: The sound has arrived when it first reaches this part of its peak: 20 dB under it.
_ARRIVAL = 0.1


class RunState(StrEnum):
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"
    KILLED_MEMORY = "killed_memory"
    KILLED_TIME = "killed_time"


@dataclass(frozen=True)
class RunStatus:
    """``eta_s`` is ``None`` until it can be told, and once the run has ended."""

    state: RunState
    step: int
    steps: int
    eta_s: float | None
    memory_bytes: int
    message: str = ""


def write_json(path: Path, content: Any) -> None:
    """Replace the file in one go, so that a reader never sees half of it."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def write_status(run_dir: Path, status: RunStatus) -> None:
    write_json(run_dir / "status.json", asdict(status))


def read_status(run_dir: str | Path) -> RunStatus:
    """The state of a run, from any process.

    A run whose process died could not write it: it is told by its missing place among the active
    runs, and reported as failed.
    """
    run_dir = Path(run_dir)
    # Before the file: a run that ends between the two has then written its last state.
    active = {run.run_dir for run in active_runs()}
    content = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    status = RunStatus(**{**content, "state": RunState(content["state"])})
    if status.state is RunState.RUNNING and str(run_dir.resolve()) not in active:
        return replace(status, state=RunState.FAILED, eta_s=None, message="its process ended")
    return status


@dataclass(frozen=True, eq=False)
class Recording:
    """What a microphone recorded, in Pa or m/s, at the instants ``t`` in seconds."""

    quantity: Quantity
    t: np.ndarray
    values: np.ndarray


@dataclass(frozen=True, eq=False)
class MembraneRecording:
    """The history of a membrane, in m/s and N, towards its front."""

    t_velocity: np.ndarray
    velocity: np.ndarray
    t_force: np.ndarray
    force: np.ndarray
    driver: Mapping[str, np.ndarray]

    @property
    def excursion(self) -> np.ndarray:
        """In m: the driver's own ``x`` if it has one, else the integral of the velocity."""
        if "x" in self.driver:
            return self.driver["x"]
        dt = self.t_velocity[0] * 2.0 if self.t_velocity.size else 0.0
        return np.cumsum(self.velocity) * dt


@dataclass(frozen=True, eq=False)
class Results:
    run_dir: Path
    status: RunStatus
    meta: Mapping[str, Any]
    mics: Mapping[str, Recording]
    membranes: Mapping[str, MembraneRecording]

    def summary(self) -> dict[str, Any]:
        """A few numbers for each microphone and membrane, ready for JSON.

        A number is ``None`` when it does not exist: the arrival of a silence, or anything about a
        record that is not finite, as an unstable run leaves; ``message`` then says what happened.
        """
        mics = {}
        for name, mic in self.mics.items():
            size = np.abs(mic.values.astype(np.float64))
            peak = _peak(size)
            entry: dict[str, Any] = {
                "quantity": mic.quantity.value,
                "peak": peak,
                # Divided by the peak first: the square of a large value may be infinite.
                "rms": peak * float(np.sqrt(np.mean((size / peak) ** 2))) if peak else peak,
                # When it first comes within 20 dB of its peak.
                "arrival_s": float(mic.t[np.argmax(size >= _ARRIVAL * peak)]) if peak else None,
            }
            if mic.quantity is Quantity.PRESSURE:
                entry["peak_spl_db"] = (
                    20.0 * math.log10(peak / _REFERENCE_PRESSURE) if peak else None
                )
            mics[name] = entry
        membranes = {
            name: {
                "peak_excursion_m": _peak(membrane.excursion),
                "peak_velocity_m_s": _peak(membrane.velocity),
            }
            for name, membrane in self.membranes.items()
        }
        return {
            "state": self.status.state.value,
            "message": self.status.message,
            "step": self.status.step,
            "steps": self.status.steps,
            "mics": mics,
            "speakers": membranes,
            "run_dir": str(self.run_dir),
            "files": sorted(str(path) for path in self.run_dir.iterdir()),
        }


def _peak(values: np.ndarray) -> float | None:
    peak = float(np.abs(values).max(initial=0.0))
    return peak if math.isfinite(peak) else None


def _read_arrays(path: Path) -> dict[str, np.ndarray]:
    """The arrays of a file, by name. ``np.load`` takes ``a.npy`` for the array ``a``, so that of a
    microphone called ``a.npy`` needs its full name in the archive."""
    with np.load(path, allow_pickle=False) as content:
        return {name: content[f"{name}.npy"] for name in content.files}


def load_results(run_dir: str | Path) -> Results:
    """Read the folder of a run that has ended.

    Raises:
        FileNotFoundError: If it is still running, or died before it could write its results.
    """
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    mics: dict[str, Recording] = {}
    content = _read_arrays(run_dir / "mics.npz")
    for key, values in content.items():
        kind, _, name = key.partition("/")
        if name:
            mics[name] = Recording(Quantity(kind), content[f"t_{kind}"], values)
    membranes = {}
    content = _read_arrays(run_dir / "membranes.npz")
    names = [key.partition("/")[0] for key in content if key.endswith("/velocity")]
    for name in dict.fromkeys(names):
        channels = f"{name}/driver/"
        membranes[name] = MembraneRecording(
            t_velocity=content["t_velocity"],
            velocity=content[f"{name}/velocity"],
            t_force=content["t_force"],
            force=content[f"{name}/force"],
            driver={
                key.removeprefix(channels): values
                for key, values in content.items()
                if key.startswith(channels)
            },
        )
    return Results(run_dir, read_status(run_dir), meta, mics, membranes)
