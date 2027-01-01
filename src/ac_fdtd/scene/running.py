"""Run a scene under the limits of the machine, and leave its results in a folder.

:func:`run` first takes a place among the active runs, checks the scene again and looks at the free
memory. It then steps in chunks of a fraction of a second, and between two of them it
looks at its memory, at the clock and at requests to stop. A run can stop between two steps only and
its memory grows nowhere else, so this needs no thread.

However it ends, what was computed is written: all of it, or all up to the last step.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import signal
import subprocess
import threading
import time
import traceback
import zipfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np

from ..air import AirAbsorption
from ..c_backend import CAcousticFDTD, CScalarFDTD
from ..cpml import AbsorbingBoundary
from ..geometry import BuiltGeometry
from ..scalar import ScalarFDTD
from ..scheme import AcousticFDTD
from . import registry
from .checks import (
    CheckReport,
    Code,
    Estimate,
    Finding,
    build_scene_geometry,
    check,
    make_driver,
    memory_caps,
)
from .machine import GB, MachineLimits, MachineState, load_limits, process_bytes, read_machine
from .results import RunState, RunStatus, write_json, write_status
from .schema import Backend, Input, Quantity, Samples, Scene, SceneError, Scheme, load_scene
from .signals import sample_input

__all__ = ["RunRefused", "RunResult", "run"]

#: A run is stopped when it takes this much more than its estimate, itself an upper one: something
#: is not as the estimate believes, and nothing tells where it would end.
_MEMORY_TOLERANCE = 1.25

#: Seconds between two looks at the memory, the clock and the requests; between two status files.
_CHUNK_SECONDS = 0.25
_STATUS_SECONDS = 1.0

Solver = ScalarFDTD | AcousticFDTD | CScalarFDTD | CAcousticFDTD


class RunRefused(Exception):
    """The run did not start, and nothing was written. ``errors`` says why; ``report`` is the
    check, if it was reached."""

    def __init__(self, errors: Sequence[Finding], report: CheckReport | None = None) -> None:
        self.errors, self.report = tuple(errors), report
        super().__init__("\n".join(map(str, self.errors)))


@dataclass(frozen=True)
class RunResult:
    run_dir: Path
    status: RunStatus


def run(
    scene: Scene | str | Path | Mapping[str, Any],
    out_dir: str | Path,
    limits: MachineLimits | None = None,
    allow_files: bool = False,
    cancel: threading.Event | None = None,
    echo: Callable[[str], None] | None = None,
) -> RunResult:
    """Run a scene. The results are in ``<out_dir>/<name>/<date>-<hash>/``.

    Ctrl-C and SIGTERM stop it cleanly when it is called from the main thread.

    Args:
        scene: As for :func:`ac_fdtd.scene.check`.
        out_dir: Created if needed.
        limits: Default: the limits file of this machine.
        allow_files: As for :func:`~ac_fdtd.scene.load_scene`.
        cancel: Set it from another thread to stop the run.
        echo: Gets each line of the log as it is written, such as ``print``.

    Returns:
        The folder and the last status. A run that was stopped or failed on the way returns too:
        look at ``status.state``.

    Raises:
        RunRefused: If it cannot start.
    """
    limits = limits or load_limits()
    cancel = cancel or threading.Event()
    if not isinstance(scene, Scene):
        try:
            scene = load_scene(scene, allow_files)
        except SceneError:
            pass  # the check reports it
    before = process_bytes()  # this process may hold other things
    with _stop_signals(cancel):
        try:
            with registry.claim(limits.max_runs) as (place, others):
                machine = read_machine(sum(other.memory_bytes for other in others))
                report = check(scene, limits, machine, allow_files)
                if not report.ok:
                    raise RunRefused(report.errors, report)
                assert isinstance(scene, Scene) and report.estimate is not None
                _check_room(report, limits, machine)
                folder = _new_folder(Path(out_dir), scene)
                place.write(report.estimate.memory_bytes, str(folder.resolve()))
                cap = min(
                    _MEMORY_TOLERANCE * report.estimate.memory_bytes,
                    memory_caps(scene, limits, machine)[0],
                )
                job = _Job(scene, report, folder, before + cap, cancel, echo)
                return RunResult(folder, job.run())
        except registry.TooManyRuns as error:
            where = ", ".join(other.run_dir or "one being checked" for other in error.runs)
            raise RunRefused(
                [
                    Finding(
                        Code.BUSY,
                        "$",
                        f"{len(error.runs)} of {limits.max_runs} runs are active: {where}",
                        "wait for its end or cancel it",
                    )
                ]
            ) from None


def _check_room(report: CheckReport, limits: MachineLimits, machine: MachineState) -> None:
    """The memory free now, whatever takes the rest. The reserve is not taken off a second time: if
    the program it is for is loaded already, the memory free now is without it."""
    assert report.estimate is not None
    if machine.available is None:
        return
    room = machine.available / GB - limits.os_headroom_gb
    needed = report.estimate.memory_bytes / GB
    if needed > room:
        finding = Finding(
            Code.NO_ROOM,
            "$",
            f"it needs {needed:.1f} GB, and {machine.available / GB:.1f} GB are free now, of which "
            f"{limits.os_headroom_gb:g} are kept for the system",
            "close other programs, or make the scene smaller",
        )
        raise RunRefused([finding], report)


def _new_folder(out_dir: Path, scene: Scene) -> Path:
    stamp = f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{scene.scene_hash[:8]}"
    parent = out_dir.expanduser() / scene.name
    parent.mkdir(parents=True, exist_ok=True)
    for number in range(1, 1000):  # the same scene twice in a second
        folder = parent / (stamp if number == 1 else f"{stamp}-{number}")
        try:
            folder.mkdir()
            return folder
        except FileExistsError:
            continue
    raise FileExistsError(folder)


@contextmanager
def _stop_signals(cancel: threading.Event) -> Iterator[None]:
    """Ctrl-C and SIGTERM ask for a clean stop; a second Ctrl-C interrupts at once."""
    if threading.current_thread() is not threading.main_thread():
        yield  # only the main thread may set handlers
        return

    def ask(number: int, frame: object) -> None:
        if cancel.is_set() and number == signal.SIGINT:
            raise KeyboardInterrupt
        cancel.set()

    previous = {number: signal.signal(number, ask) for number in (signal.SIGINT, signal.SIGTERM)}
    try:
        yield
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)


# -- the solver ------------------------------------------------------------------------------------

_SOLVERS: dict[tuple[Scheme, Backend], type[Solver]] = {
    (Scheme.PRESSURE_ONLY, Backend.NUMPY): ScalarFDTD,
    (Scheme.PRESSURE_ONLY, Backend.C): CScalarFDTD,
    (Scheme.PRESSURE_VELOCITY, Backend.NUMPY): AcousticFDTD,
    (Scheme.PRESSURE_VELOCITY, Backend.C): CAcousticFDTD,
}


def make_solver(scene: Scene, estimate: Estimate) -> tuple[Solver, BuiltGeometry]:
    """The solver of a checked scene, with its sources, microphones and membranes, all in the order
    of the scene."""
    built = build_scene_geometry(scene, estimate.dx)
    options: dict[str, Any] = {
        "walls": scene.domain.walls,
        "dtype": np.dtype(scene.dtype.value),
        "rigid_cells": built.rigid_cells if scene.objects else None,
    }
    # Only what the scene uses: not every solver has each option, and the check has seen to it.
    if built.obstacle_admittance is not None:
        options["obstacle_admittance"] = built.obstacle_admittance
    if built.absorbing:
        options["absorbing_boundary"] = AbsorbingBoundary.open_field(
            built.cpml_cells, faces=built.absorbing
        )
    if scene.air_absorption:
        options["air_absorption"] = AirAbsorption()
    solver = _SOLVERS[scene.scheme, estimate.backend](built.grid, scene.medium, **options)

    middles = (np.arange(estimate.steps) + 0.5) * solver.dt  # when a sample of a source acts
    for source in scene.sources:
        flow = sample_input(source.input, middles)
        # The solvers take a volume velocity per unit volume.
        solver.add_volume_source(built.to_grid(source.position_m), flow / built.grid.dx**3)
    for mic in scene.mics:
        point = built.to_grid(mic.position_m)
        if mic.quantity is Quantity.PRESSURE:
            solver.add_pressure_receiver(point)
        else:
            assert mic.axis is not None
            solver.add_velocity_receiver(point, mic.axis.number)
    for speaker in scene.speakers:
        driver = make_driver(speaker, solver.dt, estimate.steps)
        solver.add_membrane(built.membranes[speaker.id], driver)
    return solver, built


# -- the run ---------------------------------------------------------------------------------------


class _Job:
    """One run, from its folder to its results."""

    def __init__(
        self,
        scene: Scene,
        report: CheckReport,
        folder: Path,
        most_bytes: float,
        cancel: threading.Event,
        echo: Callable[[str], None] | None,
    ) -> None:
        assert report.estimate is not None
        self.scene, self.report, self.estimate = scene, report, report.estimate
        self.folder, self.most_bytes = folder, most_bytes
        self.cancel, self.echo = cancel, echo
        self.steps = self.estimate.steps
        self.step = 0
        self.peak_bytes = 0
        self.samples: dict[str, str] = {}
        self.start = time.monotonic()

    def log(self, text: str) -> None:
        with (self.folder / "log.txt").open("a", encoding="utf-8") as file:
            for line in text.splitlines():
                file.write(f"{datetime.now(UTC):%Y-%m-%d %H:%M:%S} {line}\n")
        if self.echo:
            self.echo(text)

    def status(self, state: RunState, eta: float | None = None, message: str = "") -> RunStatus:
        memory = process_bytes()
        self.peak_bytes = max(self.peak_bytes, memory)
        status = RunStatus(state, self.step, self.steps, eta, memory, message)
        write_status(self.folder, status)
        return status

    def run(self) -> RunStatus:
        # The status first: the folder is known to the other processes already.
        self.status(RunState.RUNNING)
        write_json(self.folder / "scene.json", json.loads(self.scene.canonical_json))
        write_json(self.folder / "check.json", self.report.to_dict())
        self.log(str(self.report.memory_forecast))
        self.log(f"results in {self.folder}")  # known now, to follow it from elsewhere
        for warning in self.report.warnings:
            self.log(f"warning: {warning}")

        solver = None
        try:
            self.scene, document, self.samples = _keep_samples(self.scene, self.folder)
            if self.samples:
                write_json(self.folder / "scene.json", document)
            # Without the geometry: the solver has its own copy of the mask.
            solver = make_solver(self.scene, self.estimate)[0]
            e = self.estimate
            self.log(f"{self.scene.scheme} in {e.backend}, {e.shape} cells, {self.steps} steps")
            state, message = self._advance(solver)
            if state is RunState.DONE and not np.isfinite(np.sum(solver.p, dtype=np.float64)):
                state, message = RunState.FAILED, "the pressure is not finite: the run is unstable"
        except Exception as error:  # a driver of another package, no memory, a full disk...
            state, message = RunState.FAILED, f"{type(error).__name__}: {error}"
            self.log(traceback.format_exc())
        if solver is not None:
            self.step = solver.step_index
        try:
            self._write_results(solver)
        except Exception as error:
            state, message = RunState.FAILED, f"the results were not written: {error}"
            self.log(traceback.format_exc())
        # Last: whoever sees it can read the results.
        status = self.status(state, message=message)
        self.log(f"{state} at step {self.step} of {self.steps}{message and ': '}{message}")
        return status

    def _advance(self, solver: Solver) -> tuple[RunState, str]:
        most_seconds = self.report.limits["max_wall_time_s"]
        chunk = 1
        begun = last_status = time.monotonic()
        while self.step < self.steps:
            if self.cancel.is_set():
                return RunState.CANCELLED, "on request"
            memory, now = process_bytes(), time.monotonic()
            self.peak_bytes = max(self.peak_bytes, memory)
            if memory > self.most_bytes:
                return (
                    RunState.KILLED_MEMORY,
                    f"the process has {memory / GB:.2f} GB, over the "
                    f"{self.most_bytes / GB:.2f} GB it may have",
                )
            if now - self.start > most_seconds:
                return RunState.KILLED_TIME, f"after the {most_seconds:g} s allowed"
            if now - last_status >= _STATUS_SECONDS:
                left = (now - begun) / self.step * (self.steps - self.step) if self.step else None
                self.status(RunState.RUNNING, left)
                last_status = now

            chunk = min(chunk, self.steps - self.step)
            solver.run(chunk)
            self.step += chunk
            elapsed = max(time.monotonic() - now, 1e-6)
            # Towards the time wanted, at most twice as many steps as before: the first ones may
            # be faster or slower than the others.
            chunk = max(1, min(2 * chunk, int(chunk * _CHUNK_SECONDS / elapsed)))
        return RunState.DONE, ""

    def _write_results(self, solver: Solver | None) -> None:
        """In the order the scene gave to :func:`make_solver`."""
        dt, n = self.estimate.dt, np.arange(self.step)
        mics: dict[str, np.ndarray] = {
            "t_pressure": (n + 1.0) * dt,
            "t_velocity": (n - 0.5) * dt,
        }
        membranes: dict[str, np.ndarray] = {"t_velocity": (n + 0.5) * dt, "t_force": n * dt}
        if solver is not None:
            for quantity in Quantity:
                names = [mic.id for mic in self.scene.mics if mic.quantity is quantity]
                if names:
                    rows = getattr(solver, f"recorded_{quantity.value}")
                    mics |= {
                        f"{quantity.value}/{name}": row
                        for name, row in zip(names, rows, strict=True)
                    }
            for number, speaker in enumerate(self.scene.speakers[: len(solver._membranes)]):
                record = solver.recorded_membrane(number)
                # A driver that failed in a step had no velocity to give for it.
                membranes[f"{speaker.id}/velocity"] = record.velocity[: self.step]
                membranes[f"{speaker.id}/force"] = record.force[: self.step]
                for name, values in record.driver.items():
                    membranes[f"{speaker.id}/driver/{name}"] = values[: self.step]
        _write_arrays(self.folder / "mics.npz", mics)
        _write_arrays(self.folder / "membranes.npz", membranes)

        e = self.estimate
        write_json(
            self.folder / "meta.json",
            {
                **_version(),
                "scheme": self.scene.scheme,
                "backend": e.backend,
                "dtype": self.scene.dtype,
                "dx": e.dx,
                "dt": e.dt,
                "shape": e.shape,
                "steps_done": self.step,
                "wall_time_s": round(time.monotonic() - self.start, 3),
                "peak_memory_bytes": self.peak_bytes,
                "samples_sha256": self.samples,
            },
        )


def _write_arrays(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    # Through a dict of members, not keyword arguments, which could not be called "file".
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED, allowZip64=True) as archive:
        for name, array in arrays.items():
            with archive.open(f"{name}.npy", "w", force_zip64=True) as member:
                np.lib.format.write_array(member, np.asarray(array), allow_pickle=False)


def _keep_samples(scene: Scene, folder: Path) -> tuple[Scene, Any, dict[str, str]]:
    """Copy the files of samples into the folder of the run, before anything reads them.

    Returns:
        The scene that reads the copies, its JSON with their names, and the sha256 of each one. So
        what is kept is what is played, even if the original changes during the run.
    """
    document = json.loads(scene.canonical_json)
    names: dict[Path, str] = {}
    hashes: dict[str, str] = {}

    def keep(signal: Input | None, given: Any) -> Input | None:
        if not isinstance(signal, Samples) or signal.file is None:
            return signal
        if signal.file not in names:
            # Numbered: two folders may each have a file of that name.
            name = f"samples/{len(names) + 1}-{signal.file.name}"
            (folder / "samples").mkdir(exist_ok=True)
            shutil.copyfile(signal.file, folder / name)
            with (folder / name).open("rb") as copy:
                hashes[name] = hashlib.file_digest(copy, "sha256").hexdigest()
            names[signal.file] = name
        given["samples_file"] = names[signal.file]
        return replace(signal, file=(folder / names[signal.file]).resolve())

    sources = tuple(
        replace(source, input=keep(source.input, given["input"]))
        for source, given in zip(scene.sources, document.get("sources", ()), strict=True)
    )
    speakers = tuple(
        replace(
            speaker,
            drive=replace(
                speaker.drive, input=keep(speaker.drive.input, given["drive"].get("input"))
            ),
        )
        for speaker, given in zip(scene.speakers, document.get("speakers", ()), strict=True)
    )
    return replace(scene, sources=sources, speakers=speakers), document, hashes


def _version() -> dict[str, str | None]:
    """The version, and the commit when this package runs from its own repository. The sources may
    also be a copy inside another project, whose commit would be a false answer."""
    try:
        version = metadata.version("ac-fdtd")
    except metadata.PackageNotFoundError:
        version = None
    package = Path(__file__).resolve().parents[1]
    commit = None
    try:
        answer = subprocess.run(
            ["git", "-C", str(package), "rev-parse", "--show-toplevel", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.split("\n")
        if len(answer) >= 2 and Path(answer[0]) / "src" / "ac_fdtd" == package:
            commit = answer[1]
    except (OSError, subprocess.SubprocessError):
        pass
    return {"ac_fdtd_version": version, "ac_fdtd_commit": commit}
