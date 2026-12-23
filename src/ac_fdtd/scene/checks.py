"""Whether a scene can run on this machine, what it costs, and what looks wrong in it.

:func:`check` goes from what is free to what is not, and stops at the first stage that fails:

1. the scene is valid;
2. a solver can do what it asks;
3. its size and cost, from numbers only;
4. the memory allowed. **Nothing that grows with the scene is allocated before this point.**
5. the geometry is built: leaks, vanished walls, blocked membranes;
6. sources, microphones and drivers, on the grid.

What would give a wrong answer or harm the machine is an error. What may be intended is a warning.
The estimate of the time only ever warns: it is not calibrated on the machine.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np

from .. import c_backend
from ..geometry import Baffle, BuiltGeometry, GeometryError, build_geometry
from ..membrane import MembraneDriver, PrescribedVelocity
from . import cost
from .drivers import find_driver, installed_drivers
from .machine import GB, MachineLimits, MachineState, ReserveMode, load_limits, read_machine
from .schema import (
    Backend,
    Boundary,
    DriveKind,
    GaussianPulse,
    LogSweep,
    Quantity,
    Samples,
    Scene,
    SceneError,
    Scheme,
    Sine,
    Speaker,
    load_scene,
)
from .signals import sample_input

__all__ = [
    "CheckReport",
    "CheckStatus",
    "Code",
    "Estimate",
    "Finding",
    "MemoryForecast",
    "check",
]

#: Relative difference between a driver's own area and the membrane's above which it is reported.
_AREA_WARNING = 0.05

#: Points per wavelength at f_max_hz under which the speed of sound is wrong by several per cent.
_FEW_POINTS = 6.0


class CheckStatus(StrEnum):
    OK = "ok"
    INVALID = "invalid"  # the scene must be changed
    REFUSED = "refused"  # it is too large for this machine and its limits


class Code(StrEnum):
    """What a finding is about, for programs. Errors start with E, warnings with W."""

    SCENE = "E_SCENE"
    UNSUPPORTED = "E_UNSUPPORTED"
    GRID = "E_GRID"
    MEMORY = "E_MEMORY"
    GEOMETRY = "E_GEOMETRY"
    POSITION = "E_POSITION"
    SIGNAL = "E_SIGNAL"
    DRIVER = "E_DRIVER"
    BUSY = "E_BUSY"
    NO_ROOM = "E_NO_ROOM"
    STAIRCASE = "W_STAIRCASE"
    RESERVE = "W_RESERVE"
    AVAILABLE = "W_AVAILABLE"
    TIME = "W_TIME"
    RESOLUTION = "W_RESOLUTION"
    NO_LOSS = "W_NO_LOSS"
    NO_EFFECT = "W_NO_EFFECT"
    AREA = "W_AREA"


@dataclass(frozen=True)
class Finding:
    code: Code
    path: str
    message: str
    hint: str

    def __str__(self) -> str:
        return f"{self.path}: {self.message} (hint: {self.hint})"


@dataclass(frozen=True)
class Estimate:
    """``memory_bytes`` is an upper estimate; ``time_s`` an order of magnitude, not calibrated."""

    shape: tuple[int, int, int]
    cells: int
    dx: float
    dt: float
    steps: int
    backend: Backend
    memory_bytes: int
    time_s: float
    time_calibrated: bool = False


@dataclass(frozen=True)
class MemoryForecast:
    """In GB. ``None`` where the system does not say how much is free."""

    run_gb: float
    available_now_gb: float | None
    free_during_run_gb: float | None
    free_if_reserve_used_gb: float | None
    in_flight_gb: float

    def __str__(self) -> str:
        if self.available_now_gb is None:
            return f"memory: run {self.run_gb:.1f} GB · free now unknown"
        text = (
            f"memory: run {self.run_gb:.1f} GB · free now {self.available_now_gb:.1f} GB · "
            f"free during run {self.free_during_run_gb:.1f} GB"
        )
        if self.free_if_reserve_used_gb != self.free_during_run_gb:
            text += f" · if the reserve is used too: {self.free_if_reserve_used_gb:.1f} GB"
        return text


@dataclass(frozen=True)
class CheckReport:
    """``estimate`` and ``memory_forecast`` are ``None`` when the check stopped before them.

    ``limits`` holds the caps that applied, in GB and seconds.
    """

    status: CheckStatus
    errors: tuple[Finding, ...]
    warnings: tuple[Finding, ...]
    estimate: Estimate | None
    memory_forecast: MemoryForecast | None
    limits: Mapping[str, float]
    scene_hash: str | None

    @property
    def ok(self) -> bool:
        return self.status is CheckStatus.OK

    def to_dict(self) -> dict[str, Any]:
        """For JSON."""
        return {"ok": self.ok, **dataclasses.asdict(self)}


class _Findings:
    def __init__(self) -> None:
        self.errors: list[Finding] = []
        self.warnings: list[Finding] = []

    def add(self, code: Code, path: str, message: str, hint: str) -> None:
        kind = self.errors if code.value.startswith("E") else self.warnings
        kind.append(Finding(code, path, message, hint))


def check(
    scene: Scene | str | Path | Mapping[str, Any],
    limits: MachineLimits | None = None,
    machine: MachineState | None = None,
    allow_files: bool = False,
) -> CheckReport:
    """Check a scene. It never raises for a bad scene: the report has the errors.

    Args:
        scene: A loaded scene, or anything :func:`ac_fdtd.scene.load_scene` takes.
        limits: Default: the limits file of this machine.
        machine: Default: the memory of this machine now.
        allow_files: As for :func:`~ac_fdtd.scene.load_scene`, which gets it.

    Raises:
        SceneError: If the limits file of this machine is not valid.
    """
    limits = limits or load_limits()
    machine = machine or read_machine()
    found = _Findings()

    if not isinstance(scene, Scene):
        try:
            scene = load_scene(scene, allow_files)
        except SceneError as error:
            for issue in error.issues:
                found.add(Code.SCENE, issue.path, issue.message, issue.hint)
            return CheckReport(
                CheckStatus.INVALID, tuple(found.errors), (), None, None, _caps(None, limits), None
            )

    estimate = forecast = None

    def report(status: CheckStatus) -> CheckReport:
        return CheckReport(
            status,
            tuple(found.errors),
            tuple(found.warnings),
            estimate,
            forecast,
            _caps(scene, limits),
            scene.scene_hash,
        )

    backend = _choose_backend(scene, found)
    if backend is None:
        return report(CheckStatus.INVALID)

    hard_cap, reserve_cap = memory_caps(scene, limits, machine)
    # A dx that suits the walls may be sought among many. No need, if the coarsest is too fine.
    if cost.fewest_bytes(scene) > hard_cap:
        _refuse_memory(found, cost.fewest_bytes(scene), hard_cap, at_least=True)
        return report(CheckStatus.REFUSED)
    try:
        dx = cost.choose_dx(scene)
    except ValueError as error:
        hint = 'change a thickness, or set "dx_m" instead of "points_per_wavelength"'
        found.add(Code.GRID, "grid", str(error), hint)
        return report(CheckStatus.INVALID)

    plan = cost.plan_run(scene, dx, backend)
    needed, seconds = cost.memory_bytes(scene, plan), cost.run_time(scene, plan)
    grid = plan.grid
    estimate = Estimate(grid.shape, grid.n_cells, dx, plan.dt, plan.steps, backend, needed, seconds)
    forecast = _forecast(needed, limits, machine)
    if not _check_layer(scene, plan, found):
        return report(CheckStatus.INVALID)
    if not _check_memory(needed, hard_cap, reserve_cap, limits, forecast, found):
        return report(CheckStatus.REFUSED)
    _warn_time(scene, seconds, limits, found)
    _warn_physics(scene, dx, found)

    paths = _paths(scene)
    try:
        built = build_scene_geometry(scene, dx)
    except GeometryError as error:
        for problem in error.problems:
            path, message = _locate(problem, paths)
            found.add(Code.GEOMETRY, path, message, "move or resize it, or change dx")
        return report(CheckStatus.INVALID)
    for warning in built.report.warnings:
        path, message = _locate(warning, paths)
        found.add(Code.STAIRCASE, path, message, "use a size that is a multiple of dx")

    _check_positions(scene, built, found)
    _check_signals(scene, plan, found)
    if not found.errors:
        for number, speaker in enumerate(scene.speakers):
            _check_driver(scene, plan, built, speaker, f"speakers[{number}]", found)
    return report(CheckStatus.INVALID if found.errors else CheckStatus.OK)


def build_scene_geometry(scene: Scene, dx: float) -> BuiltGeometry:
    """The grid, the solids and the membranes of a scene."""
    return build_geometry(
        scene.domain.size_m,
        dx,
        [item.shape for item in scene.objects],
        [speaker.membrane for speaker in scene.speakers],
        scene.domain.cpml_cells,
        cost.absorbing_sides(scene),
        {item.shape.id: item.absorption for item in scene.objects},
    )


# -- what the solvers can do -----------------------------------------------------------------------


def _choose_backend(scene: Scene, found: _Findings) -> Backend | None:
    """The backend that will run, or ``None`` with the reasons why none can."""

    def refuse(path: str, message: str, hint: str) -> None:
        found.add(Code.UNSUPPORTED, path, message, hint)

    opened = scene.domain.boundary is Boundary.OPEN
    velocity_mics = [i for i, mic in enumerate(scene.mics) if mic.quantity is Quantity.VELOCITY]
    numpy_only = None  # why C cannot
    if scene.scheme is Scheme.PRESSURE_ONLY:
        if scene.air_absorption:
            numpy_only = "the pressure-only scheme has no air absorption in C"
            use = 'set "air_absorption" to false, or "scheme" to "pressure-velocity" in a room'
            if opened:
                refuse("medium.air_absorption", "not available with open faces", use)
            if scene.speakers:
                refuse("medium.air_absorption", "not available with speakers", use)
    else:
        use = 'use the "pressure-only" scheme'
        if opened:
            refuse("domain.boundary", "pressure-velocity has no open boundary here", use)
        for i, item in enumerate(scene.objects):
            if item.absorption:
                refuse(f"objects[{i}].absorption", "pressure-velocity has rigid objects only", use)
        for i in velocity_mics:
            refuse(f"mics[{i}].quantity", "pressure-velocity records pressures only", use)

    if scene.backend is Backend.TORCH:
        refuse("backend", "torch cannot run scenes yet", 'use "auto"')
    if scene.backend is Backend.C and numpy_only:
        refuse("backend", numpy_only, 'use "auto" or "numpy"')
    has_compiler = scene.backend is not Backend.NUMPY and c_backend.is_available()
    if scene.backend is Backend.C and not has_compiler:
        refuse("backend", "no C compiler was found", 'install one, or use "numpy"')
    if found.errors:
        return None
    return Backend.C if has_compiler and not numpy_only else Backend.NUMPY


def _check_layer(scene: Scene, plan: cost.Plan, found: _Findings) -> bool:
    """The layer must fit twice in each direction, even one with no open face: the solver asks."""
    layer = scene.domain.cpml_cells
    smallest = min(plan.grid.shape)
    if 2 * layer < smallest:
        return True
    axis = "xyz"[plan.grid.shape.index(smallest)]
    found.add(
        Code.GRID,
        "domain.cpml_cells",
        f"two layers of {layer} cells do not fit in the {smallest} cells of the grid along {axis}",
        "use fewer cells, or a larger domain",
    )
    return False


# -- the limits ------------------------------------------------------------------------------------


def _caps(scene: Scene | None, limits: MachineLimits) -> dict[str, float]:
    """The caps of the file, lowered by those of the scene."""
    asked = scene.limits if scene else None
    memory = [limits.max_memory_gb, asked.max_memory_gb if asked else None]
    times = [limits.max_wall_time_s, asked.max_wall_time_s if asked else None]
    caps = {"max_wall_time_s": min(t for t in times if t is not None)}
    if any(m is not None for m in memory):
        caps["max_memory_gb"] = min(m for m in memory if m is not None)
    return caps


def memory_caps(scene: Scene, limits: MachineLimits, machine: MachineState) -> tuple[float, float]:
    """The bytes a run may take, and those it may take without touching the reserve.

    The reserve comes off the memory of the machine, not off the fraction: the rest of the fraction
    is free for it already, and would count twice.
    """
    left = machine.total - limits.os_headroom_gb * GB
    hard = min(
        _caps(scene, limits).get("max_memory_gb", math.inf) * GB,
        machine.total * limits.fraction,
        left,
    )
    return (
        hard - machine.in_flight,
        min(hard, left - limits.reserve_gb * GB) - machine.in_flight,
    )


def _forecast(needed: int, limits: MachineLimits, machine: MachineState) -> MemoryForecast:
    run, in_flight = needed / GB, machine.in_flight / GB
    if machine.available is None:
        return MemoryForecast(run, None, None, None, in_flight)
    now = machine.available / GB
    return MemoryForecast(run, now, now - run, now - run - limits.reserve_gb, in_flight)


def _refuse_memory(found: _Findings, needed: float, cap: float, at_least: bool = False) -> None:
    found.add(
        Code.MEMORY,
        "$",
        f"it needs {'at least ' if at_least else ''}{needed / GB:.3g} GB of memory, and "
        f"{max(cap, 0.0) / GB:.3g} GB are allowed",
        "lower f_max_hz (half of it takes 8 times less memory), the size or the duration",
    )


def _check_memory(
    needed: int,
    hard_cap: float,
    reserve_cap: float,
    limits: MachineLimits,
    forecast: MemoryForecast,
    found: _Findings,
) -> bool:
    if needed > hard_cap:
        _refuse_memory(found, needed, hard_cap)
        return False
    if needed > reserve_cap:
        enforce = limits.reserve_mode is ReserveMode.ENFORCE
        found.add(
            Code.MEMORY if enforce else Code.RESERVE,
            "$",
            f"it needs {needed / GB:.3g} GB, which takes from the {limits.reserve_gb:g} GB kept "
            "for a program that may load during the run, such as a local AI model: with both, the "
            "machine may swap or stop answering",
            "do not use that program during the run, or make the scene smaller",
        )
        if enforce:
            return False
    free = forecast.free_during_run_gb
    if free is not None and free < limits.os_headroom_gb:
        found.add(
            Code.AVAILABLE,
            "$",
            f"with {forecast.available_now_gb:.1f} GB free now, the run would leave {free:.1f} GB, "
            f"less than the {limits.os_headroom_gb:g} GB kept for the system",
            "close other programs before the run, which refuses to start otherwise",
        )
    return True


def _warn_time(scene: Scene, seconds: float, limits: MachineLimits, found: _Findings) -> None:
    allowed = _caps(scene, limits)["max_wall_time_s"]
    if seconds > allowed:
        found.add(
            Code.TIME,
            "run.duration_s",
            f"it may take about {seconds / 60:.0f} minutes, and is stopped after "
            f"{allowed / 60:.0f}; the estimate is rough",
            "shorten the duration, or lower f_max_hz",
        )


# -- physics ---------------------------------------------------------------------------------------


def _warn_physics(scene: Scene, dx: float, found: _Findings) -> None:
    points = scene.medium.sound_speed / (scene.grid.f_max_hz * dx)
    if points < _FEW_POINTS:
        found.add(
            Code.RESOLUTION,
            "grid",
            f"a wavelength at f_max_hz has {points:.1f} cells: the speed of sound is wrong there",
            "use 8 or more",
        )
    opened = scene.domain.boundary is Boundary.OPEN
    absorbing = [i for i, item in enumerate(scene.objects) if item.absorption]
    if not (opened or absorbing or scene.air_absorption or any(scene.domain.walls.values)):
        found.add(
            Code.NO_LOSS,
            "domain.wall_absorption",
            "nothing in this room absorbs sound, which will never decay",
            "give the walls an absorption, such as 0.05",
        )
    for i in absorbing:
        shape = scene.objects[i].shape
        if opened and isinstance(shape, Baffle) and shape.extent is None:
            found.add(
                Code.NO_EFFECT,
                f"objects[{i}].absorption",
                "it has no effect where the baffle crosses the open layer, which is rigid there",
                'nothing to do, or give the baffle an "extent_m"',
            )


def _check_signals(scene: Scene, plan: cost.Plan, found: _Findings) -> None:
    """The highest frequency of each waveform, and files of samples."""
    inputs = [(f"sources[{i}].input", s.input) for i, s in enumerate(scene.sources)]
    inputs += [(f"speakers[{i}].drive.input", s.drive.input) for i, s in enumerate(scene.speakers)]
    for path, signal in inputs:
        highest = 0.0
        if isinstance(signal, Sine):
            highest = signal.frequency_hz
        elif isinstance(signal, GaussianPulse):
            highest = signal.f_max_hz
        elif isinstance(signal, LogSweep):
            highest = max(signal.f_start_hz, signal.f_end_hz)
        elif isinstance(signal, Samples) and signal.file is not None:
            try:
                sample_input(signal, np.zeros(1))
            except ValueError as error:
                found.add(Code.SIGNAL, f"{path}.samples_file", str(error), "give another file")
        if highest > scene.grid.f_max_hz * (1.0 + 1e-9):
            found.add(
                Code.RESOLUTION,
                path,
                f"it goes up to {highest:g} Hz, above the f_max_hz of the grid, "
                f"{scene.grid.f_max_hz:g} Hz",
                "raise grid.f_max_hz, or lower this frequency",
            )


def _check_positions(scene: Scene, built: BuiltGeometry, found: _Findings) -> None:
    for part, items in (("sources", scene.sources), ("mics", scene.mics)):
        for i, item in enumerate(items):
            try:
                built.to_grid(item.position_m)
            except ValueError as error:
                found.add(
                    Code.POSITION, f"{part}[{i}].position_m", str(error), "move it into the air"
                )


def make_driver(speaker: Speaker, dt: float, steps: int) -> MembraneDriver:
    """The driver of a speaker, with its signal.

    Raises:
        LookupError: If it is not installed.
        ValueError: If it refuses its parameters.
    """
    drive = speaker.drive
    if drive.kind is DriveKind.VELOCITY:
        assert drive.input is not None
        return PrescribedVelocity(sample_input(drive.input, (np.arange(steps) + 0.5) * dt), dt)
    assert drive.driver is not None
    factory = find_driver(drive.driver)
    if factory is None:
        raise LookupError(drive.driver)
    voltage = None if drive.input is None else sample_input(drive.input, np.arange(steps) * dt)
    return factory(drive.params, dt, voltage)


def _check_driver(
    scene: Scene,
    plan: cost.Plan,
    built: BuiltGeometry,
    speaker: Speaker,
    path: str,
    found: _Findings,
) -> None:
    faces = built.membranes[speaker.id]
    params = f"{path}.drive.params"
    try:
        driver = make_driver(speaker, plan.dt, plan.steps)
        mass = float(driver.moving_mass)
        driver_dt = getattr(driver, "dt", None)
        nominal = getattr(driver, "area", None)
    except LookupError as error:
        if speaker.drive.driver is None or find_driver(speaker.drive.driver) is not None:
            _driver_failed(error, params, found)  # its own KeyError
            return
        found.add(
            Code.DRIVER,
            f"{path}.drive.driver",
            f'"{speaker.drive.driver}" is not installed',
            f"install its package, or use one of: {', '.join(installed_drivers())}",
        )
        return
    except SceneError as error:
        for issue in error.issues:
            place = params if issue.path == "$" else f"{params}.{issue.path}"
            found.add(Code.DRIVER, place, issue.message, issue.hint)
        return
    except Exception as error:  # another package's code, given whatever the scene holds
        _driver_failed(error, params, found)
        return

    if driver_dt is not None and not math.isclose(driver_dt, plan.dt, rel_tol=1e-9):
        found.add(
            Code.DRIVER,
            path,
            f"the driver was built for dt = {driver_dt:g} s, not {plan.dt:g} s",
            "this is a fault of the driver's package, not of the scene",
        )
    # The condition of AcousticFDTD.add_membrane: under it the coupling may be unstable.
    air_mass = scene.medium.density * plan.grid.dx * faces.area
    if not mass >= air_mass:
        found.add(
            Code.DRIVER,
            params,
            f"the moving mass, {mass:.3g} kg, is less than that of a layer of air of one cell on "
            f"the membrane, {air_mass:.3g} kg: the run may be unstable",
            "use a smaller dx, and check the unit of the mass",
        )
    if nominal is not None and abs(faces.area / nominal - 1.0) > _AREA_WARNING:
        found.add(
            Code.AREA,
            f"{path}.membrane",
            f"it moves {faces.area:.4g} m2 of air on the grid, and its driver has {nominal:.4g} m2",
            "change the size of the membrane, or lower dx",
        )


def _driver_failed(error: Exception, path: str, found: _Findings) -> None:
    text = str(error) if isinstance(error, ValueError) else f"{type(error).__name__}: {error}"
    found.add(Code.DRIVER, path, text, "see the documentation of the driver")


# -- places in the scene ---------------------------------------------------------------------------


def _paths(scene: Scene) -> dict[str, str]:
    """Where each id of the geometry is in the JSON."""
    paths = {item.shape.id: f"objects[{i}]" for i, item in enumerate(scene.objects)}
    paths |= {speaker.id: f"speakers[{i}].membrane" for i, speaker in enumerate(scene.speakers)}
    return paths


def _locate(problem: str, paths: Mapping[str, str]) -> Sequence[str]:
    """A message of the geometry starts with the id it is about. An id holds no colon."""
    name, _, message = problem.partition(": ")
    return (paths[name], message) if name in paths else ("domain", message or problem)
