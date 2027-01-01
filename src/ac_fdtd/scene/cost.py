"""The size and the cost of a run, from numbers only.

Nothing here allocates anything that grows with the scene: a scene of 10^12 cells is priced, and
then refused, in the time of a small one.

The memory is an upper estimate of the peak. It counts the arrays the solvers really hold, plus the
temporaries of the NumPy ones, measured on a small grid; ``tests/test_scene_check.py`` compares it
with real runs of each kind. The time is an order of magnitude.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from .. import geometry
from ..geometry import Baffle, Box, Cylinder, lattice_dx
from ..grid import Grid, max_stable_time_step
from .schema import Backend, Boundary, Dtype, Quantity, Scene, Scheme

__all__ = ["Plan", "absorbing_sides", "choose_dx", "memory_bytes", "plan_run", "run_time"]

#: Beyond this number of cells across, a thickness that is not whole is wrong by less than a
#: thousandth, and seeking a dx that divides it would take long.
_MANY_CELLS = 1000

#: Sizes above this are not told apart. It keeps the arithmetic finite, and nothing fits anyway.
_HUGE = 10**15

_ITEM_BYTES = {Dtype.FLOAT64: 8, Dtype.FLOAT32: 4}

#: Python, NumPy and SciPy once loaded, with a margin for all that does not grow with the grid.
_OVERHEAD_BYTES = 150 * 2**20

#: The system counts more than the arrays in use: it takes freed memory back late, and a run checks
#: its scene first. 10 % more at most in three runs of 7 million cells (macOS), rounded up.
_MARGIN = 1.15

# Arrays of the size of the grid at the peak of a step, in the working precision, by what the run
# has: nothing more, an absorbing layer, or air absorption. The NumPy schemes allocate as they go.
_FIELDS: dict[tuple[Scheme, Backend], tuple[float, float, float]] = {
    (Scheme.PRESSURE_ONLY, Backend.NUMPY): (5.1, 19.3, 12.1),
    (Scheme.PRESSURE_ONLY, Backend.C): (2.0, 2.0, math.nan),  # the C layer is counted apart
    (Scheme.PRESSURE_VELOCITY, Backend.NUMPY): (8.1, math.nan, 12.1),
    (Scheme.PRESSURE_VELOCITY, Backend.C): (4.1, math.nan, 6.1),
}

# The same when the walls are set up: no layer yet, and no temporary of a step.
_FIRST_FIELDS = {
    (Scheme.PRESSURE_ONLY, Backend.NUMPY): 2.0,
    (Scheme.PRESSURE_ONLY, Backend.C): 2.0,
    (Scheme.PRESSURE_VELOCITY, Backend.NUMPY): 6.1,
    (Scheme.PRESSURE_VELOCITY, Backend.C): 4.1,
}

# Bytes per step kept by each kind of record: Python numbers and lists for a membrane and for the
# NumPy schemes, an array and its copies for C.
_MIC_BYTES = {Backend.NUMPY: 64, Backend.C: 40}
_MEMBRANE_BYTES = 512
# Per cell against a surface that absorbs: while the table of these cells is made, then for good.
_WALL_MAKING_BYTES = 110
_WALL_BYTES = 40
_SIGNAL_BYTES = 32

#: Billions of cells per second with solids in the grid: 10^6 cells in fp64, once, on one machine
#: (Apple M2 Ultra). A small grid is slower, a large one or one without solids faster.
_SPEED = {
    (Scheme.PRESSURE_ONLY, Backend.NUMPY): 0.12,
    (Scheme.PRESSURE_ONLY, Backend.C): 3.0,
    (Scheme.PRESSURE_VELOCITY, Backend.NUMPY): 0.11,
    (Scheme.PRESSURE_VELOCITY, Backend.C): 0.74,
}
#: An open layer makes a run that many times slower. NumPy works on the whole grid; C only
#: on the cells of the layer, but a small grid has many of these.
_LAYER_SLOWDOWN = {Backend.NUMPY: 5.0, Backend.C: 1.5}
#: What a step takes however small the grid: NumPy calls, or waking and joining the threads of C.
#: It is nearly all the time of a small grid: in runs of 50,000 steps and 8,000 cells, a step of
#: the pressure-only C took 140 to 220 us, for 3 us of cells. The others are rougher.
_STEP_SECONDS = {
    (Scheme.PRESSURE_ONLY, Backend.NUMPY): 100e-6,
    (Scheme.PRESSURE_ONLY, Backend.C): 150e-6,
    (Scheme.PRESSURE_VELOCITY, Backend.NUMPY): 100e-6,
    (Scheme.PRESSURE_VELOCITY, Backend.C): 300e-6,
}
#: A driver in Python and its coupling, for each membrane and step.
_MEMBRANE_SECONDS = 100e-6


@dataclass(frozen=True)
class Plan:
    """What would be run."""

    grid: Grid
    dt: float
    steps: int
    backend: Backend
    build_bytes: int


def absorbing_sides(scene: Scene) -> tuple[tuple[int, int], ...]:
    """The open faces as the solvers name them: ``(axis, 0 or 1)``."""
    return tuple((side.axis, int(side.sign > 0)) for side in scene.domain.open_faces)


def coarsest_dx(scene: Scene) -> float:
    grid = scene.grid
    if grid.dx_m is not None:
        return grid.dx_m
    return scene.medium.sound_speed / (grid.points_per_wavelength * grid.f_max_hz)


def choose_dx(scene: Scene) -> float:
    """The ``dx`` asked, or the largest that resolves ``f_max_hz`` with whole cells in the walls.

    Raises:
        ValueError: If no ``dx`` suits all the thicknesses.
    """
    dx = coarsest_dx(scene)
    if scene.grid.dx_m is not None:
        return dx
    thicknesses = set()
    for item in scene.objects:
        shape = item.shape
        if isinstance(shape, Box) or isinstance(shape, Cylinder) and shape.wall is not None:
            thicknesses.add(shape.wall)
        elif isinstance(shape, Baffle):
            thicknesses.add(shape.span[1] - shape.span[0])
    if not thicknesses or min(thicknesses) > _MANY_CELLS * dx:
        return dx
    return lattice_dx(
        scene.grid.f_max_hz,
        sorted(thicknesses),
        scene.medium.sound_speed,
        scene.grid.points_per_wavelength,
    )


def fewest_bytes(scene: Scene) -> float:
    """Two arrays on the coarsest grid possible: less than any run of this scene."""
    dx = coarsest_dx(scene)
    cells = math.prod(max(1.0, min(length / dx, _HUGE) - 0.5) for length in scene.domain.size_m)
    return 2.0 * cells * _ITEM_BYTES[scene.dtype]


def plan_run(scene: Scene, dx: float, backend: Backend) -> Plan:
    """The grid, the steps and what building the geometry needs."""
    grid, build_bytes = geometry.build_size(
        scene.domain.size_m,
        dx,
        [item.shape for item in scene.objects],
        len(scene.speakers),
        scene.domain.cpml_cells,
        absorbing_sides(scene),
        any(item.absorption for item in scene.objects),
    )
    dt = max_stable_time_step(dx, scene.medium.sound_speed)
    # Less a billionth, so that a duration of a whole number of steps gets no extra one.
    steps = max(1, math.ceil(min(scene.duration_s / dt, _HUGE) * (1.0 - 1e-9)))
    return Plan(grid, dt, steps, backend, build_bytes)


def _surface(lengths: Sequence[float]) -> float:
    a, b, c = lengths
    return 2.0 * (a * b + b * c + c * a)


def memory_bytes(scene: Scene, plan: Plan) -> int:
    """The peak the system will count, in bytes."""
    return int(_MARGIN * arrays_bytes(scene, plan) + _OVERHEAD_BYTES)


def arrays_bytes(scene: Scene, plan: Plan) -> int:
    """The peak of all the arrays. The geometry comes first, then the solver, then its steps."""
    cells, item = plan.grid.n_cells, _ITEM_BYTES[scene.dtype]
    opened = scene.domain.boundary is Boundary.OPEN
    kind = 1 if opened else 2 if scene.air_absorption else 0
    fields = _FIELDS[scene.scheme, plan.backend][kind] * cells * item
    if opened and plan.backend is Backend.C:
        # Velocities and memories, 9 arrays over the layer. Those on faces have one more plane.
        thickness, shape = scene.domain.cpml_cells, plan.grid.shape
        sides = absorbing_sides(scene)
        inner = math.prod(
            n - thickness * (((axis, 0) in sides) + ((axis, 1) in sides))
            for axis, n in enumerate(shape)
        )
        fields += (9.1 + 2.0 / thickness + 4.0 / min(shape)) * (cells - inner) * item
    elif opened:
        fields += 5 * cells  # masks of the layer

    # Always the mask of the solids. With some, those of the faces and one temporary, a byte each.
    solids = (6 if scene.objects else 1) * cells
    walls = _surface(plan.grid.shape) if any(scene.domain.walls.values) else 0
    absorbing = [entry.shape for entry in scene.objects if entry.absorption]
    for shape in absorbing:
        lengths = [
            min((hi - lo) / plan.grid.dx, n)
            for (lo, hi), n in zip(shape.spans(), plan.grid.shape, strict=True)
        ]
        walls += 1.5 * _surface(lengths)  # a staircase has up to that much more than its shape
    admittance = 8 * cells if absorbing else 0
    kept = solids + admittance

    # Two moments compete. While the solver is made, it has fewer fields, but it sorts the wall
    # cells, and folds the absorption of the objects into them with three arrays in fp64 and two
    # masks. While it runs, it has all its fields and the finished tables.
    making = (_FIRST_FIELDS[scene.scheme, plan.backend] + 3 * scene.air_absorption) * cells * item
    making += kept + _WALL_MAKING_BYTES * walls + (26 * cells if absorbing else 0)
    running = fields + kept + _WALL_BYTES * walls

    velocities = sum(mic.quantity is Quantity.VELOCITY for mic in scene.mics)
    records = plan.steps * (
        _MIC_BYTES[plan.backend] * (len(scene.mics) + velocities)
        + _MEMBRANE_BYTES * len(scene.speakers)
        + _SIGNAL_BYTES * (len(scene.sources) + len(scene.speakers) + 1)
    )
    return int(max(making, running, plan.build_bytes) + records)


def run_time(scene: Scene, plan: Plan) -> float:
    """Seconds, to a factor of a few."""
    solver = scene.scheme, plan.backend
    step = _STEP_SECONDS[solver] + plan.grid.n_cells / (1e9 * _SPEED[solver])
    if scene.domain.boundary is Boundary.OPEN:
        step *= _LAYER_SLOWDOWN[plan.backend]
    return plan.steps * (step + _MEMBRANE_SECONDS * len(scene.speakers))
