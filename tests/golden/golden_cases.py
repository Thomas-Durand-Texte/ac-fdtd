"""Small runs of the four NumPy references, and the digests of what they produced.

The references define what every compiled or GPU kernel must match, so a change to their numerics
has to be a decision and never a side effect. ``references.json`` pins their output bit for bit;
``test_golden.py`` compares. To record it again, after a change that *means* to move the numbers::

    uv run python tests/golden/golden_cases.py

Digests and not arrays: a mismatch only has to be seen here, the physics tests say what broke.

Exactness holds on one platform. The schemes only add and multiply, which IEEE 754 fixes, but the
CPML, layer and air coefficients go through ``exp`` and ``pow``, whose last bit belongs to the
machine's math library. So each array also stores its rms and peak, compared to round-off when the
platform is not the recorded one (CI).
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
from collections.abc import Callable
from pathlib import Path

import numpy as np

from ac_fdtd.air import AirAbsorption
from ac_fdtd.boundaries import AbsorbingLayer, WallAdmittances
from ac_fdtd.boundaries2d import AbsorbingLayer2D, WallAdmittances2D
from ac_fdtd.cpml import AbsorbingBoundary
from ac_fdtd.cpml2d import AbsorbingBoundary2D
from ac_fdtd.grid import Grid
from ac_fdtd.grid2d import Grid2D
from ac_fdtd.scalar import ScalarFDTD
from ac_fdtd.scalar2d import ScalarFDTD2D
from ac_fdtd.scheme import AcousticFDTD
from ac_fdtd.scheme2d import AcousticFDTD2D

REFERENCES = Path(__file__).with_name("references.json")

DX = 0.05
# A different count on each axis, so that two swapped axes cannot give the same digest.
GRIDS = {3: Grid(dx=DX, nx=14, ny=12, nz=11), 2: Grid2D(dx=DX, nx=19, ny=16)}
STEPS = 80
LAYER = 4  # cells: too thin to be quiet, enough to run every line of the layer code

Outputs = dict[str, np.ndarray]


def _at(*cell: int) -> tuple[float, ...]:
    """Centre of a cell, in metres."""
    return tuple((i + 0.5) * DX for i in cell)


def _signal(n: int, seed: int) -> np.ndarray:
    """Uniform noise: every frequency the grid carries, and no math library involved."""
    return np.random.default_rng(seed).random(n) - 0.5


def _solid(dim: int) -> np.ndarray:
    """A block in the interior, and one against the x_min wall."""
    mask = np.zeros(GRIDS[dim].shape, dtype=bool)
    mask[(slice(6, 9), slice(4, 7), slice(3, 6))[:dim]] = True
    mask[(slice(0, 2), slice(8, 10), slice(5, 8))[:dim]] = True
    return mask


def _run(solver, dim: int, prescribed: Callable | None = None) -> Outputs:
    """Drive a solver with a soft source and collect its receivers and its final state."""
    solver.add_volume_source(_at(4, 3, 7)[:dim], 100.0 * _signal(50, seed=1))
    for cell in ((0, 0, 0), (10, 8, 2), (4, 4, 7)):
        solver.add_pressure_receiver(_at(*cell)[:dim])
    if prescribed is not None:
        prescribed(solver, dim)
    solver.run(STEPS)
    out = {"recorded_pressure": solver.recorded_pressure, "p": solver.p}
    if hasattr(solver, "velocity"):
        out |= {f"velocity_{axis}": v for axis, v in enumerate(solver.velocity)}
    else:
        out["p_old"] = solver.p_old
    return out


def _drive_velocity(solver, dim: int) -> None:
    """An interior face released before the end, a wall face, and two sources on one cell."""
    solver.add_prescribed_source(_at(9, 5, 5)[:dim], _signal(40, 2), 5, "velocity", axis=0)
    solver.add_prescribed_source(_at(9, 5, 5)[:dim], _signal(40, 3), 0, "velocity", axis=dim - 1)
    solver.add_prescribed_source(_at(0, 4, 4)[:dim], _signal(30, 4), 0, "velocity", axis=0)


def _drive_pressure(solver, dim: int) -> None:
    solver.add_prescribed_source(_at(9, 5, 5)[:dim], _signal(40, 5), start=10)


WALLS = {
    3: WallAdmittances(x_min=0.0, x_max=0.7, y_min=0.2, y_max=0.0, z_min=0.5, z_max=0.9),
    2: WallAdmittances2D(x_min=0.0, x_max=0.7, y_min=0.2, y_max=0.9),
}
AIR_ISO = AirAbsorption(temperature=20.0, relative_humidity=50.0)


def _cases() -> dict[str, Callable[[], Outputs]]:
    cases: dict[str, Callable[[], Outputs]] = {}
    for dim, first_order, scalar, layer, boundary in (
        (3, AcousticFDTD, ScalarFDTD, AbsorbingLayer, AbsorbingBoundary),
        (2, AcousticFDTD2D, ScalarFDTD2D, AbsorbingLayer2D, AbsorbingBoundary2D),
    ):
        grid, walls, solid = GRIDS[dim], WALLS[dim], _solid(dim)
        absorbing = np.where(solid, 0.4, 0.0)
        cpml = boundary.open_field(LAYER, 1000.0)

        def add(name, cls, prescribed=None, _dim=dim, _grid=grid, **options):
            cases[name] = lambda: _run(cls(_grid, **options), _dim, prescribed)

        pv, sc = f"{first_order.__name__}-", f"{scalar.__name__}-"
        add(pv + "rigid", first_order)
        add(pv + "rigid-fp32", first_order, dtype=np.float32)
        add(pv + "walls", first_order, walls=walls)
        add(pv + "layer", first_order, absorbing_layer=layer(LAYER))
        add(pv + "walls-air", first_order, walls=walls, air_absorption=AIR_ISO)
        add(pv + "prescribed-velocity", first_order, _drive_velocity, walls=walls)
        add(pv + "prescribed-pressure", first_order, _drive_pressure)

        add(sc + "rigid", scalar)
        add(sc + "walls", scalar, walls=walls)
        add(sc + "walls-air", scalar, walls=walls, air_absorption=AIR_ISO)
        add(sc + "mask", scalar, walls=walls, rigid_cells=solid)
        add(sc + "mask-fp32", scalar, walls=walls, rigid_cells=solid, dtype=np.float32)
        add(
            sc + "absorbing-mask", scalar, walls=walls, rigid_cells=solid,
            obstacle_admittance=absorbing,
        )  # fmt: skip
        add(sc + "mask-cpml", scalar, rigid_cells=solid, absorbing_boundary=cpml)
        add(sc + "prescribed-pressure", scalar, _drive_pressure)

    # Its own case and not a line of the loop: the 2D peer takes prescribed velocities as well.
    cases["AcousticFDTD-mask"] = lambda: _run(
        AcousticFDTD(GRIDS[3], walls=WALLS[3], rigid_cells=_solid(3)), 3, _drive_velocity
    )
    # The features only the 2D references have today.
    grid, walls, solid = GRIDS[2], WALLS[2], _solid(2)
    cases["AcousticFDTD2D-mask"] = lambda: _run(
        AcousticFDTD2D(grid, walls=walls, rigid_cells=solid), 2, _drive_velocity
    )
    cases["ScalarFDTD2D-prescribed-velocity"] = lambda: _run(
        ScalarFDTD2D(grid, walls=walls, rigid_cells=solid), 2, _drive_velocity
    )
    return cases


CASES = _cases()


def this_platform() -> dict[str, str]:
    """What the last bit of a run may depend on."""
    return {
        "system": platform.system(),
        "machine": platform.machine(),
        "numpy": np.__version__,
    }


def summarise(array: np.ndarray) -> dict:
    """The digest covers the dtype, the shape and every byte, the sign of a zero included."""
    data = np.ascontiguousarray(array)
    digest = hashlib.sha256(f"{data.dtype.str} {data.shape} ".encode() + data.tobytes())
    values = data.astype(np.float64).ravel()
    return {
        "sha256": digest.hexdigest(),
        "rms": math.sqrt(math.fsum(values * values) / values.size),
        "peak": float(np.max(np.abs(values))),
    }


def record() -> dict:
    return {
        "platform": this_platform(),
        "cases": {
            name: {key: summarise(array) for key, array in run().items()}
            for name, run in CASES.items()
        },
    }


if __name__ == "__main__":
    REFERENCES.write_text(json.dumps(record(), indent=1) + "\n")
    print(f"{len(CASES)} cases written to {REFERENCES}")
