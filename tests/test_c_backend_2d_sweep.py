"""The 2D kernels do a step in one sweep over the rows, on as many threads as it deserves.

None of that may change a bit against the NumPy references. These cases aim at what it could break:
a row finished before its neighbours have read it, the rows between two threads, rows longer than a
block, masks read only where the solids are, sources written after the solids were zeroed, and the
ranges where the layer damps nothing. The ordinary scenes are in ``test_c_backend_2d.py`` and
``test_c_backend_scalar_2d*.py``.
"""

import dataclasses

import numpy as np
import pytest

from ac_fdtd.air import AirAbsorption
from ac_fdtd.boundaries2d import AbsorbingLayer2D, WallAdmittances2D
from ac_fdtd.cpml2d import AbsorbingBoundary2D
from ac_fdtd.grid import Grid
from ac_fdtd.grid2d import Grid2D
from ac_fdtd.scalar2d import ScalarFDTD2D
from ac_fdtd.scheme2d import AcousticFDTD2D

c_backend = pytest.importorskip("ac_fdtd.c_backend")

pytestmark = pytest.mark.skipif(not c_backend.is_available(), reason="no C compiler available")

DX = 0.03
WALLS = WallAdmittances2D(x_min=0.1, x_max=0.7, y_min=0.0, y_max=1.0)
OPEN = AbsorbingBoundary2D.open_field(3, 1000.0)
#: Enough cells for ten threads on few rows, so that some of them have one row or two.
WIDE = (19, 20000)


def _point(cell):
    return tuple((c + 0.5) * DX for c in cell)


def _drive(solvers, shape, rigid, steps):
    """The same start, sources and probes for all: some in solids, in the layer, on a wall."""
    rng = np.random.default_rng(3)
    start = rng.standard_normal(shape)
    signals = rng.standard_normal((4, steps + 2))  # longer than the run: still on at the end
    middle = tuple(n // 2 for n in shape)
    solid = np.argwhere(rigid)
    for solver in solvers:
        solver.p[:] = start
        if hasattr(solver, "set_initial_pressure"):
            solver.set_initial_pressure(start)
        solver.add_volume_source(_point((0, 0)), signals[0])
        solver.add_volume_source(_point(middle), signals[1])
        solver.add_prescribed_source(_point((middle[0], 1)), signals[2], start=1)
        for cell in solid[:2]:
            solver.add_volume_source(_point(cell), signals[3])
            solver.add_prescribed_source(_point(cell), signals[0])
        solver.add_pressure_receiver(_point((shape[0] - 1, 1)))
        solver.run(steps)


def _scalar(shape, density=0.0, dtype=np.float64, threads=0, steps=7, **kwargs):
    rigid = np.random.default_rng(1).random(shape) < density
    reference, compiled = (
        solver(Grid2D(DX, *shape), rigid_cells=rigid, dtype=dtype, **kwargs)
        for solver in (ScalarFDTD2D, c_backend.CScalarFDTD2D)
    )
    compiled.set_threads(threads)
    _drive((reference, compiled), shape, rigid, steps)
    compiled.set_threads(0)  # the pool is shared: back to the default
    np.testing.assert_array_equal(compiled.p, reference.p)
    np.testing.assert_array_equal(compiled.previous, reference.p_old)
    np.testing.assert_array_equal(compiled.recorded_pressure, reference.recorded_pressure)


@pytest.mark.parametrize("threads", [1, 2, 3, 7, 40])
@pytest.mark.parametrize("boundary", [None, OPEN])
def test_any_number_of_threads(threads, boundary):
    _scalar(WIDE, 0.05, threads=threads, walls=WALLS, absorbing_boundary=boundary)


@pytest.mark.parametrize("ny", [7, 255, 256, 257, 262, 520])
@pytest.mark.parametrize("density", [0.0, 0.01])
@pytest.mark.parametrize("boundary", [None, OPEN])
def test_rows_of_any_length(ny, density, boundary):
    _scalar((9, ny), density, walls=WALLS, absorbing_boundary=boundary)


@pytest.mark.parametrize("shape", [(1, 9), (9, 1), (2, 2), (1, 1), (2, 300)])
def test_planes_with_no_interior(shape):
    """Every cell is on a wall, often on two opposite ones."""
    rigid = np.zeros(shape, dtype=bool)
    grid = Grid2D(DX, *shape)
    pair = [solver(grid, walls=WALLS) for solver in (ScalarFDTD2D, c_backend.CScalarFDTD2D)]
    for solver in pair:
        solver.set_initial_pressure(np.random.default_rng(3).standard_normal(rigid.shape))
        solver.run(6)
    np.testing.assert_array_equal(pair[1].p, pair[0].p)


@pytest.mark.parametrize("face", OPEN.faces)
@pytest.mark.parametrize("others", [False, True])
def test_one_wall_open_or_closed(face, others):
    """One open wall, then one closed wall among open ones: every range the sweep can stop at."""
    faces = tuple(f for f in OPEN.faces if (f != face) == others)
    boundary = dataclasses.replace(OPEN, faces=faces)
    _scalar((11, 12), 0.05, walls=WALLS, absorbing_boundary=boundary)


@pytest.mark.parametrize("thickness", [1, 2, 5])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_layers_that_leave_one_cell_inside(thickness, dtype):
    shape = (2 * thickness + 1,) * 2
    boundary = AbsorbingBoundary2D.open_field(thickness, 1000.0)
    _scalar(shape, 0.1, dtype, absorbing_boundary=boundary)


def _pair_of_velocity_schemes(shape, density=0.0, threads=0, piston=True, **kwargs):
    rigid = np.random.default_rng(1).random(shape) < density
    reference, compiled = (
        solver(Grid2D(DX, *shape), rigid_cells=rigid, walls=WALLS, **kwargs)
        for solver in (AcousticFDTD2D, c_backend.CAcousticFDTD2D)
    )
    compiled.set_threads(threads)
    rng = np.random.default_rng(5)
    if piston:
        # Driven faces in no order of rows, two on the same face: the last one added wins.
        for row in (6, 2, 6, 0, shape[0] - 1):
            for axis in (1, 0):
                signal = rng.standard_normal(5)
                for solver in (reference, compiled):
                    solver.add_prescribed_source(_point((row, 3)), signal, 1, "velocity", axis)
    _drive((reference, compiled), shape, rigid, 7)
    compiled.set_threads(0)
    return reference, compiled


@pytest.mark.parametrize("threads", [1, 2, 3, 7, 40])
def test_velocity_scheme_on_any_number_of_threads(threads):
    reference, compiled = _pair_of_velocity_schemes(WIDE, 0.05, threads)
    np.testing.assert_array_equal(compiled.p, reference.p)
    for axis in range(2):
        np.testing.assert_array_equal(compiled.velocity[axis], reference.velocity[axis])


@pytest.mark.parametrize("ny", [7, 256, 257, 520])
@pytest.mark.parametrize("density", [0.0, 0.01])
@pytest.mark.parametrize("extra", ["layer", "air", "both"])
def test_velocity_scheme_with_a_layer_or_air(ny, density, extra):
    """To round-off: the reference damps and relaxes in another order of operations."""
    kwargs = {}
    if extra != "air":
        kwargs["absorbing_layer"] = AbsorbingLayer2D(thickness=3)
    if extra != "layer":
        kwargs["air_absorption"] = AirAbsorption()
    reference, compiled = _pair_of_velocity_schemes((9, ny), density, **kwargs)
    np.testing.assert_allclose(compiled.p, reference.p, rtol=0, atol=1e-12 * abs(reference.p).max())


def test_a_prescribed_source_ends_with_its_own_signal():
    """Not with the longest of them: it was held at 0 until then."""
    grid = Grid2D(DX, 20, 20)
    pair = [solver(grid) for solver in (AcousticFDTD2D, c_backend.CAcousticFDTD2D)]
    for solver in pair:
        solver.add_prescribed_source(_point((6, 6)), np.ones(5), kind="velocity", axis=0)
        solver.add_prescribed_source(_point((9, 13)), np.ones(3))
        solver.add_prescribed_source(_point((13, 13)), np.ones(11))
        solver.run(15)
    np.testing.assert_array_equal(pair[1].p, pair[0].p)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("shape", [(3, 4, 5), (64, 64, 64), (100, 100, 100)])
def test_the_two_levels_are_at_different_places_in_a_page(shape, dtype):
    """At the same place, writing one holds back the reading of the other."""
    planes = [c_backend.CScalarFDTD2D(Grid2D(DX, *shape[:2]), dtype=dtype)]
    for solver in [*planes, c_backend.CScalarFDTD(Grid(DX, *shape), dtype=dtype)]:
        new, old = (level.ctypes.data for level in (solver.p, solver.previous))
        assert (old - new) % 16384 == 2048
        assert not np.shares_memory(solver.p, solver.previous)
