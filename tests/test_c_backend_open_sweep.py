"""An open room is swept once per step, its absorbing layer with the rest, by threads of equal cost.

None of that may change a bit against ``ScalarFDTD``. These cases aim at what it could break: a
cell of the layer read before the faces next to it are written, parts of one plane or none, rows
longer than a block, the ranges where the layer damps nothing, and solids across its borders.
``test_c_backend_scalar_3d_cpml.py`` has the ordinary rooms.
"""

import dataclasses

import numpy as np
import pytest

from ac_fdtd.boundaries import WallAdmittances
from ac_fdtd.cpml import AbsorbingBoundary
from ac_fdtd.grid import Grid
from ac_fdtd.scalar import ScalarFDTD

c_backend = pytest.importorskip("ac_fdtd.c_backend")

pytestmark = pytest.mark.skipif(not c_backend.is_available(), reason="no C compiler available")

DX = 0.03
WALLS = WallAdmittances(x_min=0.1, x_max=0.7, y_min=0.0, y_max=1.0, z_min=0.5, z_max=0.9)
OPEN = AbsorbingBoundary.open_field(3, 1000.0)


def _run_both(shape, boundary, density=0.0, dtype=np.float64, threads=0):
    rigid = np.random.default_rng(1).random(shape) < density
    pair = [
        solver(
            Grid(DX, *shape),
            walls=WALLS,
            rigid_cells=rigid,
            absorbing_boundary=boundary,
            dtype=dtype,
        )
        for solver in (ScalarFDTD, c_backend.CScalarFDTD)
    ]
    pair[1].set_threads(threads)
    start = np.random.default_rng(3).standard_normal(shape)
    signal = np.random.default_rng(4).standard_normal(9)
    for solver in pair:
        solver.set_initial_pressure(start)
        # In the corner of the layer, which some masks make solid, and in the middle.
        for cell in ((0, 0, 0), tuple(n // 2 for n in shape)):
            solver.add_volume_source(tuple((c + 0.5) * DX for c in cell), signal)
        solver.run(7)  # shorter than the signals: a source left in a solid would show
    pair[1].set_threads(0)  # the pool is shared: back to the default
    np.testing.assert_array_equal(pair[1].p, pair[0].p)
    np.testing.assert_array_equal(pair[1].previous, pair[0].p_old)


@pytest.mark.parametrize("count", [1, 2, 3, 7, 16, 40])
@pytest.mark.parametrize("density", [0.0, 0.1])
def test_any_number_of_threads(count, density):
    """From one part to more parts than planes, some of them then empty."""
    _run_both((13, 11, 12), OPEN, density, threads=count)


@pytest.mark.parametrize("nz", [7, 255, 256, 257, 262, 520])
@pytest.mark.parametrize("density", [0.0, 0.01])
def test_rows_of_any_length(nz, density):
    _run_both((8, 9, nz), OPEN, density)


@pytest.mark.parametrize("face", OPEN.faces)
@pytest.mark.parametrize("others", [False, True])
def test_one_wall_open_or_closed(face, others):
    """One open wall, then one closed wall among open ones: every range the sweep can stop at."""
    faces = tuple(f for f in OPEN.faces if (f != face) == others)
    _run_both((9, 10, 11), dataclasses.replace(OPEN, faces=faces), 0.05)


@pytest.mark.parametrize("thickness", [1, 2, 5])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_layers_that_leave_one_cell_inside(thickness, dtype):
    """The thinnest interior there is, with a skin that has no stretching (kappa is 1 all over)."""
    shape = (2 * thickness + 1,) * 3
    _run_both(shape, AbsorbingBoundary.open_field(thickness, 1000.0), 0.1, dtype)
    _run_both(shape, AbsorbingBoundary.partial_skin(0.5, thickness), 0.1, dtype)


def test_a_layer_all_solid():
    _run_both((9, 9, 9), OPEN, 1.0)


@pytest.mark.parametrize("sides", [(True, True), (True, False), (False, True), (False, False)])
def test_the_plain_range_is_what_the_layers_leave(sides):
    """The range is found from the coefficients: it must not reach into a layer."""
    faces = tuple((2, side) for side in range(2) if sides[side])
    boundary = dataclasses.replace(OPEN, faces=faces)
    solver = c_backend.CScalarFDTD(Grid(DX, 9, 9, 20), absorbing_boundary=boundary)
    low, high = (3 if side else 0 for side in sides)
    assert solver._z_plain == ((low, 20 - high), (low, 21 - high))
