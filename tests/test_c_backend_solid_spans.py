"""The C kernels skip the masks where a row has only air, and handle each plane in one go.

Neither may change a bit. These cases aim at what that could break: rows longer than a block of the
exact loop, axes of one or two cells, spans that start or end at a wall, sources in solids, and
planes shared between threads. ``test_c_backend_scalar_3d_obstacles.py`` has the ordinary rooms.
"""

import numpy as np
import pytest

from ac_fdtd.boundaries import WallAdmittances
from ac_fdtd.cpml import AbsorbingBoundary
from ac_fdtd.grid import Grid
from ac_fdtd.scalar import ScalarFDTD
from ac_fdtd.scheme import AcousticFDTD

c_backend = pytest.importorskip("ac_fdtd.c_backend")

pytestmark = pytest.mark.skipif(not c_backend.is_available(), reason="no C compiler available")

DX = 0.03
WALLS = WallAdmittances(x_min=0.1, x_max=0.7, y_min=0.0, y_max=1.0, z_min=0.5, z_max=0.9)


def _mask(shape: tuple[int, int, int], density: float, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).random(shape) < density


def _run_both(shape, rigid, **kwargs):
    grid = Grid(DX, *shape)
    pair = (
        ScalarFDTD(grid, rigid_cells=rigid, **kwargs),
        c_backend.CScalarFDTD(grid, rigid_cells=rigid, **kwargs),
    )
    start = np.random.default_rng(3).standard_normal(shape)
    signal = np.random.default_rng(4).standard_normal(8)
    for solver in pair:
        solver.set_initial_pressure(start)
        # Two in the first cell, which some masks make solid, one elsewhere.
        for cell in ((0, 0, 0), (0, 0, 0), tuple(n // 2 for n in shape)):
            solver.add_volume_source(tuple((c + 0.5) * DX for c in cell), signal)
        solver.run(6)  # shorter than the signals: a source left in a solid would show
    np.testing.assert_array_equal(pair[1].p, pair[0].p)
    np.testing.assert_array_equal(pair[1].previous, pair[0].p_old)


@pytest.mark.parametrize("nz", [1, 2, 3, 255, 256, 257, 258, 513])
@pytest.mark.parametrize("density", [0.0, 0.01, 0.5])
def test_rows_of_any_length(nz, density):
    shape = (5, 6, nz)
    _run_both(shape, _mask(shape, density, nz), walls=WALLS)


@pytest.mark.parametrize("shape", [(1, 7, 9), (7, 1, 9), (2, 2, 9), (1, 1, 1), (2, 9, 2)])
@pytest.mark.parametrize("density", [0.0, 0.2, 1.0])
def test_thin_grids(shape, density):
    _run_both(shape, _mask(shape, density, 5), walls=WALLS)


@pytest.mark.parametrize("span", [(0, 1), (0, 4), (1, 2), (5, 6), (10, 11), (7, 11), (0, 11)])
def test_a_solid_anywhere_along_a_row(span):
    rigid = np.zeros((6, 7, 11), dtype=bool)
    rigid[2:4, 3, slice(*span)] = True
    _run_both(rigid.shape, rigid, walls=WALLS)
    _run_both(rigid.shape, rigid)  # rigid walls: no wall table


def test_absorbing_solids_and_an_open_layer():
    shape = (15, 16, 17)
    rigid = np.zeros(shape, dtype=bool)
    rigid[6:9, 6:10, 5:11] = True
    rigid[0:15, 12, :] = True  # a plate that crosses the layer
    layer = AbsorbingBoundary.open_field(4, 1000.0, ((0, 1), (2, 0)))
    _run_both(shape, rigid, walls=WALLS, obstacle_admittance=0.3 * rigid)
    _run_both(shape, rigid, walls=WALLS, absorbing_boundary=layer)


def test_more_threads_than_planes_and_uneven_shares():
    shape = (7, 9, 40)
    rigid = _mask(shape, 0.05, 6)
    results = []
    before = c_backend.CScalarFDTD(Grid(DX, *shape)).threads
    try:
        for count in (1, 3, 16):
            solver = c_backend.CScalarFDTD(Grid(DX, *shape), walls=WALLS, rigid_cells=rigid)
            solver.set_threads(count)
            solver.set_initial_pressure(np.random.default_rng(7).standard_normal(shape))
            solver.run(25)
            results.append(solver.p.copy())
    finally:
        solver.set_threads(before)
    for other in results[1:]:
        np.testing.assert_array_equal(other, results[0])


@pytest.mark.parametrize("density", [0.02, 0.4, 1.0])
def test_the_pressure_velocity_kernel(density):
    shape = (8, 9, 21)
    rigid = _mask(shape, density, 8)
    grid = Grid(DX, *shape)
    start = np.where(rigid, 0.0, np.random.default_rng(9).standard_normal(shape))
    pair = [
        AcousticFDTD(grid, walls=WALLS, rigid_cells=rigid),
        c_backend.CAcousticFDTD(grid, walls=WALLS, rigid_cells=rigid),
    ]
    for solver in pair:
        solver.p[...] = start
        solver.run(15)
    np.testing.assert_allclose(pair[1].p, pair[0].p, rtol=0, atol=1e-13)
    assert not pair[1].p[rigid].any()
    for axis in range(3):
        # Exactly 0 on the closed faces, not almost.
        np.testing.assert_array_equal(pair[1].velocity[axis] == 0.0, pair[0].velocity[axis] == 0.0)


def test_spans_hold_every_solid_and_every_closed_face():
    rigid = _mask((7, 8, 30), 0.03, 10)
    spans = c_backend._solid_spans(rigid)
    open_faces, _ = c_backend._solid_masks(rigid)
    closed = rigid.copy()
    for axis, faces in enumerate(open_faces):
        shut = np.moveaxis(faces == 0, axis, 0)
        view = np.moveaxis(closed, axis, 0)
        view[:-1] |= shut
        view[1:] |= shut
    for i, j in np.ndindex(7, 8):
        cells = np.flatnonzero(closed[i, j])
        expected = (cells[0], cells[-1] + 1) if cells.size else (0, 0)
        assert tuple(spans[i, j]) == expected
