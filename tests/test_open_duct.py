"""A duct open at its ends may be narrower than its absorbing layers are deep.

Only the layers on the two walls of an axis share its cells: the fit is checked axis by axis.
"""

import numpy as np
import pytest

from ac_fdtd import c_backend
from ac_fdtd.cpml import AbsorbingBoundary
from ac_fdtd.cpml2d import AbsorbingBoundary2D
from ac_fdtd.grid import Grid
from ac_fdtd.grid2d import Grid2D
from ac_fdtd.scalar import ScalarFDTD
from ac_fdtd.scalar2d import ScalarFDTD2D

DX = 0.02
THICKNESS = 12
ENDS = ((0, 0), (0, 1))
CASES = {
    "2D": (ScalarFDTD2D, c_backend.CScalarFDTD2D, Grid2D, AbsorbingBoundary2D, (5,)),
    "3D": (ScalarFDTD, c_backend.CScalarFDTD, Grid, AbsorbingBoundary, (4, 5)),
}


@pytest.fixture(params=CASES)
def case(request):
    return CASES[request.param]


def _layer(boundary, faces):
    return boundary.open_field(THICKNESS, 1000.0, faces=faces)


def test_a_plane_pulse_leaves_a_narrow_duct_as_a_wide_one(case):
    """A plane wave does not know how wide the duct is, so nor does what the layer sends back."""
    reference, _, grid, boundary, section = case
    left = []
    for across in (section, tuple(25 for _ in section)):
        solver = reference(grid(DX, 100, *across), absorbing_boundary=_layer(boundary, ENDS))
        x = np.arange(100).reshape(-1, *[1] * len(across))
        solver.set_initial_pressure(np.exp(-(((x - 50) / 8.0) ** 2)) * np.ones(solver.grid.shape))
        solver.run(300)
        left.append(solver.p.reshape(100, -1)[:, 0])
    np.testing.assert_allclose(left[0], left[1], rtol=0, atol=1e-12)
    assert np.abs(left[0]).max() < 0.03  # of 1; the echo of a layer this thin


@pytest.mark.skipif(not c_backend.is_available(), reason="no C compiler available")
@pytest.mark.parametrize("faces", [ENDS, ENDS[:1], ENDS[1:]])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_the_compiled_kernels_agree_in_a_narrow_duct(case, faces, dtype):
    """Down to one cell between the layers, or beside the only one."""
    reference, compiled, grid, boundary, section = case
    cells = len(faces) * THICKNESS + 1
    pair = [
        solver(grid(DX, cells, *section), absorbing_boundary=_layer(boundary, faces), dtype=dtype)
        for solver in (reference, compiled)
    ]
    for solver in pair:
        solver.set_initial_pressure(np.random.default_rng(0).standard_normal(solver.grid.shape))
        solver.run(20)
    np.testing.assert_array_equal(pair[1].p, pair[0].p)


@pytest.mark.parametrize("faces", [ENDS, ENDS[:1]])
def test_a_layer_that_leaves_no_cell_inside_is_refused(case, faces):
    """Across the duct too, as soon as one of those walls is open."""
    reference, compiled, grid, boundary, section = case
    solvers = [reference, *([compiled] if c_backend.is_available() else [])]
    for solver in solvers:
        with pytest.raises(ValueError, match="no cell is left inside along x"):
            solver(
                grid(DX, len(faces) * THICKNESS, *section),
                absorbing_boundary=_layer(boundary, faces),
            )
        with pytest.raises(ValueError, match="no cell is left inside along y"):
            solver(grid(DX, 150, *section), absorbing_boundary=_layer(boundary, ((1, 0),)))
