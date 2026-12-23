"""The masks of the solids take one byte per face or cell, whatever the precision of the field.

In fp64 the face masks of the 3D scalar scheme would otherwise take 24 bytes per cell, against 16
for its two pressure levels. That the results are the same is what the golden outputs and the tests
of the compiled kernels check.
"""

import numpy as np
import pytest

from ac_fdtd import c_backend
from ac_fdtd.grid import Grid
from ac_fdtd.grid2d import Grid2D
from ac_fdtd.scalar import ScalarFDTD
from ac_fdtd.scalar2d import ScalarFDTD2D
from ac_fdtd.scheme import AcousticFDTD
from ac_fdtd.scheme2d import AcousticFDTD2D

COMPILED = {c_backend.CScalarFDTD, c_backend.CScalarFDTD2D, c_backend.CAcousticFDTD2D}


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize(
    "cls,grid,masks",
    [
        (AcousticFDTD, Grid(0.05, 9, 8, 7), ["_open"]),
        (ScalarFDTD, Grid(0.05, 9, 8, 7), ["_open"]),
        (c_backend.CScalarFDTD, Grid(0.05, 9, 8, 7), ["_open", "_p_keep"]),
        (AcousticFDTD2D, Grid2D(0.05, 9, 8), ["_vx_open", "_vy_open"]),
        (ScalarFDTD2D, Grid2D(0.05, 9, 8), ["_x_open", "_y_open"]),
        (c_backend.CAcousticFDTD2D, Grid2D(0.05, 9, 8), ["_vx_open", "_vy_open", "_p_keep"]),
        (c_backend.CScalarFDTD2D, Grid2D(0.05, 9, 8), ["_x_open", "_y_open", "_p_keep"]),
    ],
    ids=lambda value: getattr(value, "__name__", ""),
)
def test_one_byte_per_face(cls, grid, masks, dtype):
    if cls in COMPILED and not c_backend.is_available():
        pytest.skip("no C compiler")
    rigid = np.zeros(grid.shape, dtype=bool)
    rigid[3, 3] = True
    solver = cls(grid, rigid_cells=rigid, dtype=dtype)
    for name in masks:
        value = getattr(solver, name)
        for mask in value if isinstance(value, list) else [value]:
            assert mask.itemsize == 1 and mask.size > 1
            assert 0 < np.count_nonzero(mask == 0) < mask.size
    solver.run(2)
    assert solver.p.dtype == dtype
