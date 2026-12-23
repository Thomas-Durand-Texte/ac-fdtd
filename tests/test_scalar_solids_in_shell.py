"""Solid cells inside the CPML shell are rigid, and so are their faces for a velocity receiver.

Both were wrong in the pressure-only schemes: the p = 0 stored in a solid cell was read as a
pressure, which made a soft surface of the solid in the shell, and a velocity out of nothing.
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
from ac_fdtd.scheme import AcousticFDTD
from ac_fdtd.scheme2d import AcousticFDTD2D

DX = 0.05
LAYER = 4
SIZES = {3: (17, 15, 14), 2: (31, 28)}
SCALAR = {3: ScalarFDTD, 2: ScalarFDTD2D}
FIRST_ORDER = {3: AcousticFDTD, 2: AcousticFDTD2D}
BOUNDARY = {3: AbsorbingBoundary, 2: AbsorbingBoundary2D}

needs_compiler = pytest.mark.skipif(not c_backend.is_available(), reason="no C compiler")


def _grid(shape):
    names = ("nx", "ny", "nz")[: len(shape)]
    return (Grid if len(shape) == 3 else Grid2D)(dx=DX, **dict(zip(names, shape, strict=True)))


def _cell(index) -> tuple[float, ...]:
    return tuple((i + 0.5) * DX for i in index)


def _signal(n: int = 40) -> np.ndarray:
    return np.random.default_rng(0).standard_normal(n)


def _scattered(shape) -> np.ndarray:
    """One cell in ten is solid, in the shell, at its corners and outside: every face index counts,
    since a face taken for another one is then wrong somewhere."""
    return np.random.default_rng(4).random(shape) < 0.1


@pytest.mark.parametrize("dim,axis", [(3, 0), (3, 1), (3, 2), (2, 0), (2, 1)])
def test_a_baffle_across_an_open_field_is_an_image_source(dim, axis):
    """A rigid plane through the whole domain, the shell included, mirrors the field: the same as no
    plane and a second source behind it. Exact, however thin the layer, because the open field is
    symmetric about that plane."""
    shape = list(SIZES[dim])
    half = shape[axis] // 2 + 1
    shape[axis] = 2 * half
    source = [n // 2 for n in shape]
    source[axis] = half + 2
    image = list(source)
    image[axis] = half - 3
    front = tuple(slice(half, None) if a == axis else slice(None) for a in range(dim))

    boundary = BOUNDARY[dim].open_field(LAYER, 1000.0)
    baffle = np.zeros(shape, dtype=bool)
    baffle[tuple(half - 1 if a == axis else slice(None) for a in range(dim))] = True
    with_baffle = SCALAR[dim](_grid(shape), rigid_cells=baffle, absorbing_boundary=boundary)
    with_image = SCALAR[dim](_grid(shape), absorbing_boundary=boundary)
    with_baffle.add_volume_source(_cell(source), _signal())
    with_image.add_volume_source(_cell(source), _signal())
    with_image.add_volume_source(_cell(image), _signal())
    peak = worst = 0.0
    for _ in range(100):
        with_baffle.step()
        with_image.step()
        peak = max(peak, np.max(np.abs(with_image.p)))
        worst = max(worst, np.max(np.abs(with_baffle.p[front] - with_image.p[front])))
    assert worst < 1e-12 * peak


@pytest.mark.parametrize("dim", [3, 2])
def test_scattered_solids_in_an_open_field(dim):
    """A uniform pressure pushes on rigid solids and moves nothing; noise never grows."""
    shape = SIZES[dim]
    rigid = _scattered(shape)
    noise = np.random.default_rng(1).standard_normal(shape)
    for field, steps in ((np.ones(shape), 50), (noise, 1500)):
        solver = SCALAR[dim](
            _grid(shape),
            rigid_cells=rigid,
            absorbing_boundary=BOUNDARY[dim].open_field(LAYER, 1000.0),
        )
        start = np.where(rigid, 0.0, field)
        solver.set_initial_pressure(start)
        solver.run(steps)
        if field is noise:
            # Not zero: a cell with solids on all its sides keeps its pressure for ever.
            assert np.max(np.abs(solver.p)) < np.max(np.abs(start))
        else:
            np.testing.assert_array_equal(solver.p, start)


@pytest.mark.parametrize("dim", [3, 2])
def test_a_velocity_receiver_on_a_solid_reads_zero(dim):
    """As the stored velocity of the first-order scheme does, on every side of a lone solid cell;
    one cell further it reads the air."""
    shape = SIZES[dim]
    solid = tuple(n // 2 for n in shape)
    rigid = np.zeros(shape, dtype=bool)
    rigid[solid] = True
    scalar, first_order = (
        cls(_grid(shape), rigid_cells=rigid) for cls in (SCALAR[dim], FIRST_ORDER[dim])
    )
    probes = []
    for axis in range(dim):
        for offset in (0, 1, 2):  # its lower face, its upper face, and the next one
            index = list(solid)
            index[axis] += offset
            probes.append((_cell(index), axis))
    for solver in (scalar, first_order):
        solver.add_volume_source(_cell([2, 3, 4][:dim]), _signal())
    for probe in probes:
        scalar.add_velocity_receiver(*probe)
    expected = []
    for _ in range(100):
        expected.append([first_order.probe_velocity(*probe) for probe in probes])
        scalar.step()
        first_order.step()
    expected, got = np.array(expected).T, scalar.recorded_velocity
    for number in range(len(probes)):
        on_the_solid = number % 3 != 2
        assert np.all(got[number] == 0.0) == on_the_solid
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-11 * np.max(np.abs(expected)))


@needs_compiler
@pytest.mark.parametrize("dim", [3, 2])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_the_compiled_kernels_match(dim, dtype):
    """To the bit in double precision, with solids all over the shell."""
    shape = SIZES[dim]
    rigid = _scattered(shape)
    source = tuple(n // 2 for n in shape)
    rigid[source] = False
    compiled = {3: c_backend.CScalarFDTD, 2: c_backend.CScalarFDTD2D}[dim]
    solvers = []
    for cls in (SCALAR[dim], compiled):
        solver = cls(
            _grid(shape),
            dtype=dtype,
            rigid_cells=rigid,
            absorbing_boundary=BOUNDARY[dim].open_field(LAYER, 1000.0),
        )
        solver.add_volume_source(_cell(source), _signal())
        solver.run(120)
        solvers.append(solver)
    reference, kernel = (solver.p for solver in solvers)
    if dtype == np.float64:
        np.testing.assert_array_equal(kernel, reference)
    else:
        assert np.max(np.abs(kernel - reference)) < 1e-4 * np.max(np.abs(reference))
