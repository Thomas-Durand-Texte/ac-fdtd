"""What every solver does with what it is given: recordings of late receivers, copies, refusals."""

import math

import numpy as np
import pytest

from ac_fdtd import c_backend
from ac_fdtd.boundaries import AbsorbingLayer, WallAdmittances
from ac_fdtd.boundaries2d import AbsorbingLayer2D, WallAdmittances2D
from ac_fdtd.c_backend import CAcousticFDTD, CAcousticFDTD2D, CScalarFDTD, CScalarFDTD2D
from ac_fdtd.cpml import AbsorbingBoundary
from ac_fdtd.cpml2d import AbsorbingBoundary2D
from ac_fdtd.grid import Grid
from ac_fdtd.grid2d import Grid2D
from ac_fdtd.medium import Medium
from ac_fdtd.scalar import ScalarFDTD
from ac_fdtd.scalar2d import ScalarFDTD2D
from ac_fdtd.scheme import AcousticFDTD
from ac_fdtd.scheme2d import AcousticFDTD2D

DX = 0.1
G3, G2 = Grid(DX, 6, 7, 8), Grid2D(DX, 6, 7)
needs_c = pytest.mark.skipif(not c_backend.is_available(), reason="no C compiler")


def _torch_solver(grid, **options):
    backend = pytest.importorskip("ac_fdtd.torch_backend")
    return backend.TorchAcousticFDTD(
        grid, device="cpu", dtype=pytest.importorskip("torch").float64, **options
    )


SOLVERS_2D = [
    AcousticFDTD2D,
    ScalarFDTD2D,
    pytest.param(CAcousticFDTD2D, marks=needs_c),
    pytest.param(CScalarFDTD2D, marks=needs_c),
]
SOLVERS = [
    AcousticFDTD,
    ScalarFDTD,
    _torch_solver,
    pytest.param(CAcousticFDTD, marks=needs_c),
    pytest.param(CScalarFDTD, marks=needs_c),
    *SOLVERS_2D,
]
WITH_VELOCITY = [
    (ScalarFDTD, G3),
    (ScalarFDTD2D, G2),
    pytest.param(CScalarFDTD, G3, marks=needs_c),
]


def _make(solver, **options):
    grid = G2 if solver in (AcousticFDTD2D, ScalarFDTD2D, CAcousticFDTD2D, CScalarFDTD2D) else G3
    return solver(grid, **options)


def _at(solver, place=0.25):
    return (place,) * len(solver.grid.shape)


# -- receivers -------------------------------------------------------------------------------------


@pytest.mark.parametrize("solver", SOLVERS)
def test_a_receiver_added_during_the_run_has_its_own_recording(solver):
    whole, late = _make(solver), _make(solver)
    signal = np.sin(np.arange(12.0))
    for each in (whole, late):
        each.add_volume_source(_at(each), signal)
        assert each.add_pressure_receiver(_at(each)) == 0
    whole.add_pressure_receiver(_at(whole, 0.45))
    whole.run(9)
    table = whole.recorded_pressure
    assert table.shape == (2, 9)
    np.testing.assert_array_equal(whole.pressure_recording(1), table[1])

    late.run(4)
    assert late.add_pressure_receiver(_at(late, 0.45)) == 1
    assert late.pressure_recording(1).size == 0
    late.run(2)
    late.run(3)
    np.testing.assert_array_equal(late.pressure_recording(0), table[0])
    np.testing.assert_array_equal(late.pressure_recording(1), table[1, 4:])
    with pytest.raises(ValueError, match=r"pressure_recording\(channel\)"):
        _ = late.recorded_pressure
    for channel in (-1, 2):
        with pytest.raises(IndexError, match="no channel"):
            late.pressure_recording(channel)


@pytest.mark.parametrize(("solver", "grid"), WITH_VELOCITY)
def test_the_same_for_velocities(solver, grid):
    walls = (AbsorbingBoundary2D if grid is G2 else AbsorbingBoundary)(thickness=1)
    made = solver(grid, absorbing_boundary=walls)
    made.add_volume_source(_at(made), np.ones(9))
    made.add_velocity_receiver(_at(made, 0.35), 0)
    made.run(4)
    made.add_velocity_receiver(_at(made, 0.15), 1)  # a face of the layer: allowed later
    made.run(5)
    assert [made.velocity_recording(channel).size for channel in (0, 1)] == [9, 5]
    with pytest.raises(ValueError, match="velocity_recording"):
        _ = made.recorded_velocity
    with pytest.raises(ValueError, match="needs axis"):
        made.add_velocity_receiver(_at(made, 0.05), -1)


# -- what is given is copied, and checked ----------------------------------------------------------


@pytest.mark.parametrize("solver", SOLVERS)
def test_the_arrays_of_the_caller_can_be_used_again(solver):
    fields = []
    for spoil in (False, True):
        grid = _make(solver).grid
        signal, rigid = np.sin(1.0 + np.arange(20.0)), np.zeros(grid.shape, dtype=bool)
        rigid[(3,) * rigid.ndim] = True
        made = _make(solver, rigid_cells=rigid)
        made.add_volume_source(_at(made), signal)
        if hasattr(made, "add_prescribed_source"):
            made.add_prescribed_source(_at(made, 0.55), signal)
        if spoil:
            signal[:] = 7.0
            rigid[:] = True
        made.run(12)
        fields.append(np.array(made.p.tolist()))  # a tensor too
    assert fields[0].any()
    np.testing.assert_array_equal(fields[0], fields[1])


@pytest.mark.parametrize("solver", SOLVERS)
def test_signals_points_and_steps_that_make_no_sense(solver):
    made = _make(solver)
    here = _at(made)
    for signal in ([1.0, math.nan], [math.inf], [[1.0, 2.0]], 3.0):
        with pytest.raises(ValueError, match="signal"):
            made.add_volume_source(here, signal)
    for place in (-0.3, 5.0, math.nan, math.inf):
        for add in (lambda p: made.add_volume_source(p, [1.0]), made.add_pressure_receiver):
            with pytest.raises(ValueError, match="outside the grid"):
                add(_at(made, place))
    made.add_pressure_receiver(tuple(made.grid.lengths))  # on the far corner
    made.add_pressure_receiver(tuple(length + 0.5 * DX for length in made.grid.lengths))
    if hasattr(made, "add_prescribed_source"):
        with pytest.raises(ValueError, match="not finite"):
            made.add_prescribed_source(here, [math.nan])
        with pytest.raises(ValueError, match="non-negative"):
            made.add_prescribed_source(here, [1.0], start=-1)
        with pytest.raises(TypeError):
            made.add_prescribed_source(here, [1.0], start=1.5)


def test_numbers_that_make_no_sense():
    for dx in (0.0, -1.0, math.nan, math.inf):
        for make in (lambda: Grid(dx, 2, 2, 2), lambda: Grid2D(dx, 2, 2)):  # noqa: B023
            with pytest.raises(ValueError, match="dx"):
                make()
        with pytest.raises(ValueError, match="dx"):
            Grid.from_lengths((1.0, 1.0, 1.0), dx)
    for length in (0.0, -1.0, math.nan, math.inf):
        with pytest.raises(ValueError, match="lengths"):
            Grid.from_lengths((1.0, length, 1.0), 0.1)
        with pytest.raises(ValueError, match="lengths"):
            Grid2D.from_lengths((1.0, length), 0.1)
    for value in (math.nan, math.inf):
        for walls in (WallAdmittances, WallAdmittances2D):
            with pytest.raises(ValueError, match="finite"):
                walls(x_max=value)
        for speed, density in ((value, 1.2), (343.0, value)):
            with pytest.raises(ValueError, match="finite"):
                Medium(speed, density)
    with pytest.raises(ValueError, match="positive"):
        Medium(343.0, 0.0)


@pytest.mark.parametrize(
    "layer", [AbsorbingBoundary, AbsorbingBoundary2D, AbsorbingLayer, AbsorbingLayer2D]
)
def test_faces_that_do_not_exist(layer):
    """They were left out silently, and the wall was closed."""
    flat = layer in (AbsorbingBoundary2D, AbsorbingLayer2D)
    layer(faces=((0, 0), (1, 1)))
    for face in ((0, 2), (3, 0), (0, -1), "x_min", [0, 0], *([(2, 0)] if flat else [])):
        with pytest.raises(ValueError, match="pairs among"):
            layer(faces=((0, 0), face))
    with pytest.raises(ValueError, match="order"):
        layer(order=math.nan)


# -- a piston on the far wall ----------------------------------------------------------------------


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("solver", SOLVERS_2D)
def test_a_piston_on_the_far_wall_is_the_mirror_of_one_on_the_near_wall(solver, axis):
    """With an absorbing wall, an obstacle, a window that ends and a source beside it."""
    grid = Grid2D(DX, 12, 9)
    low, high = {0: ("x_min", "x_max"), 1: ("y_min", "y_max")}[axis]
    signal = np.sin(0.7 * np.arange(1.0, 15.0))
    rigid = np.zeros(grid.shape, dtype=bool)
    rigid[5:7, 3] = True

    def run(far: bool) -> np.ndarray:
        walls = WallAdmittances2D(**{high if far else low: 0.3, low if far else high: 0.1})
        mask = np.flip(rigid, axis) if far else rigid
        made = solver(grid, walls=walls, rigid_cells=mask)
        for cell in range(2, 5):
            place = [(cell + 0.5) * DX] * 2
            place[axis] = grid.lengths[axis] if far else 0.0
            made.add_prescribed_source(
                tuple(place), -signal if far else signal, start=2, kind="velocity", axis=axis
            )
        made.run(11)
        made.run(30)
        return np.flip(made.p, axis) if far else np.array(made.p)

    near, far = run(False), run(True)
    assert np.abs(near).max() > 1.0
    np.testing.assert_allclose(far, near, rtol=0, atol=1e-12 * np.abs(near).max())


@needs_c
def test_the_kernels_agree_with_the_reference_on_a_far_piston():
    fields = []
    for solver in (ScalarFDTD2D, CScalarFDTD2D, AcousticFDTD2D):
        rigid = np.zeros(G2.shape, dtype=bool)
        rigid[5, 2] = True  # one of the cells behind the piston is solid
        made = solver(G2, walls=WallAdmittances2D(x_max=0.2), rigid_cells=rigid)
        for y in range(7):
            place = (G2.lengths[0], (y + 0.5) * DX)
            made.add_prescribed_source(place, np.ones(8), kind="velocity", axis=0)
        made.run(25)
        fields.append(np.array(made.p))
    np.testing.assert_array_equal(fields[1], fields[0])
    np.testing.assert_allclose(fields[2], fields[0], rtol=0, atol=1e-11 * np.abs(fields[0]).max())


@needs_c
@pytest.mark.parametrize("axis", [0, 1])
def test_the_layer_damps_a_far_piston_once_it_is_released(axis):
    fields = []
    for solver in (AcousticFDTD2D, CAcousticFDTD2D):
        made = solver(G2, absorbing_layer=AbsorbingLayer2D(thickness=2))
        place = [0.35, 0.35]
        place[axis] = G2.lengths[axis]
        made.add_prescribed_source(tuple(place), np.ones(5), kind="velocity", axis=axis)
        made.run(15)
        fields.append(np.array(made.p))
    assert fields[0].any()
    np.testing.assert_allclose(fields[1], fields[0], rtol=0, atol=1e-12 * np.abs(fields[0]).max())


def test_a_piston_on_the_far_wall_beside_a_layer_is_refused():
    made = ScalarFDTD2D(G2, absorbing_boundary=AbsorbingBoundary2D(thickness=1, faces=((0, 1),)))
    with pytest.raises(ValueError, match="bordering the absorbing shell"):
        made.add_prescribed_source((G2.lengths[0], 0.35), [1.0], kind="velocity", axis=0)
