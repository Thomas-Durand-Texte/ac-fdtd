"""Absorbing masked surfaces in the compiled pressure-only 3D kernel must be the reference's.

T009 with one more axis. The reference is ``ScalarFDTD(..., rigid_cells=solid,
obstacle_admittance=xi)`` (``tests/test_scalar_absorbing_mask.py``): each fluid cell behind an
absorbing solid face gains the outer walls' three-level term, with
``a = (c dt / 2 dx) * (sum of xi over its absorbing solid neighbours + its outer-wall xi)``. In fp64
the compiled kernel must reproduce both stored levels with ``assert_array_equal``; any change in how
``a`` is rounded or applied shows up as a last-bit difference: a kernel bug, never a tolerance.
"""

import numpy as np
import pytest

from ac_fdtd.boundaries import WallAdmittances
from ac_fdtd.cpml import AbsorbingBoundary
from ac_fdtd.grid import Grid
from ac_fdtd.scalar import ScalarFDTD

c_backend = pytest.importorskip("ac_fdtd.c_backend")

pytestmark = pytest.mark.skipif(not c_backend.is_available(), reason="no C compiler available")

DX = 0.05
GRID = Grid(dx=DX, nx=19, ny=15, nz=13)  # three counts, so a swapped axis cannot pass
WALLS = WallAdmittances(x_min=0.4, y_min=0.2, y_max=1.0, z_max=0.3)


def _ricker(n: int, centre: float = 30.0, width: float = 8.0) -> np.ndarray:
    t = (np.arange(n) - centre) / width
    return (1.0 - 0.5 * t**2) * np.exp(-(t**2) / 2.0)


def _cell(i: int, j: int, k: int) -> tuple[float, float, float]:
    return ((i + 0.5) * DX, (j + 0.5) * DX, (k + 0.5) * DX)


def _obstacles() -> tuple[np.ndarray, np.ndarray]:
    """Every case of the reference's tests: a fluid notch with five absorbing faces of different xi
    and one rigid face; a thick absorbing block (solid-solid faces must not count); absorbing solids
    whose fluid neighbours sit on outer walls (the x_min face and next to the (0, 0, 0) corner);
    a rigid-only block."""
    solid = np.zeros(GRID.shape, dtype=bool)
    xi = np.zeros(GRID.shape)
    notch = {
        (6, 5, 5): 0.3,
        (8, 5, 5): 1.5,
        (7, 4, 5): 2.0,
        (7, 6, 5): 0.4,
        (7, 5, 4): 0.8,
        (7, 5, 6): 0.0,
    }
    for cell, value in notch.items():
        solid[cell] = True
        xi[cell] = value  # fluid cell (7, 5, 5) is the notch
    solid[12:16, 8:12, 3:7] = True
    xi[12:16, 8:12, 3:7] = 0.9
    solid[1, 3, 9] = True
    xi[1, 3, 9] = 0.7  # its neighbour (0, 3, 9) is on the x_min wall
    solid[1, 1, 1] = True
    xi[1, 1, 1] = 1.2  # neighbours (0, 1, 1), (1, 0, 1), (1, 1, 0) are wall cells
    solid[3:5, 11:13, 8:10] = True  # rigid: xi stays 0
    return solid, xi


def _field(solid: np.ndarray, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal(GRID.shape) * ~solid


def _assert_identical(compiled, reference) -> None:
    np.testing.assert_array_equal(compiled.p, reference.p)
    np.testing.assert_array_equal(compiled.previous, reference.p_old)


# -- fp64: bit-identical to the reference ------------------------------------------------------
@pytest.mark.parametrize("walls", [None, WALLS], ids=["rigid-walls", "impedance-walls"])
def test_mixed_mask_from_a_random_start_is_bit_identical(walls):
    solid, xi = _obstacles()
    field = _field(solid, 0)
    kwargs = dict(walls=walls, rigid_cells=solid, obstacle_admittance=xi)
    reference = ScalarFDTD(GRID, **kwargs)
    compiled = c_backend.CScalarFDTD(GRID, **kwargs)
    reference.set_initial_pressure(field)
    compiled.set_initial_pressure(field)
    reference.run(150)
    compiled.run(150)
    _assert_identical(compiled, reference)
    assert np.all(compiled.p[solid] == 0.0)


@pytest.mark.parametrize("value", [0.25, 1.0, 1e3])
def test_absorbing_only_mask_driven_with_receivers_is_bit_identical(value):
    """Every solid absorbs (including a very stiff-damped 1e3); pressure and velocity recorded,
    the velocity on a face of a cell that carries a merged obstacle coefficient."""
    solid = np.zeros(GRID.shape, dtype=bool)
    solid[8:11, 3:12, 2:10] = True
    solid[15, 2:8, 3:9] = True
    xi = np.where(solid, value, 0.0)
    signal = _ricker(200)
    kwargs = dict(walls=WALLS, rigid_cells=solid, obstacle_admittance=xi)
    reference = ScalarFDTD(GRID, **kwargs)
    compiled = c_backend.CScalarFDTD(GRID, **kwargs)
    for solver in (reference, compiled):
        solver.add_volume_source(_cell(3, 7, 6), signal)
        solver.add_pressure_receiver(_cell(7, 7, 6))  # in front of the absorbing face
        solver.add_pressure_receiver(_cell(13, 7, 6))  # in its shadow
        solver.add_velocity_receiver(_cell(7, 7, 6), axis=1)
        solver.run(200)
    _assert_identical(compiled, reference)
    np.testing.assert_array_equal(compiled.recorded_pressure, reference.recorded_pressure)
    np.testing.assert_array_equal(compiled.recorded_velocity, reference.recorded_velocity)
    assert np.max(np.abs(reference.recorded_pressure)) > 0.0


@pytest.mark.parametrize(
    "boundary",
    [
        AbsorbingBoundary(thickness=4),
        AbsorbingBoundary(thickness=3, faces=((0, 0), (1, 1), (2, 1))),
    ],
    ids=["all-walls", "three-walls"],
)
def test_absorbing_mask_inside_a_cpml_shell_is_bit_identical(boundary):
    """Solids in the interior, one absorbing solid straddling the shell edge (its shell-side faces
    must be dropped as the reference drops shell wall cells), plus impedance on unlined walls."""
    solid = np.zeros(GRID.shape, dtype=bool)
    xi = np.zeros(GRID.shape)
    solid[9:12, 6:10, 5:9] = True
    xi[9:12, 6:10, 5:9] = 2.0
    solid[14, 5:11, 4:10] = True
    xi[14, 5:11, 4:10] = 0.5
    solid[2:5, 6:8, 6:8] = True  # straddles the 4- and 3-cell shells on x_min
    xi[2:5, 6:8, 6:8] = 0.8
    signal = _ricker(200)
    kwargs = dict(
        walls=WALLS, rigid_cells=solid, obstacle_admittance=xi, absorbing_boundary=boundary
    )
    reference = ScalarFDTD(GRID, **kwargs)
    compiled = c_backend.CScalarFDTD(GRID, **kwargs)
    for solver in (reference, compiled):
        solver.add_volume_source(_cell(7, 7, 6), signal)
        solver.add_pressure_receiver(_cell(13, 7, 6))
        solver.run(200)
    _assert_identical(compiled, reference)
    np.testing.assert_array_equal(compiled.recorded_pressure, reference.recorded_pressure)


# -- None / all-zero: the rigid path is untouched ----------------------------------------------
def test_none_and_all_zero_admittance_are_bit_identical_to_the_rigid_mask():
    solid, _ = _obstacles()
    field = _field(solid, 1)
    signal = _ricker(100)

    def run(**kwargs) -> np.ndarray:
        solver = c_backend.CScalarFDTD(GRID, walls=WALLS, rigid_cells=solid, **kwargs)
        solver.set_initial_pressure(field)
        solver.add_volume_source(_cell(15, 4, 9), signal)
        solver.run(100)
        return solver.p

    rigid = run()
    np.testing.assert_array_equal(run(obstacle_admittance=None), rigid)
    np.testing.assert_array_equal(run(obstacle_admittance=np.zeros(GRID.shape)), rigid)


def test_values_at_fluid_cells_are_ignored():
    solid, xi = _obstacles()
    noisy = xi.copy()
    noisy[~solid] = -5.0  # read only at solid cells: even invalid values are ignored there
    noisy[0, 0, 0] = np.nan

    def run(admittance: np.ndarray) -> np.ndarray:
        solver = c_backend.CScalarFDTD(GRID, rigid_cells=solid, obstacle_admittance=admittance)
        solver.set_initial_pressure(_field(solid, 2))
        solver.run(40)
        return solver.p

    np.testing.assert_array_equal(run(noisy), run(xi))


# -- chunking, threads, precision --------------------------------------------------------------
def test_chunked_runs_and_thread_counts_do_not_change_the_answer():
    solid, xi = _obstacles()
    field = _field(solid, 3)
    signal = _ricker(60)
    results = []
    for threads, chunks in ((1, (60,)), (3, (5, 1, 23, 31)), (8, (30, 30))):
        compiled = c_backend.CScalarFDTD(
            GRID, walls=WALLS, rigid_cells=solid, obstacle_admittance=xi
        )
        compiled.set_threads(threads)
        compiled.set_initial_pressure(field)
        compiled.add_volume_source(_cell(16, 3, 10), signal)
        for chunk in chunks:
            compiled.run(chunk)
        assert compiled.step_index == 60
        results.append((compiled.p.copy(), compiled.previous.copy()))
    compiled.set_threads(0)
    for p, previous in results[1:]:
        np.testing.assert_array_equal(p, results[0][0])
        np.testing.assert_array_equal(previous, results[0][1])


def test_single_precision_tracks_the_float32_reference():
    solid, xi = _obstacles()
    signal = _ricker(200)
    kwargs = dict(walls=WALLS, rigid_cells=solid, obstacle_admittance=xi, dtype=np.float32)
    reference = ScalarFDTD(GRID, **kwargs)
    compiled = c_backend.CScalarFDTD(GRID, **kwargs)
    for solver in (reference, compiled):
        solver.add_volume_source(_cell(3, 7, 6), signal)
        solver.run(200)
    assert compiled.p.dtype == np.float32
    scale = float(np.max(np.abs(reference.p)))
    assert scale > 0.0
    assert float(np.max(np.abs(compiled.p - reference.p))) < 1e-4 * scale
    assert np.all(compiled.p[solid] == 0.0)


# -- errors match the reference ----------------------------------------------------------------
def test_admittance_shape_must_match_the_grid():
    solid = np.zeros(GRID.shape, dtype=bool)
    solid[5, 5, 5] = True
    with pytest.raises(ValueError, match="does not match the grid"):
        c_backend.CScalarFDTD(GRID, rigid_cells=solid, obstacle_admittance=np.zeros((3, 3, 3)))


def test_admittance_without_a_solid_mask_is_rejected():
    with pytest.raises(ValueError, match="rigid_cells"):
        c_backend.CScalarFDTD(GRID, obstacle_admittance=np.zeros(GRID.shape))


@pytest.mark.parametrize("bad", [-0.1, np.nan, np.inf])
def test_negative_or_non_finite_admittance_at_a_solid_cell_is_rejected(bad):
    solid = np.zeros(GRID.shape, dtype=bool)
    solid[5:8, 5:8, 5:8] = True
    xi = np.where(solid, 0.5, 0.0)
    xi[6, 6, 6] = bad
    with pytest.raises(ValueError, match="admittance"):
        c_backend.CScalarFDTD(GRID, rigid_cells=solid, obstacle_admittance=xi)


def test_the_docstring_documents_the_new_keyword():
    assert "obstacle_admittance" in (c_backend.CScalarFDTD.__doc__ or "")
