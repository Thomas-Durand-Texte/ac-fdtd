"""Rigid interior obstacles in the 3D pressure-velocity scheme: lossless, sealing, and the same
field as the pressure-only scheme, whose mask came first. The 2D peer is ``test_obstacles2d.py``.
"""

import numpy as np
import pytest

from ac_fdtd.air import AirAbsorption
from ac_fdtd.boundaries import AbsorbingLayer, WallAdmittances
from ac_fdtd.grid import Grid
from ac_fdtd.scalar import ScalarFDTD
from ac_fdtd.scheme import AcousticFDTD

DX = 0.05
GRID = Grid(dx=DX, nx=15, ny=13, nz=11)  # three counts, so a swapped axis cannot pass by symmetry
WALLS = WallAdmittances(x_min=0.0, x_max=0.7, y_min=0.2, y_max=0.0, z_min=0.5, z_max=0.9)


def _cell(i: int, j: int, k: int) -> tuple[float, float, float]:
    return ((i + 0.5) * DX, (j + 0.5) * DX, (k + 0.5) * DX)


def _shapes() -> np.ndarray:
    """An L-shaped block, a lone cell, one in a corner of the room, and a hollow sealed box."""
    mask = np.zeros(GRID.shape, dtype=bool)
    mask[6:9, 2:4, 2:7] = True
    mask[6:8, 4:6, 2:4] = True
    mask[3, 9, 8] = True
    mask[-1, -1, 0] = True
    mask[9:14, 6:11, 4:9] = True
    mask[10:13, 7:10, 5:8] = False
    return mask


def test_shape_must_match_the_grid():
    with pytest.raises(ValueError, match="does not match the grid"):
        AcousticFDTD(GRID, rigid_cells=np.zeros((3, 3, 3), dtype=bool))


def test_no_mask_costs_nothing_and_an_empty_one_changes_nothing():
    field = np.random.default_rng(0).standard_normal(GRID.shape)
    plain = AcousticFDTD(GRID, walls=WALLS)
    empty = AcousticFDTD(GRID, walls=WALLS, rigid_cells=np.zeros(GRID.shape, dtype=bool))
    assert plain._rigid_cells is None and plain._open == []
    for solver in (plain, empty):
        solver.p[:] = field
        solver.run(50)
    np.testing.assert_array_equal(empty.p, plain.p)
    for axis in range(3):
        np.testing.assert_array_equal(empty.velocity[axis], plain.velocity[axis])


@pytest.mark.parametrize("courant", [1.0, 0.9])
def test_energy_is_conserved_with_obstacles(courant):
    """A rigid obstacle only pins v.n = 0, which does no work, so the domain stays lossless."""
    mask = _shapes()
    solver = AcousticFDTD(GRID, courant=courant, rigid_cells=mask)
    solver.p[:] = np.random.default_rng(1).standard_normal(GRID.shape)
    solver.p[mask] = 0.0  # start consistent: a solid cell stores no energy
    initial = solver.energy()
    assert initial > 0.0
    for _ in range(300):
        solver.step()
        assert np.all(solver.p[mask] == 0.0)
        assert abs(solver.energy() - initial) < 1e-11 * initial


def test_every_face_of_a_solid_cell_stays_at_zero():
    i, j, k = 7, 6, 5
    mask = np.zeros(GRID.shape, dtype=bool)
    mask[i, j, k] = True
    solver = AcousticFDTD(GRID, rigid_cells=mask)
    solver.p[:] = np.random.default_rng(2).standard_normal(GRID.shape)
    solver.p[mask] = 0.0
    solver.run(15)
    closed = [
        {(i, j, k), (i + 1, j, k)},
        {(i, j, k), (i, j + 1, k)},
        {(i, j, k), (i, j, k + 1)},
    ]
    for axis in range(3):
        interior = [slice(None)] * 3
        interior[axis] = slice(1, -1)
        zeros = np.argwhere(solver.velocity[axis][tuple(interior)] == 0.0)
        zeros[:, axis] += 1
        assert {tuple(int(n) for n in face) for face in zeros} == closed[axis]  # these and no other


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_a_full_barrier_and_a_sealed_box_are_silent_behind(axis):
    mask = _shapes()
    barrier = [slice(None)] * 3
    barrier[axis] = 5
    mask[tuple(barrier)] = True  # one cell thick is enough to block all flux across it
    solver = AcousticFDTD(GRID, rigid_cells=mask)
    solver.add_volume_source(_cell(1, 1, 1), np.ones(4))
    solver.run(150)
    near, far = [slice(None)] * 3, [slice(None)] * 3
    near[axis], far[axis] = slice(None, 5), slice(6, None)
    assert np.any(solver.p[tuple(near)] != 0.0)
    assert np.all(solver.p[tuple(far)] == 0.0)
    assert np.all(solver.p[10:13, 7:10, 5:8] == 0.0)  # the inside of the box


@pytest.mark.parametrize("air", [None, AirAbsorption(temperature=20.0, relative_humidity=50.0)])
def test_the_pressure_only_scheme_gives_the_same_field(air):
    """The two masks were written independently. Equal to round-off and not to the bit, as without
    a mask (``test_scalar.py``): the two schemes order their operations differently."""
    options = {"walls": WALLS, "rigid_cells": _shapes(), "air_absorption": air}
    signal = np.random.default_rng(3).standard_normal(120)
    solvers = AcousticFDTD(GRID, **options), ScalarFDTD(GRID, **options)
    for solver in solvers:
        solver.add_volume_source(_cell(4, 5, 5), signal)
        for cell in ((0, 0, 0), (9, 3, 3), (14, 12, 10)):  # corners, and in front of the block
            solver.add_pressure_receiver(_cell(*cell))
        solver.run(300)
    velocity, pressure = solvers
    for got, want in (
        (pressure.p, velocity.p),
        (pressure.recorded_pressure, velocity.recorded_pressure),
    ):
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-10 * np.max(np.abs(want)))


def test_sources_in_or_against_a_solid_are_silent():
    """The 2D reference's rule: a source that a solid covers is not an error, it is not heard."""
    mask = np.zeros(GRID.shape, dtype=bool)
    mask[6:9, 5:8, 4:7] = True
    solver = AcousticFDTD(GRID, rigid_cells=mask)
    signal = np.ones(30)
    solver.add_volume_source(_cell(7, 6, 5), signal)
    solver.add_prescribed_source(_cell(7, 6, 5), signal)
    solver.add_prescribed_source(_cell(6, 6, 5), signal, kind="velocity", axis=0)  # lower x face
    solver.add_prescribed_source(_cell(9, 6, 5), signal, kind="velocity", axis=0)  # upper x face
    channel = solver.add_pressure_receiver(_cell(7, 6, 5))
    solver.run(40)
    assert np.all(solver.p == 0.0)
    assert np.all(solver.recorded_pressure[channel] == 0.0)


def test_obstacles_with_an_absorbing_layer_and_in_single_precision():
    mask = _shapes()
    solver = AcousticFDTD(
        GRID, rigid_cells=mask, absorbing_layer=AbsorbingLayer(4), dtype=np.float32
    )
    solver.p[:] = np.random.default_rng(4).standard_normal(GRID.shape)
    solver.p[mask] = 0.0
    initial = float(np.sum(solver.p.astype(float) ** 2))
    solver.run(400)
    assert solver.p.dtype == np.float32 and all(v.dtype == np.float32 for v in solver.velocity)
    assert np.all(solver.p[mask] == 0.0)
    outside = solver.p[~_box()]
    assert float(np.sum(outside.astype(float) ** 2)) < 1e-3 * initial  # it left through the layer


def _box() -> np.ndarray:
    """The sealed box and its inside, where the field is trapped."""
    box = np.zeros(GRID.shape, dtype=bool)
    box[9:14, 6:11, 4:9] = True
    return box
