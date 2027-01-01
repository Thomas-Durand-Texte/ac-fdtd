"""The pressure-only schemes against the first-order ones, where a step is not the plain wave.

A start with a field, sources added late, nodes held and let go, sources and probes in the absorbing
shell: in each the two pressure levels alone do not say what the velocity was.
"""

import numpy as np
import pytest

from ac_fdtd import c_backend
from ac_fdtd.air import AirAbsorption
from ac_fdtd.boundaries import WallAdmittances
from ac_fdtd.boundaries2d import WallAdmittances2D
from ac_fdtd.cpml import AbsorbingBoundary
from ac_fdtd.cpml2d import AbsorbingBoundary2D
from ac_fdtd.grid import Grid
from ac_fdtd.grid2d import Grid2D
from ac_fdtd.scalar import ScalarFDTD
from ac_fdtd.scalar2d import ScalarFDTD2D
from ac_fdtd.scheme import AcousticFDTD
from ac_fdtd.scheme2d import AcousticFDTD2D

DX = 0.05
GRIDS = {2: Grid2D(DX, 18, 15), 3: Grid(DX, 13, 12, 11)}
WALLS = {2: WallAdmittances2D(0.1, 0.5, 0.0, 1.0), 3: WallAdmittances(0.1, 0.5, 0.0, 1.0, 0.3, 0.0)}
FIRST_ORDER = {2: AcousticFDTD2D, 3: AcousticFDTD}
SCALAR = {2: ScalarFDTD2D, 3: ScalarFDTD}
COMPILED = {2: c_backend.CScalarFDTD2D, 3: c_backend.CScalarFDTD}
SHELL = {2: AbsorbingBoundary2D, 3: AbsorbingBoundary}

needs_compiler = pytest.mark.skipif(not c_backend.is_available(), reason="no C compiler")
in_2d_and_3d = pytest.mark.parametrize("dims", [2, 3])


def _centre(*cell):
    return tuple((i + 0.5) * DX for i in cell)


def _signal(seed, n):
    return np.random.default_rng(seed).standard_normal(n)


def _solid(dims):
    solid = np.zeros(GRIDS[dims].shape, dtype=bool)
    solid[6:9, 4:8] = True
    return solid


def _pair(dims, **options):
    return (
        FIRST_ORDER[dims](GRIDS[dims], walls=WALLS[dims], **options),
        SCALAR[dims](GRIDS[dims], walls=WALLS[dims], **options),
    )


def _close(actual, expected, tolerance=1e-12):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=tolerance * np.abs(expected).max())


with_or_without_air = pytest.mark.parametrize("air", [None, AirAbsorption()], ids=["dry", "air"])


@in_2d_and_3d
@with_or_without_air
def test_a_start_with_a_field_and_a_flow(dims, air):
    """Next to absorbing walls and solids, and into the face of a solid, where nothing flows."""
    reference, scalar = _pair(dims, air_absorption=air, rigid_cells=_solid(dims))
    pressure = _signal(1, GRIDS[dims].shape) * ~_solid(dims)
    velocity = [1e-3 * _signal(2 + a, GRIDS[dims].velocity_shape(a)) for a in range(dims)]
    for axis, component in enumerate(velocity):
        ends = [slice(None)] * dims
        ends[axis] = [0, -1]
        component[tuple(ends)] = 0.0

    before = scalar.add_velocity_receiver(_centre(*[3] * dims), 0)
    scalar.set_initial_state(pressure, velocity)
    after = scalar.add_velocity_receiver(_centre(*[3] * dims), 1)
    on_solid = scalar.add_velocity_receiver(_centre(*[6] * dims), 0)
    reference.p[:] = pressure
    for axis in range(dims):
        reference.velocity[axis][:] = velocity[axis]

    probed = []
    for _ in range(300):
        probed.append([reference.probe_velocity(_centre(*[3] * dims), axis) for axis in (0, 1)])
        reference.step()
        scalar.step()
    _close(scalar.p, reference.p, 1e-11)
    _close(scalar.recorded_velocity[[before, after]], np.array(probed).T, 1e-11)
    assert not scalar.recorded_velocity[on_solid].any()


@needs_compiler
@in_2d_and_3d
def test_a_start_at_rest_compiled(dims):
    options = {"walls": WALLS[dims], "rigid_cells": _solid(dims)}
    solvers = [SCALAR[dims](GRIDS[dims], **options), COMPILED[dims](GRIDS[dims], **options)]
    for solver in solvers:
        solver.set_initial_pressure(_signal(1, GRIDS[dims].shape) * ~_solid(dims))
        for steps in (1, 2, 60):
            solver.run(steps)
    np.testing.assert_array_equal(solvers[1].p, solvers[0].p)


def _drive_late_and_hold(solver, dims, holds=True):
    """Sources added before and during the run; nodes held and let go: in the middle, on a wall,
    under a soft source, in a solid, and twice the same cell with windows that overlap."""
    middle, wall, solid = _centre(*[3] * dims), _centre(*[0] * dims), _centre(*[6] * dims)
    solver.add_volume_source(middle, _signal(5, 100))
    solver.run(20)
    solver.add_volume_source(_centre(*[10] * dims), _signal(6, 120))
    solver.add_volume_source(wall, _signal(7, 5))  # over before it was there
    if holds:
        for cell, start, seed in (
            (middle, 30, 8),
            (middle, 40, 9),
            (wall, 35, 10),
            (solid, 25, 11),
        ):
            solver.add_prescribed_source(cell, _signal(seed, 20), start=start)
    for steps in (21, 1, 13, 100):
        solver.run(steps)


@in_2d_and_3d
@with_or_without_air
def test_late_sources_and_nodes_let_go(dims, air):
    reference, scalar = _pair(dims, air_absorption=air, rigid_cells=_solid(dims))
    for solver in (reference, scalar):
        solver.add_pressure_receiver(_centre(*[4] * dims))
        _drive_late_and_hold(solver, dims)
    _close(scalar.recorded_pressure, reference.recorded_pressure, 1e-11)
    _close(scalar.p, reference.p, 1e-11)


@needs_compiler
@in_2d_and_3d
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("shell", [False, True])
def test_late_sources_and_nodes_let_go_compiled(dims, dtype, shell):
    options = {"walls": WALLS[dims], "rigid_cells": _solid(dims), "dtype": dtype}
    if shell:
        options["absorbing_boundary"] = SHELL[dims](thickness=4)
    solvers = [SCALAR[dims](GRIDS[dims], **options), COMPILED[dims](GRIDS[dims], **options)]
    for solver in solvers:
        solver.add_pressure_receiver(_centre(*[4] * dims))
        # The compiled 3D class has no prescribed sources.
        _drive_late_and_hold(solver, dims, holds=dims == 2)
    np.testing.assert_array_equal(solvers[1].p, solvers[0].p)
    np.testing.assert_array_equal(solvers[1].recorded_pressure, solvers[0].recorded_pressure)


def _clear_shell(dims):
    """A layer that absorbs nothing: the room is the closed one, computed by the shell's update."""
    return SHELL[dims](thickness=4, target_reflection=1.0 - 1e-15, kappa_max=1.0)


@in_2d_and_3d
def test_the_shell_takes_sources_nodes_flows_and_probes_as_the_room_does(dims):
    reference = FIRST_ORDER[dims](GRIDS[dims])
    scalar = SCALAR[dims](GRIDS[dims], absorbing_boundary=_clear_shell(dims))
    velocity = [1e-3 * _signal(a, GRIDS[dims].velocity_shape(a)) for a in range(dims)]
    for axis, component in enumerate(velocity):
        ends = [slice(None)] * dims
        ends[axis] = [0, -1]
        component[tuple(ends)] = 0.0
        reference.velocity[axis][:] = component
    scalar.set_initial_state(np.zeros(GRIDS[dims].shape), velocity)
    probes = [(_centre(*[2] * dims), 0), (_centre(*[4] * dims), 1), (_centre(*[6] * dims), 1)]
    for probe in probes:
        scalar.add_velocity_receiver(*probe)
    for solver in (reference, scalar):
        solver.add_volume_source(_centre(*[1] * dims), _signal(3, 40))
        solver.add_volume_source(_centre(*[7] * dims), _signal(4, 40))
        solver.add_prescribed_source(_centre(*[2] * dims), _signal(5, 30), start=10)
    probed = []
    for _ in range(150):
        probed.append([reference.probe_velocity(*probe) for probe in probes])
        reference.step()
        scalar.step()
    _close(scalar.p, reference.p, 1e-10)
    _close(scalar.recorded_velocity, np.array(probed).T, 1e-10)


@needs_compiler
def test_velocity_probes_around_a_compiled_shell():
    """Every face of two rows that cross the shell, its border and its edges, along each axis."""
    options = {"absorbing_boundary": AbsorbingBoundary(thickness=4), "rigid_cells": _solid(3)}
    solvers = [ScalarFDTD(GRIDS[3], **options), c_backend.CScalarFDTD(GRIDS[3], **options)]
    for solver in solvers:
        solver.add_volume_source(_centre(5, 3, 5), _signal(1, 60))
        for axis in range(3):
            for along in range(11):
                solver.add_velocity_receiver(_centre(along, 5, 2), axis)
                solver.add_velocity_receiver(_centre(5, along, along), axis)
        for steps in (1, 30, 49):
            solver.run(steps)
    assert np.abs(solvers[0].recorded_velocity).max() > 0.0
    np.testing.assert_array_equal(solvers[1].recorded_velocity, solvers[0].recorded_velocity)


@pytest.mark.parametrize(
    "solver_class",
    [ScalarFDTD2D, ScalarFDTD, pytest.param(c_backend.CScalarFDTD, marks=needs_compiler)],
)
def test_what_needs_the_velocity_is_refused_after_the_first_step(solver_class):
    dims = 2 if solver_class is ScalarFDTD2D else 3
    solver = solver_class(GRIDS[dims], absorbing_boundary=SHELL[dims](thickness=3))
    solver.run(1)
    with pytest.raises(ValueError, match="before the first step"):
        solver.set_initial_pressure(np.ones(GRIDS[dims].shape))
    with pytest.raises(ValueError, match="before the first step"):
        solver.add_velocity_receiver(_centre(*[6] * dims), 0)
    solver.add_velocity_receiver(_centre(*[2] * dims), 0)  # in the shell it is stored
