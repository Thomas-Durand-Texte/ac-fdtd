"""Rigid obstacles in the compiled pressure-velocity kernel, and membranes in both 3D kernels.

The NumPy classes are the references: in fp64 the kernels must give the same bits, for the fields,
the receivers, and the force and velocity of each membrane. The geometries are those of
``test_scalar_membrane.py``.
"""

import numpy as np
import pytest
from test_scalar_membrane import DX, GRID, WALLS, _block, _cell, _driver, _signal, _wall_and_plug

from ac_fdtd import c_backend
from ac_fdtd.air import AirAbsorption
from ac_fdtd.boundaries import AbsorbingLayer
from ac_fdtd.cpml import AbsorbingBoundary
from ac_fdtd.geometry import Baffle, Disc, Membrane, build_geometry
from ac_fdtd.grid import Grid
from ac_fdtd.membrane import MassSpringDamper, PrescribedVelocity, membrane_faces
from ac_fdtd.scalar import ScalarFDTD
from ac_fdtd.scheme import AcousticFDTD

pytestmark = pytest.mark.skipif(not c_backend.is_available(), reason="no C compiler available")

PAIRS = {
    "p-v": (AcousticFDTD, c_backend.CAcousticFDTD),
    "scalar": (ScalarFDTD, c_backend.CScalarFDTD),
}
both_kernels = pytest.mark.parametrize("scheme", PAIRS)


def _scattered(fraction: float = 0.15) -> np.ndarray:
    """Solids everywhere, so that a face index taken for another one is wrong somewhere."""
    return np.random.default_rng(4).random(GRID.shape) < fraction


def _build(cls, rigid, membranes=(), grid=GRID, **options):
    """A solver with a source, three receivers and ``membranes``, a list of (faces, builder)."""
    solver = cls(grid, rigid_cells=rigid, **options)
    for faces, build in membranes:
        solver.add_membrane(faces, build(solver))
    solver.add_volume_source(_cell(1, 1, 1), 100.0 * _signal())
    for cell in ((0, 0, 0), (2, 5, 5), (12, 4, 5)):
        solver.add_pressure_receiver(_cell(*cell))
    return solver


def _assert_same(got, expected, membranes=0):
    np.testing.assert_array_equal(got.p, expected.p)
    np.testing.assert_array_equal(got.recorded_pressure, expected.recorded_pressure)
    if hasattr(expected, "velocity"):
        for ours, theirs in zip(got.velocity, expected.velocity, strict=True):
            np.testing.assert_array_equal(ours, theirs)
    else:
        np.testing.assert_array_equal(got.previous, expected.p_old)
    for number in range(membranes):
        ours, theirs = got.recorded_membrane(number), expected.recorded_membrane(number)
        assert np.max(np.abs(theirs.velocity)) > 0.0
        np.testing.assert_array_equal(ours.force, theirs.force)
        np.testing.assert_array_equal(ours.velocity, theirs.velocity)
        assert ours.driver.keys() == theirs.driver.keys()
        for name in theirs.driver:
            np.testing.assert_array_equal(ours.driver[name], theirs.driver[name])


# -- the mask of the pressure-velocity kernel ------------------------------------------------------


def test_the_mask_matches():
    rigid = _scattered()
    solvers = [_build(cls, rigid, walls=WALLS) for cls in PAIRS["p-v"]]
    for solver in solvers:
        solver.p[:] = np.where(rigid, 0.0, _signal(rigid.size).reshape(rigid.shape))
        solver.run(200)
    expected, got = solvers
    _assert_same(got, expected)
    assert np.all(got.p[rigid] == 0.0) and got.energy() == expected.energy()


def test_an_empty_mask_changes_nothing():
    solvers = [
        _build(c_backend.CAcousticFDTD, mask, walls=WALLS)
        for mask in (None, np.zeros(GRID.shape, dtype=bool))
    ]
    for solver in solvers:
        solver.run(60)
    _assert_same(*solvers)


def test_the_mask_shape_is_checked():
    with pytest.raises(ValueError, match="does not match the grid"):
        c_backend.CAcousticFDTD(GRID, rigid_cells=np.zeros((3, 3, 3), dtype=bool))


@pytest.mark.parametrize(
    "options",
    [{"air_absorption": AirAbsorption()}, {"absorbing_layer": AbsorbingLayer(thickness=2)}],
    ids=["air", "layer"],
)
def test_the_mask_and_a_membrane_with_air_or_a_layer(options):
    """There the kernel groups its operations differently, mask or not: equal to round-off."""
    rigid, plug = _wall_and_plug(0)
    faces = membrane_faces(rigid, plug, 0, 1, DX)
    solvers = [
        _build(cls, rigid, [(faces, lambda s: _driver(s, faces))], walls=WALLS, **options)
        for cls in PAIRS["p-v"]
    ]
    for solver in solvers:
        solver.run(200)
    expected, got = solvers
    peak = np.max(np.abs(expected.recorded_pressure))
    assert np.max(np.abs(got.p - expected.p)) < 1e-11 * peak
    ours, theirs = (s.recorded_membrane(0).velocity for s in (got, expected))
    assert np.max(np.abs(ours - theirs)) < 1e-11 * np.max(np.abs(theirs))


# -- membranes -------------------------------------------------------------------------------------


@both_kernels
@pytest.mark.parametrize("axis,sign,thickness", [(0, 1, 1), (1, -1, 2), (2, 1, 3), (2, -1, 1)])
def test_a_coupled_membrane_matches(scheme, axis, sign, thickness):
    rigid, plug = _wall_and_plug(axis, thickness)
    faces = membrane_faces(rigid, plug, axis, sign, DX)
    membranes = [(faces, lambda s: _driver(s, faces))]
    expected, got = (_build(cls, rigid, membranes, walls=WALLS) for cls in PAIRS[scheme])
    expected.run(300)
    got.run(300)
    _assert_same(got, expected, 1)


@both_kernels
def test_two_membranes_sharing_cells_and_one_on_the_walls_match(scheme):
    """Two that face each other over one cell of air, and a folded one, front and back of which
    share cells, against impedance walls: the order of the additions counts everywhere here."""
    first, plug_1 = _wall_and_plug(0, start=4)
    second, plug_2 = _wall_and_plug(0, start=6)
    folded = _block(GRID.shape, (10, 13), (0, 5), (0, 3))
    folded[11, 1:5, 0:3] = False
    rigid = first | second | folded
    faces = [membrane_faces(rigid, plug, 0, 1, DX) for plug in (plug_1, plug_2, folded)]
    assert np.intersect1d(faces[2].front, faces[2].back).size
    membranes = [
        (faces[0], lambda s: PrescribedVelocity(_signal(), s.dt)),
        (faces[1], lambda s: _driver(s, faces[1])),
        (faces[2], lambda s: _driver(s, faces[2], ratio=2.0)),
    ]
    solvers = [_build(cls, rigid, membranes, walls=WALLS) for cls in PAIRS[scheme]]
    for solver in solvers:
        solver.add_volume_source(_cell(8, 8, 8), 50.0 * _signal(seed=1))
        solver.run(300)
    _assert_same(solvers[1], solvers[0], 3)


@both_kernels
def test_neither_chunks_nor_threads_change_the_answer(scheme):
    """Runs cut anywhere, some at an odd step: the scalar kernel swaps its levels."""
    rigid, plug = _wall_and_plug(1, 2)
    faces = membrane_faces(rigid, plug, 1, -1, DX)
    solvers = []
    for threads, chunks in ((1, [90]), (3, [1, 1, 7, 81]), (8, [45, 0, 45])):
        solver = _build(PAIRS[scheme][1], rigid, [(faces, lambda s: _driver(s, faces))])
        if scheme == "scalar":
            solver.add_velocity_receiver(_cell(4, 4, 4), 1)
        assert solver.set_threads(threads) == threads
        for steps in chunks:
            solver.run(steps)
        solvers.append(solver)
    solvers[0].set_threads(0)
    for other in solvers[1:]:
        assert other.step_index == 90
        np.testing.assert_array_equal(other.p, solvers[0].p)
        np.testing.assert_array_equal(other.recorded_pressure, solvers[0].recorded_pressure)
        ours, theirs = other.recorded_membrane(0), solvers[0].recorded_membrane(0)
        np.testing.assert_array_equal(ours.force, theirs.force)
        if scheme == "scalar":
            np.testing.assert_array_equal(other.recorded_velocity, solvers[0].recorded_velocity)


@pytest.mark.parametrize("sign", [1, -1])
def test_a_velocity_receiver_reads_the_membrane(sign):
    rigid, plug = _wall_and_plug(1, 2)
    faces = membrane_faces(rigid, plug, 1, sign, DX)
    membranes = [(faces, lambda s: _driver(s, faces))]
    solvers = [_build(cls, rigid, membranes) for cls in PAIRS["scalar"]]
    for solver in solvers:
        # The two faces of the plug, the air next to it, and the wall around it.
        for cell in ((4, 4, 4), (4, 6, 4), (4, 7, 4), (9, 4, 4)):
            solver.add_velocity_receiver(_cell(*cell), 1)
        for steps in (1, 30, 50):
            solver.run(steps)
    expected, got = (solver.recorded_velocity for solver in solvers)
    np.testing.assert_array_equal(got, expected)
    assert np.all(np.max(np.abs(got[:3]), axis=1) > 0.0) and np.all(got[3] == 0.0)


def test_a_loudspeaker_box_in_an_open_field_matches():
    grid = Grid(dx=DX, nx=22, ny=21, nz=20)
    rigid = _block(grid.shape, (8, 13), (8, 13), (8, 13))
    rigid[9:12, 9:12, 9:12] = False
    plug = _block(grid.shape, (12, 13), (9, 12), (9, 12))
    faces = membrane_faces(rigid, plug, 0, 1, DX)
    boundary = AbsorbingBoundary.open_field(5, 1000.0)
    membranes = [(faces, lambda s: _driver(s, faces))]
    solvers = [
        _build(cls, rigid, membranes, grid, absorbing_boundary=boundary) for cls in PAIRS["scalar"]
    ]
    for solver in solvers:
        solver.run(200)
    _assert_same(solvers[1], solvers[0], 1)


@both_kernels
def test_a_cone_with_a_dome_matches(scheme):
    """Its faces are at many depths, and its back at others."""
    size = tuple(n * DX for n in GRID.shape)
    middle = (GRID.ny // 2 * DX, GRID.nz // 2 * DX)
    cone = Disc(3.4 * DX, cone_depth=2.0 * DX, dome_radius=1.6 * DX, dome_depth=3.0 * DX)
    built = build_geometry(
        size, DX, [Baffle("wall", 0, (5 * DX, 6 * DX))], [Membrane("m", "wall", "+x", middle, cone)]
    )
    faces = built.membranes["m"]
    assert len(set(np.unravel_index(faces.front, GRID.shape)[0])) > 2
    membranes = [(faces, lambda s: _driver(s, faces))]
    expected, got = (_build(cls, built.rigid_cells, membranes) for cls in PAIRS[scheme])
    for solver in (expected, got):
        solver.run(200)
    _assert_same(got, expected, 1)


@both_kernels
def test_single_precision_tracks_the_reference(scheme):
    rigid, plug = _wall_and_plug(0)
    faces = membrane_faces(rigid, plug, 0, 1, DX)
    membranes = [(faces, lambda s: _driver(s, faces))]
    expected, got = (
        _build(cls, rigid, membranes, walls=WALLS, dtype=np.float32) for cls in PAIRS[scheme]
    )
    expected.run(200)
    got.run(200)
    assert got.p.dtype == np.float32
    peak = np.max(np.abs(expected.recorded_pressure))
    assert np.max(np.abs(got.p - expected.p)) < 1e-5 * peak


@both_kernels
def test_a_driver_that_raises_leaves_a_usable_solver(scheme):
    """What was computed before the error is all there, and nothing after it."""

    class Failing:
        moving_mass = 1.0

        def step(self, force):
            if solver.step_index == 7:
                raise RuntimeError("the coil burnt")
            return 0.01

    rigid, plug = _wall_and_plug(0)
    faces = membrane_faces(rigid, plug, 0, 1, DX)
    solver = _build(PAIRS[scheme][1], rigid, [(faces, lambda s: Failing())])
    if scheme == "scalar":
        solver.add_velocity_receiver(_cell(4, 4, 4), 0)
    with pytest.raises(RuntimeError, match="burnt"):
        solver.run(20)
    whole = _build(
        PAIRS[scheme][1], rigid, [(faces, lambda s: PrescribedVelocity([0.01] * 7, s.dt))]
    )
    whole.run(7)
    assert solver.step_index == 7
    np.testing.assert_array_equal(solver.p, whole.p)
    np.testing.assert_array_equal(solver.recorded_pressure, whole.recorded_pressure)
    assert solver.recorded_membrane(0).velocity.size == 7
    if scheme == "scalar":
        assert solver.recorded_velocity.shape == (1, 7)


@both_kernels
def test_shared_refusals(scheme):
    """One of each kind: the checks are the reference's own code."""
    rigid, plug = _wall_and_plug(0)
    faces = membrane_faces(rigid, plug, 0, 1, DX)
    kernel = PAIRS[scheme][1]
    solver = kernel(GRID, rigid_cells=rigid)

    def driver(dt=solver.dt, mass=1.0):
        return MassSpringDamper(mass, 0.0, 0.0, dt)

    with pytest.raises(ValueError, match="dt=solver.dt"):
        solver.add_membrane(faces, driver(dt=0.5 * solver.dt))
    with pytest.raises(ValueError, match="moving mass"):
        solver.add_membrane(faces, driver(mass=1e-6))
    with pytest.raises(ValueError, match="rigid_cells"):
        kernel(GRID).add_membrane(faces, driver())
    with pytest.raises(ValueError, match="rigid_cells"):
        solver.add_membrane(membrane_faces(rigid[:-1], plug[:-1], 0, 1, DX), driver())
    solver.run(1)
    with pytest.raises(ValueError, match="before the first step"):
        solver.add_membrane(faces, driver())
    # A refused membrane leaves nothing behind.
    assert solver._membrane_index.size == solver._membrane_value.size == 0


def test_refusals_of_the_scalar_kernel():
    rigid, plug = _wall_and_plug(0)
    faces = membrane_faces(rigid, plug, 0, 1, DX)
    kernel = c_backend.CScalarFDTD
    # The plug is at x = 4 and its front cells at x = 5.
    for face, thickness, refused in (((0, 0), 3, False), ((0, 0), 4, True), ((0, 0), 5, True)):
        for cls in (ScalarFDTD, kernel):  # and the reference draws the line at the same place
            boundary = AbsorbingBoundary(thickness, faces=(face,))
            solver = cls(GRID, rigid_cells=rigid, absorbing_boundary=boundary)
            driver = MassSpringDamper(1.0, 0.0, 0.0, solver.dt)
            if refused:
                with pytest.raises(ValueError, match="absorbing shell"):
                    solver.add_membrane(faces, driver)
            else:
                solver.add_membrane(faces, driver)
    solver = kernel(GRID, rigid_cells=rigid, obstacle_admittance=np.where(plug, 0.5, 0.0))
    with pytest.raises(ValueError, match="obstacle_admittance"):
        solver.add_membrane(faces, MassSpringDamper(1.0, 0.0, 0.0, solver.dt))
