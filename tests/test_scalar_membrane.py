"""The membrane in the 3D pressure-only scheme: the same motion as in the pressure-velocity one.

``test_membrane.py`` holds the physics (energy, stability) on :class:`AcousticFDTD`. Here that class
is the oracle. The two order their operations differently, so they agree to round-off and not to the
bit: 1e-10 of the peak, as for the rigid obstacles.
"""

import numpy as np
import pytest

from ac_fdtd.air import AirAbsorption
from ac_fdtd.boundaries import WallAdmittances
from ac_fdtd.cpml import AbsorbingBoundary
from ac_fdtd.grid import Grid
from ac_fdtd.membrane import MassSpringDamper, PrescribedVelocity, membrane_faces
from ac_fdtd.scalar import ScalarFDTD
from ac_fdtd.scheme import AcousticFDTD

DX = 0.05
GRID = Grid(dx=DX, nx=15, ny=13, nz=11)  # three counts, so a swapped axis cannot pass by symmetry
WALLS = WallAdmittances(x_min=0.3, x_max=0.7, y_min=0.2, y_max=0.0, z_min=0.5, z_max=0.9)


def _cell(*index: int) -> tuple[float, ...]:
    return tuple((i + 0.5) * DX for i in index)


def _block(shape: tuple[int, ...], *spans: tuple[int, int]) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    mask[tuple(slice(*span) for span in spans)] = True
    return mask


def _wall_and_plug(axis: int, thickness: int = 1, start: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """A wall across the whole room, and a plug through it that is not square."""
    wall = [(0, n) for n in GRID.shape]
    wall[axis] = (start, start + thickness)
    hole = [(3, 6), (2, 6), (4, 6)]
    hole[axis] = wall[axis]
    return _block(GRID.shape, *wall), _block(GRID.shape, *hole)


def _driver(solver, faces, ratio: float = 3.0) -> MassSpringDamper:
    """Light, stiff and damped enough for the air and the driver to change each other a lot."""
    mass = ratio * solver.medium.density * DX * faces.area
    dt = solver.dt
    return MassSpringDamper(mass, mass * (0.1 / dt) ** 2, 0.02 * mass / dt, dt)


def _signal(n: int = 60, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal(n)


def _compare(rigid, membranes, steps=400, source=None, probes=(), tolerance=1e-10, **options):
    """Run both schemes from silence; ``membranes`` is a list of (faces, solver -> driver)."""
    solvers = [cls(GRID, rigid_cells=rigid, **options) for cls in (AcousticFDTD, ScalarFDTD)]
    for solver in solvers:
        for faces, build in membranes:
            solver.add_membrane(faces, build(solver))
        if source is not None:
            solver.add_volume_source(_cell(*source), 100.0 * _signal())
    first_order, scalar = solvers
    for point, axis in probes:
        scalar.add_velocity_receiver(point, axis)
    peak, worst, velocities = 0.0, 0.0, []
    for _ in range(steps):
        velocities.append([first_order.probe_velocity(*probe) for probe in probes])
        first_order.step()
        scalar.step()
        peak = max(peak, float(np.max(np.abs(first_order.p))))
        worst = max(worst, float(np.max(np.abs(first_order.p - scalar.p))))
    assert peak > 0.0 and worst < tolerance * peak
    for number, (faces, _) in enumerate(membranes):
        expected, got = (s.recorded_membrane(number) for s in solvers)
        # Pa times the area: the force is a difference of pressures, so that is its round-off.
        np.testing.assert_allclose(
            got.force, expected.force, rtol=0, atol=tolerance * peak * faces.area
        )
        scale = np.max(np.abs(expected.velocity))
        assert scale > 0.0
        np.testing.assert_allclose(got.velocity, expected.velocity, rtol=0, atol=tolerance * scale)
        assert got.driver.keys() == expected.driver.keys()
    if probes:
        expected = np.array(velocities).T
        np.testing.assert_allclose(
            scalar.recorded_velocity, expected, rtol=0, atol=tolerance * np.max(np.abs(expected))
        )
    return solvers


@pytest.mark.parametrize("axis,sign,thickness", [(0, 1, 1), (1, -1, 2), (2, 1, 3), (2, -1, 1)])
def test_a_coupled_membrane_matches(axis, sign, thickness):
    """Pushed by a source in the room, with impedance walls and nothing else moving it."""
    rigid, plug = _wall_and_plug(axis, thickness)
    faces = membrane_faces(rigid, plug, axis, sign, DX)
    _compare(rigid, [(faces, lambda s: _driver(s, faces))], source=(1, 1, 1), walls=WALLS)


@pytest.mark.parametrize("courant", [1.0, 0.8])
def test_a_prescribed_velocity_matches(courant):
    """It ends on a large value: the membrane then stops at once, and both schemes must feel it."""
    rigid, plug = _wall_and_plug(0)
    faces = membrane_faces(rigid, plug, 0, 1, DX)
    signal = np.append(_signal(), 5.0)
    _compare(rigid, [(faces, lambda s: PrescribedVelocity(signal, s.dt))], courant=courant)


def test_front_cells_on_absorbing_surfaces_match():
    """The share of a locally reacting cell is divided by 1 + a: here a is that of an outer wall for
    every back cell, plus that of a second and third wall for some."""
    rigid = _block(GRID.shape, (1, 2), (0, 13), (0, 11))
    plug = _block(GRID.shape, (1, 2), (0, 4), (0, 3))
    faces = membrane_faces(rigid, plug, 0, 1, DX)
    _, scalar = _compare(
        rigid, [(faces, lambda s: _driver(s, faces))], source=(8, 6, 5), walls=WALLS
    )
    front, back = scalar._membrane_divisors[0]
    assert np.unique(front).size > 2 and np.unique(back).size > 2 and back.min() > 1.0


def test_two_membranes_facing_the_same_cells_match():
    """One cell of air between them, which belongs to the front of one and the back of the other."""
    first, plug_1 = _wall_and_plug(0, start=4)
    second, plug_2 = _wall_and_plug(0, start=6)
    rigid = first | second
    faces = [membrane_faces(rigid, plug, 0, 1, DX) for plug in (plug_1, plug_2)]
    assert np.array_equal(faces[0].front, faces[1].back)
    membranes = [
        (faces[0], lambda s: PrescribedVelocity(_signal(), s.dt)),
        (faces[1], lambda s: _driver(s, faces[1])),
    ]
    _compare(rigid, membranes, walls=WALLS)


def test_a_folded_plug_matches():
    """Two leaves joined at one end: the cells between them are front of one, back of the other."""
    rigid = _block(GRID.shape, (4, 7), (3, 8), (4, 7))
    rigid[5, 4:8, 4:7] = False
    faces = membrane_faces(rigid, rigid, 0, 1, DX)
    assert np.intersect1d(faces.front, faces.back).size == 12
    _compare(rigid, [(faces, lambda s: _driver(s, faces))], source=(10, 6, 5))


@pytest.mark.parametrize("sign", [1, -1])
def test_a_velocity_receiver_reads_the_membrane(sign):
    """On the lower and the upper face of the plug, and on a face of the air next to it."""
    rigid, plug = _wall_and_plug(1, thickness=2)
    faces = membrane_faces(rigid, plug, 1, sign, DX)
    probes = [(_cell(4, 4, 4), 1), (_cell(4, 6, 4), 1), (_cell(4, 7, 4), 1)]
    signal = _signal()
    _, scalar = _compare(
        rigid, [(faces, lambda s: PrescribedVelocity(signal, s.dt))], steps=100, probes=probes
    )
    # Recorded before the step, like the field: one sample behind the membrane's own record.
    np.testing.assert_array_equal(scalar.recorded_velocity[0, 1:61], sign * signal)


def test_single_precision_tracks_double():
    rigid, plug = _wall_and_plug(0)
    faces = membrane_faces(rigid, plug, 0, 1, DX)
    fields = []
    for dtype in (np.float64, np.float32):
        solver = ScalarFDTD(GRID, rigid_cells=rigid, walls=WALLS, dtype=dtype)
        solver.add_membrane(faces, PrescribedVelocity(_signal(), solver.dt))
        solver.run(200)
        assert solver.p.dtype == dtype
        fields.append(solver.p)
    assert np.max(np.abs(fields[1] - fields[0])) < 1e-4 * np.max(np.abs(fields[0]))


def test_a_membrane_held_still_is_the_wall():
    """To the bit, whatever else is in the room: adding zero must not move a result."""
    rigid, plug = _wall_and_plug(0, thickness=2)
    faces = membrane_faces(rigid, plug, 0, 1, DX)
    fields = []
    for held in (True, False):
        solver = ScalarFDTD(GRID, rigid_cells=rigid, walls=WALLS)
        solver.set_initial_pressure(np.where(rigid, 0.0, _signal(rigid.size).reshape(rigid.shape)))
        if held:
            solver.add_membrane(faces, PrescribedVelocity(np.zeros(1), solver.dt))
        solver.run(50)
        fields.append(solver.p)
    np.testing.assert_array_equal(*fields)


def test_no_field_sized_array_is_added():
    rigid, plug = _wall_and_plug(0)
    arrays = []
    for with_membrane in (False, True):
        solver = ScalarFDTD(GRID, rigid_cells=rigid)
        if with_membrane:
            faces = membrane_faces(rigid, plug, 0, 1, DX)
            solver.add_membrane(faces, _driver(solver, faces))
        solver.run(2)
        big = rigid.size // 2
        arrays.append(
            {k for k, v in vars(solver).items() if isinstance(v, np.ndarray) and v.size >= big}
        )
    assert arrays[0] == arrays[1] == {"p", "p_old", "_rigid_cells"}


def test_an_open_field_matches_a_closed_room_until_the_echo():
    """The pressure-velocity scheme has no CPML. A loudspeaker box in an open field is compared with
    the same box in a room too large for its walls to answer: one cell per step is the fastest
    anything travels on this grid."""
    layer, margin, steps = 8, 12, 30
    size = 27
    runs = []
    for pad, boundary in ((0, AbsorbingBoundary.open_field(layer, 1000.0)), (margin, None)):
        n = size + 2 * pad
        a = 11 + pad
        rigid = _block((n, n, n), *[(a, a + 5)] * 3)
        rigid[tuple([slice(a + 1, a + 4)] * 3)] = False  # hollow: the back of the membrane
        plug = _block((n, n, n), (a + 4, a + 5), (a + 1, a + 4), (a + 1, a + 4))
        cls = ScalarFDTD if boundary else AcousticFDTD
        options = {"absorbing_boundary": boundary} if boundary else {}
        solver = cls(Grid(dx=DX, nx=n, ny=n, nz=n), rigid_cells=rigid, **options)
        faces = membrane_faces(rigid, plug, 0, 1, DX)
        # Smooth, so that the layer absorbs it.
        t = np.arange(steps)
        number = solver.add_membrane(
            faces, PrescribedVelocity(np.exp(-(((t - 9) / 3.0) ** 2)), solver.dt)
        )
        solver.run(steps)
        inner = tuple([slice(layer + pad, size - layer + pad)] * 3)
        runs.append((solver.p[inner], solver.recorded_membrane(number).force))
    # What is left is the echo of an 8-cell layer: 1.3e-3 for the field, 0.9e-3 for the force.
    for opened, room in zip(*runs, strict=True):
        assert np.max(np.abs(opened - room)) < 3e-3 * np.max(np.abs(room))


def test_refusals():
    rigid, plug = _wall_and_plug(0)
    faces = membrane_faces(rigid, plug, 0, 1, DX)

    def add(message, solver, faces=faces, dt=None):
        with pytest.raises(ValueError, match=message):
            solver.add_membrane(faces, MassSpringDamper(1.0, 0.0, 0.0, dt or solver.dt))

    # What this scheme adds.
    add("air_absorption", ScalarFDTD(GRID, rigid_cells=rigid, air_absorption=AirAbsorption()))
    # The front cells are at x = 5: a layer of 4 leaves them, and the plug at x = 4, outside.
    x_only = ((0, 0),)
    for thickness, refused in ((4, False), (5, True)):
        solver = ScalarFDTD(
            GRID, rigid_cells=rigid, absorbing_boundary=AbsorbingBoundary(thickness, faces=x_only)
        )
        if refused:
            add("absorbing shell", solver)
    xi = np.where(plug, 0.5, 0.0)
    add("obstacle_admittance", ScalarFDTD(GRID, rigid_cells=rigid, obstacle_admittance=xi))
    # The wall around the plug may absorb.
    around = ScalarFDTD(GRID, rigid_cells=rigid, obstacle_admittance=0.5 - xi)
    around.add_membrane(faces, MassSpringDamper(1.0, 0.0, 0.0, around.dt))

    # What it shares with the first-order scheme: one of each, test_membrane.py has them all.
    solver = ScalarFDTD(GRID, rigid_cells=rigid)
    add("dt=solver.dt", solver, dt=0.5 * solver.dt)
    add("rigid_cells", ScalarFDTD(GRID))
    small = membrane_faces(rigid[:-1], plug[:-1], 0, 1, DX)
    add("rigid_cells", solver, faces=small)
    light = MassSpringDamper(1e-6, 0.0, 0.0, solver.dt)
    with pytest.raises(ValueError, match="moving mass"):
        solver.add_membrane(faces, light)
    solver.step()
    add("before the first step", solver)
