"""A rigid piston in the 3D pressure-velocity scheme: exact energy exchange with the air, stability
against its mass, and the refusals that keep a wrong time step or geometry from running.
"""

import math

import numpy as np
import pytest

from ac_fdtd.grid import Grid
from ac_fdtd.membrane import (
    MassSpringDamper,
    PrescribedVelocity,
    membrane_faces,
    membrane_force,
)
from ac_fdtd.scheme import AcousticFDTD

DX = 0.05
GRID = Grid(dx=DX, nx=13, ny=11, nz=10)


def _masks(axis: int, thickness: int = 1, width: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """A wall across the whole room, so two closed cavities, and a square plug through it."""
    rigid = np.zeros(GRID.shape, dtype=bool)
    wall = [slice(None)] * 3
    wall[axis] = slice(4, 4 + thickness)
    rigid[tuple(wall)] = True
    plug = np.zeros(GRID.shape, dtype=bool)
    hole = [slice(3, 3 + width)] * 3
    hole[axis] = wall[axis]
    plug[tuple(hole)] = True
    return rigid, plug


def _room(axis=0, sign=1, thickness=1, width=3, noise=True, **options):
    rigid, plug = _masks(axis, thickness, width)
    solver = AcousticFDTD(GRID, rigid_cells=rigid, **options)
    if noise:
        solver.p[:] = np.random.default_rng(1).standard_normal(GRID.shape)
        solver.p[rigid] = 0.0
    return solver, membrane_faces(rigid, plug, axis, sign, DX)


def _air_mass(solver, faces) -> float:
    return solver.medium.density * DX * faces.area


def _force(solver, faces) -> float:
    return membrane_force(solver.p.ravel(), faces)


class _Unchecked(MassSpringDamper):
    """Hides its mass from the stability check, to run where the check refuses to go."""

    moving_mass = math.inf


# -- the geometry ----------------------------------------------------------------------------------


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("sign", [1, -1])
def test_faces_of_a_two_cell_plug(axis, sign):
    rigid, plug = _masks(axis, thickness=2)
    faces = membrane_faces(rigid, plug, axis, sign, DX)
    above, below = (
        np.unravel_index(i, GRID.shape)[axis] for i in (faces.front, faces.back)[::sign]
    )
    assert set(above) == {6} and set(below) == {3}
    assert faces.front.size == faces.back.size == 9
    assert faces.area == pytest.approx(9 * DX**2, rel=1e-15)
    planes = np.unravel_index(faces.faces, GRID.velocity_shape(axis))[axis]
    assert sorted(planes) == [4] * 9 + [6] * 9


def test_force_sign_and_value():
    solver, faces = _room(noise=False)
    solver.p.reshape(-1)[faces.front] = 3.0
    solver.p.reshape(-1)[faces.back] = 1.0
    assert _force(solver, faces) == pytest.approx(-2.0 * faces.area, rel=1e-15)


def test_geometry_refusals():
    rigid, plug = _masks(0)
    with pytest.raises(ValueError, match="must be solid"):
        membrane_faces(np.zeros_like(rigid), plug, 0, 1, DX)
    with pytest.raises(ValueError, match="empty"):
        membrane_faces(rigid, np.zeros_like(plug), 0, 1, DX)
    with pytest.raises(ValueError, match="normal_sign"):
        membrane_faces(rigid, plug, 0, 0, DX)
    with pytest.raises(ValueError, match="axis"):
        membrane_faces(rigid, plug, 3, 1, DX)
    with pytest.raises(ValueError, match="must match"):
        membrane_faces(rigid, plug[1:], 0, 1, DX)
    covered = rigid.copy()
    covered[5, 4, 4] = True
    with pytest.raises(ValueError, match="front of the plug is covered"):
        membrane_faces(covered, plug, 0, 1, DX)
    with pytest.raises(ValueError, match="back of the plug is covered"):
        membrane_faces(covered, plug, 0, -1, DX)
    edge = np.zeros_like(rigid)
    edge[0, 4, 4] = True
    with pytest.raises(ValueError, match="back of the plug is against the domain boundary"):
        membrane_faces(edge, edge, 0, 1, DX)


# -- the time step ---------------------------------------------------------------------------------


@pytest.mark.parametrize("factor", [2.0, 0.5, 1.0 + 1e-6])
def test_a_driver_built_for_another_dt_is_refused(factor):
    solver, faces = _room()
    for driver in (
        MassSpringDamper(1.0, 10.0, 0.0, dt=factor * solver.dt),
        PrescribedVelocity(np.ones(3), dt=factor * solver.dt),
    ):
        with pytest.raises(ValueError, match="dt=solver.dt"):
            solver.add_membrane(faces, driver)


def test_a_driver_without_dt_is_accepted():
    """The minimal protocol, and the documented hole in the check: nothing to compare."""

    class Minimal:
        moving_mass = 1.0

        def step(self, force):
            return 0.25

    solver, faces = _room(noise=False)
    number = solver.add_membrane(faces, Minimal())
    solver.run(2)
    record = solver.recorded_membrane(number)
    assert record.velocity.tolist() == [0.25, 0.25] and record.driver == {}


# -- energy ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("axis,sign,thickness", [(0, 1, 1), (1, -1, 2), (2, 1, 3)])
def test_prescribed_velocity_does_the_work_the_air_gains(axis, sign, thickness):
    solver, faces = _room(axis, sign, thickness)
    signal = np.random.default_rng(2).standard_normal(150) * 1e-2
    number = solver.add_membrane(faces, PrescribedVelocity(signal, solver.dt))
    energy, force = [solver.energy()], [_force(solver, faces)]
    for _ in range(200):  # past the end of the signal: then at rest, and no more work
        solver.step()
        energy.append(solver.energy())
        force.append(_force(solver, faces))
    record = solver.recorded_membrane(number)
    np.testing.assert_array_equal(record.velocity, np.append(signal, np.zeros(50)))
    np.testing.assert_array_equal(record.force, force[:-1])
    work = -solver.dt * record.velocity * 0.5 * np.add(force[1:], force[:-1])
    assert np.max(np.abs(work)) > 1e-4 * energy[0]  # the test means something
    np.testing.assert_allclose(np.diff(energy), work, rtol=0, atol=1e-12 * max(energy))


@pytest.mark.parametrize("ratio", [1.0, 5.0, 100.0])
def test_energy_is_conserved_with_a_mass_and_a_spring(ratio):
    solver, faces = _room(thickness=2)
    mass = ratio * 1.01 * _air_mass(solver, faces)
    driver = MassSpringDamper(mass, mass * (0.02 / solver.dt) ** 2, 0.0, solver.dt)
    solver.add_membrane(faces, driver)
    initial = solver.energy() + driver.energy(_force(solver, faces))
    exchanged = 0.0
    for _ in range(100):
        solver.run(100)
        mechanical = driver.energy(_force(solver, faces))
        exchanged = max(exchanged, mechanical)
        assert abs(solver.energy() + mechanical - initial) < 1e-11 * initial
    assert exchanged > 1e-4 * initial  # the membrane did take part


def test_a_damped_membrane_never_gives_energy_back():
    """On the energy at half steps, v^{n+1/2}, p^n and p^{n+1}, where the damper takes exactly
    ``dt * R * mean(u)^2`` per step. ``energy()`` pairs its instants differently and its sum with
    the driver's may rise for a step, with nothing wrong."""
    solver, faces = _room()
    mass, dt = 5.0 * _air_mass(solver, faces), solver.dt
    driver = MassSpringDamper(mass, mass * (0.05 / dt) ** 2, 0.1 * mass / dt, dt)
    solver.add_membrane(faces, driver)
    medium, volume = solver.medium, DX**3

    def advance() -> tuple[float, float]:
        p, x, u = solver.p.copy(), driver.x, driver.u
        solver.step()
        kinetic = sum(float(np.sum(v**2)) for v in solver.velocity)
        kinetic -= faces.faces.size * driver.u**2  # the membrane's faces are not air
        air = 0.5 * medium.density * kinetic
        air += float(np.sum(p * solver.p)) / (2.0 * medium.density * medium.sound_speed**2)
        spring = 0.5 * driver.stiffness * x * driver.x
        return volume * air + 0.5 * mass * driver.u**2 + spring, 0.5 * (u + driver.u)

    initial, _ = energy, _ = advance()
    for _ in range(2000):
        new, mean_velocity = advance()
        lost = dt * driver.resistance * mean_velocity**2
        assert abs(energy - new - lost) < 1e-12 * initial
        energy = new
    assert energy < 0.99 * initial  # the damper did take part


# -- stability -------------------------------------------------------------------------------------


def _grows(ratio: float, width: int) -> bool:
    solver, faces = _room(width=width)
    solver.add_membrane(faces, _Unchecked(ratio * _air_mass(solver, faces), 0.0, 0.0, solver.dt))
    solver.run(1500)
    # A stable run keeps the rms of its initial noise, up to a small factor.
    return not np.max(np.abs(solver.p)) < 100.0


@pytest.mark.filterwarnings("ignore:overflow", "ignore:invalid")
@pytest.mark.parametrize("width", [1, 3])
def test_stable_from_the_mass_of_one_air_cell(width):
    """Sufficient at any size; a lighter membrane does end up unstable."""
    assert not any(_grows(ratio, width) for ratio in (1.0, 2.0, 10.0, 100.0))
    assert _grows(0.05, width)


def test_a_membrane_lighter_than_one_air_cell_is_refused():
    solver, faces = _room()
    limit = _air_mass(solver, faces)
    with pytest.raises(ValueError, match="moving mass"):
        solver.add_membrane(faces, MassSpringDamper(0.99 * limit, 0.0, 0.0, solver.dt))
    # The spring counts: heavy enough on its own, but not with this resonance.
    stiff = MassSpringDamper(1.1 * limit, 1.1 * limit / solver.dt**2, 0.0, solver.dt)
    with pytest.raises(ValueError, match="moving mass"):
        solver.add_membrane(faces, stiff)
    solver.add_membrane(faces, MassSpringDamper(1.01 * limit, 0.0, 0.0, solver.dt))


# -- the solver around it --------------------------------------------------------------------------


def test_a_membrane_held_still_is_the_wall():
    held, faces = _room(thickness=2)
    held.add_membrane(faces, PrescribedVelocity(np.zeros(1), held.dt))
    wall, _ = _room(thickness=2)
    held.run(50)
    wall.run(50)
    np.testing.assert_array_equal(held.p, wall.p)


def test_direction_of_the_front():
    """Turning the front round and the signal over is the same motion."""
    signal = np.random.default_rng(3).standard_normal(40)
    fields = []
    for sign in (1, -1):
        solver, faces = _room(sign=sign, noise=False)
        solver.add_membrane(faces, PrescribedVelocity(sign * signal, solver.dt))
        solver.step()
        moved = solver.p.reshape(-1)
        assert np.all(moved[faces.front] * sign * signal[0] > 0.0)  # it compresses its front
        assert np.all(moved[faces.back] * sign * signal[0] < 0.0)
        solver.run(59)
        fields.append(solver.p)
    np.testing.assert_array_equal(*fields)


def test_two_membranes_and_their_records():
    solver, first = _room()
    rigid, plug = _masks(0, width=1)
    second = membrane_faces(rigid, np.roll(plug, 4, axis=1), 0, -1, DX)
    drivers = [MassSpringDamper(m, 0.0, 0.0, solver.dt) for m in (0.02, 0.01)]
    assert [solver.add_membrane(f, d) for f, d in zip((first, second), drivers, strict=True)] == [
        0,
        1,
    ]
    initial = solver.energy() + drivers[0].energy(_force(solver, first))
    initial += drivers[1].energy(_force(solver, second))
    solver.run(300)
    total = solver.energy() + drivers[0].energy(_force(solver, first))
    total += drivers[1].energy(_force(solver, second))
    assert abs(total - initial) < 1e-11 * initial
    for number, driver in enumerate(drivers):
        record = solver.recorded_membrane(number)
        assert record.force.size == record.velocity.size == record.driver["x"].size == 300
        assert record.velocity[-1] == driver.u and record.driver["x"][-1] == driver.x
        np.testing.assert_allclose(
            record.driver["x"], np.cumsum(record.velocity) * solver.dt, atol=1e-15
        )


def test_solver_refusals():
    solver, faces = _room()
    driver = MassSpringDamper(1.0, 0.0, 0.0, solver.dt)
    rigid, plug = _masks(0)
    with pytest.raises(ValueError, match="rigid_cells"):
        AcousticFDTD(GRID).add_membrane(faces, driver)
    with pytest.raises(ValueError, match="rigid_cells"):
        AcousticFDTD(GRID, rigid_cells=np.roll(rigid, 1, axis=0)).add_membrane(faces, driver)
    with pytest.raises(ValueError, match="another dx"):
        solver.add_membrane(membrane_faces(rigid, plug, 0, 1, 2 * DX), driver)
    solver.add_membrane(faces, driver)
    with pytest.raises(ValueError, match="already moves"):
        solver.add_membrane(faces, driver)
    with pytest.raises(ValueError, match="share a face"):
        solver.add_membrane(faces, MassSpringDamper(1.0, 0.0, 0.0, solver.dt))
    solver.step()
    with pytest.raises(ValueError, match="before the first step"):
        solver.add_membrane(faces, MassSpringDamper(1.0, 0.0, 0.0, solver.dt))
    with pytest.raises(ValueError, match="too long for this resonance"):
        MassSpringDamper(1.0, 4.0 / solver.dt**2, 0.0, solver.dt)
