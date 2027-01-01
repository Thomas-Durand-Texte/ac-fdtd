"""Absorbing masked surfaces in the pressure-only 3D scheme: T008 with one more axis.

A solid cell of normalised admittance ``xi`` makes each of its faces that borders a fluid cell a
locally-reacting surface, ``v.n = xi p``. The fluid cell behind such a face already uses the closed
(Neumann) flux there; it now also carries the three-level wall term of the outer walls,

    (1 + a) p^{n+1} = 2 p^n - (1 - a) p^{n-1} + lam^2 L(p^n),
    a = (c dt / 2 dx) * (sum of xi over its absorbing solid neighbours + its outer-wall xi),

so the oracles are the 2D ones (``tests/test_scalar2d_absorbing_mask.py``): that update on one step;
the discrete energy identity it implies; and the fact that the fluid in front of an absorbing solid
slab obeys exactly the equations of a box whose outer wall has the same ``xi``.
"""

import numpy as np
import pytest

from ac_fdtd.air import AirAbsorption
from ac_fdtd.boundaries import WallAdmittances, admittance_from_absorption
from ac_fdtd.cpml import AbsorbingBoundary
from ac_fdtd.grid import Grid
from ac_fdtd.scalar import ScalarFDTD

DX = 0.05
# Three different counts, so a swapped axis cannot pass by symmetry.
GRID = Grid(dx=DX, nx=15, ny=13, nz=11)
PAD = 3  # thickness, in cells, of the solid slab that stands in for an outer wall
AXES = (0, 1, 2)


def _lower(axis: int) -> tuple[slice, ...]:
    return tuple(slice(None, -1) if a == axis else slice(None) for a in AXES)


def _upper(axis: int) -> tuple[slice, ...]:
    return tuple(slice(1, None) if a == axis else slice(None) for a in AXES)


def _ricker(n: int, centre: float = 30.0, width: float = 8.0) -> np.ndarray:
    t = (np.arange(n) - centre) / width
    return (1.0 - 0.5 * t**2) * np.exp(-(t**2) / 2.0)


def _max_rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-30))


def _cell(i: int, j: int, k: int) -> tuple[float, float, float]:
    """Centre of cell (i, j, k), so the point -> cell mapping is never in doubt."""
    return ((i + 0.5) * DX, (j + 0.5) * DX, (k + 0.5) * DX)


def _laplacian(p: np.ndarray, solid: np.ndarray) -> np.ndarray:
    """Independent masked-flux Laplacian: Neumann outer walls, closed faces next to a solid."""
    lap = np.zeros_like(p)
    for axis in AXES:
        flux = (p[_upper(axis)] - p[_lower(axis)]) * ~(solid[_upper(axis)] | solid[_lower(axis)])
        lap[_lower(axis)] += flux
        lap[_upper(axis)] -= flux
    return lap


def _summed_neighbour_admittance(solid: np.ndarray, xi: np.ndarray) -> np.ndarray:
    """Per fluid cell, the sum of ``xi`` over its in-domain solid 6-neighbours (0 on solids)."""
    weight = np.where(solid, xi, 0.0)
    total = np.zeros(solid.shape)
    for axis in AXES:
        total[_lower(axis)] += weight[_upper(axis)]
        total[_upper(axis)] += weight[_lower(axis)]
    return np.where(solid, 0.0, total)


def _outer_admittance(shape: tuple[int, ...], walls: WallAdmittances) -> np.ndarray:
    total = np.zeros(shape)
    total[0, :, :] += walls.x_min
    total[-1, :, :] += walls.x_max
    total[:, 0, :] += walls.y_min
    total[:, -1, :] += walls.y_max
    total[:, :, 0] += walls.z_min
    total[:, :, -1] += walls.z_max
    return total


def _notched_obstacles() -> tuple[np.ndarray, np.ndarray]:
    """Solids exercising every case: a fluid cell with five absorbing faces of different xi and
    one rigid face; a thick absorbing block (solid-solid faces must not count); an absorbing solid
    whose fluid neighbour sits on the absorbing x_min wall; a rigid-only block."""
    solid = np.zeros(GRID.shape, dtype=bool)
    xi = np.zeros(GRID.shape)
    notch = {
        (6, 5, 5): 0.3,
        (8, 5, 5): 1.5,
        (7, 4, 5): 2.0,
        (7, 6, 5): 0.4,
        (7, 5, 4): 0.8,
        (7, 5, 6): 0.0,  # the rigid face
    }
    for cell, value in notch.items():
        solid[cell] = True
        xi[cell] = value  # fluid cell (7, 5, 5) is the notch
    solid[10:13, 8:11, 2:5] = True
    xi[10:13, 8:11, 2:5] = 0.9
    solid[1, 3, 7] = True
    xi[1, 3, 7] = 0.7  # its neighbour (0, 3, 7) is on the x_min wall
    solid[2:4, 9:11, 7:9] = True  # rigid: xi stays 0
    return solid, xi


# -- None / zero is today's rigid mask, bit for bit --------------------------------------------
def test_none_and_all_zero_admittance_are_bit_identical_to_the_rigid_mask():
    solid, _ = _notched_obstacles()
    walls = WallAdmittances(x_min=0.4, y_min=0.2, y_max=1.0, z_max=0.3)
    field = np.random.default_rng(3).standard_normal(GRID.shape) * ~solid
    signal = _ricker(100)

    def run(**kwargs) -> np.ndarray:
        solver = ScalarFDTD(GRID, walls=walls, rigid_cells=solid, **kwargs)
        solver.set_initial_pressure(field)
        solver.add_volume_source(_cell(11, 4, 8), signal)
        solver.run(100)
        return solver.p

    rigid = run()
    np.testing.assert_array_equal(run(obstacle_admittance=None), rigid)
    np.testing.assert_array_equal(run(obstacle_admittance=np.zeros(GRID.shape)), rigid)


def test_values_at_fluid_cells_are_ignored():
    solid, xi = _notched_obstacles()
    noisy = xi.copy()
    noisy[~solid] = -5.0  # read only at solid cells: even an invalid value is ignored there
    noisy[0, 0, 0] = np.nan

    def run(admittance: np.ndarray) -> np.ndarray:
        solver = ScalarFDTD(GRID, rigid_cells=solid, obstacle_admittance=admittance)
        solver.set_initial_pressure(np.random.default_rng(4).standard_normal(GRID.shape) * ~solid)
        solver.run(30)
        return solver.p

    np.testing.assert_array_equal(run(noisy), run(xi))


# -- the update itself, one step, from a moving state -----------------------------------------
def test_one_step_is_the_three_level_wall_relation_with_summed_face_coefficients():
    solid, xi = _notched_obstacles()
    walls = WallAdmittances(x_min=0.4, z_min=0.1)
    solver = ScalarFDTD(GRID, walls=walls, rigid_cells=solid, obstacle_admittance=xi)
    rng = np.random.default_rng(5)
    p = rng.standard_normal(GRID.shape) * ~solid
    p_old = rng.standard_normal(GRID.shape) * ~solid
    solver.step()  # in silence: the first step has another relation at the walls
    solver.p[:] = p
    solver.p_old[:] = p_old

    s = solver.medium.sound_speed * solver.dt / (2.0 * DX)
    lam2 = (solver.medium.sound_speed * solver.dt / DX) ** 2
    a = s * (_summed_neighbour_admittance(solid, xi) + _outer_admittance(GRID.shape, walls))
    assert a[7, 5, 5] == pytest.approx(s * (0.3 + 1.5 + 2.0 + 0.4 + 0.8))  # own bookkeeping
    expected = (2.0 * p - (1.0 - a) * p_old + lam2 * _laplacian(p, solid)) / (1.0 + a)
    expected[solid] = 0.0

    solver.step()
    np.testing.assert_allclose(solver.p, expected, rtol=1e-13, atol=1e-13)
    assert np.all(solver.p[solid] == 0.0)


# -- energy: the scheme's discrete energy can only decrease -----------------------------------
def _energy(p: np.ndarray, p_old: np.ndarray, solid: np.ndarray, lam2: float) -> float:
    """``E^{n-1/2} = |p^n - p^{n-1}|^2 - lam^2 <L p^n, p^{n-1}>``, conserved when lossless."""
    return float(np.sum((p - p_old) ** 2) - lam2 * np.sum(_laplacian(p, solid) * p_old))


@pytest.mark.parametrize("value", [0.0, 0.2, 1.0, 1e3])
def test_energy_follows_the_dissipation_identity_and_never_grows(value):
    solid = np.zeros(GRID.shape, dtype=bool)
    solid[5:8, 3:10, 2:9] = True
    solid[11, 2:6, 3:8] = True
    xi = np.where(solid, value, 0.0)
    xi[11, 2:6, 3:8] = 0.0  # one rigid plate next to the absorbing block

    solver = ScalarFDTD(GRID, rigid_cells=solid, obstacle_admittance=xi)
    solver.set_initial_pressure(np.random.default_rng(6).standard_normal(GRID.shape) * ~solid)
    s = solver.medium.sound_speed * solver.dt / (2.0 * DX)
    lam2 = (solver.medium.sound_speed * solver.dt / DX) ** 2
    a = s * _summed_neighbour_admittance(solid, xi)

    solver.step()  # the identity links two steps that have both solved the wall condition
    initial = _energy(solver.p, solver.p_old, solid, lam2)
    assert initial > 0.0
    energy = initial
    for _ in range(200):
        p_before = solver.p_old.copy()  # p^{n-1}
        solver.step()
        new = _energy(solver.p, solver.p_old, solid, lam2)
        loss = float(np.sum(a * (solver.p - p_before) ** 2))
        assert new - energy == pytest.approx(-loss, abs=1e-11 * initial)
        assert new <= energy + 1e-12 * initial
        energy = new
    if value == 0.0:
        assert abs(energy - initial) < 1e-10 * initial  # rigid: lossless
    else:
        assert energy < 0.99 * initial  # an absorbing surface actually absorbs


# -- an absorbing solid slab is the outer locally-reacting wall of the same xi -----------------
def _padded(side: str) -> tuple[Grid, np.ndarray, tuple[slice, ...], list[int]]:
    """A grid with PAD solid cells beyond ``side``: its solid mask, the fluid slice, the offset."""
    axis = "xyz".index(side[0])
    high = side.endswith("max")
    shape = list(GRID.shape)
    shape[axis] += PAD
    padded = Grid(dx=DX, nx=shape[0], ny=shape[1], nz=shape[2])
    fluid = [slice(None)] * 3
    fluid[axis] = slice(0, GRID.shape[axis]) if high else slice(PAD, None)
    solid = np.ones(padded.shape, dtype=bool)
    solid[tuple(fluid)] = False
    offset = [0, 0, 0]
    offset[axis] = 0 if high else PAD
    return padded, solid, tuple(fluid), offset


@pytest.mark.parametrize("side", ["x_max", "y_min", "z_max"])
@pytest.mark.parametrize("absorption", [0.3, 1.0])
def test_absorbing_slab_equals_the_outer_wall(side, absorption):
    """The fluid in front of a solid slab of admittance xi follows the same equations as a box
    whose ``side`` wall has that xi. The other walls absorb too, so the slab's edge cells also sum
    an outer-wall term."""
    xi = admittance_from_absorption(absorption) if absorption < 1.0 else 1.0
    other = {"x_min": 0.25, "x_max": 0.0, "y_min": 0.5, "y_max": 0.1, "z_min": 0.0, "z_max": 0.3}
    padded, solid, fluid, offset = _padded(side)
    reference = ScalarFDTD(GRID, walls=WallAdmittances(**{**other, side: xi}))
    masked = ScalarFDTD(
        padded,
        walls=WallAdmittances(**{**other, side: 0.0}),
        rigid_cells=solid,
        obstacle_admittance=np.where(solid, xi, 0.0),
    )

    def shifted(i: int, j: int, k: int) -> tuple[float, float, float]:
        return _cell(i + offset[0], j + offset[1], k + offset[2])

    signal = _ricker(250)
    receivers = [(13, 6, 5), (14, 1, 10), (2, 12, 0), (7, 0, 9), (0, 0, 0)]
    reference.add_volume_source(_cell(9, 5, 4), signal)
    masked.add_volume_source(shifted(9, 5, 4), signal)
    for cell in receivers:
        reference.add_pressure_receiver(_cell(*cell))
        masked.add_pressure_receiver(shifted(*cell))

    reference.run(250)
    masked.run(250)
    assert np.max(np.abs(reference.p)) > 0.0
    assert _max_rel(masked.p[fluid], reference.p) < 1e-12
    assert _max_rel(masked.recorded_pressure, reference.recorded_pressure) < 1e-12
    assert np.all(masked.p[solid] == 0.0)


def test_driven_mixed_rigid_and_absorbing_obstacle():
    """A rigid interior block plus an absorbing slab on x_max equals the rigid block alone in a
    box with an absorbing x_max wall: the mask mixes rigid and absorbing solids correctly."""
    xi = 0.6
    block = np.zeros(GRID.shape, dtype=bool)
    block[7:9, 3:10, 2:8] = True
    reference = ScalarFDTD(GRID, walls=WallAdmittances(x_max=xi), rigid_cells=block)

    padded, slab, _, _ = _padded("x_max")
    solid = slab.copy()
    solid[: GRID.nx][block] = True
    admittance = np.where(slab, xi, 0.0)  # the block stays rigid
    masked = ScalarFDTD(padded, rigid_cells=solid, obstacle_admittance=admittance)

    signal = _ricker(300)
    for solver in (reference, masked):
        solver.add_volume_source(_cell(3, 6, 5), signal)
        solver.add_pressure_receiver(_cell(12, 6, 5))  # between the block and the slab
        solver.add_pressure_receiver(_cell(10, 6, 4))  # in the block's shadow
    reference.run(300)
    masked.run(300)
    assert _max_rel(masked.p[: GRID.nx], reference.p) < 1e-12
    assert _max_rel(masked.recorded_pressure, reference.recorded_pressure) < 1e-12

    # and the absorbing slab is not a rigid one: making it rigid changes the field
    rigid = ScalarFDTD(padded, rigid_cells=solid)
    rigid.add_volume_source(_cell(3, 6, 5), signal)
    rigid.run(300)
    assert _max_rel(masked.p, rigid.p) > 1e-2


def test_absorbing_slab_equals_the_outer_wall_with_air_absorption():
    """The merged wall cells go through the air-absorption update like the outer walls' do."""
    air = AirAbsorption(temperature=20.0, relative_humidity=50.0)
    xi = 0.4
    padded, solid, fluid, _ = _padded("x_max")
    reference = ScalarFDTD(GRID, walls=WallAdmittances(x_max=xi), air_absorption=air)
    masked = ScalarFDTD(
        padded, rigid_cells=solid, obstacle_admittance=np.where(solid, xi, 0.0), air_absorption=air
    )
    signal = _ricker(200)
    for solver in (reference, masked):
        solver.add_volume_source(_cell(9, 5, 4), signal)
        solver.run(200)
    assert np.max(np.abs(reference.p)) > 0.0
    assert _max_rel(masked.p[fluid], reference.p) < 1e-12


# -- combined with the CPML open boundary ------------------------------------------------------
def test_absorbing_obstacle_inside_a_cpml_box_is_stable_and_decays():
    grid = Grid(dx=DX, nx=30, ny=26, nz=22)
    solid = np.zeros(grid.shape, dtype=bool)
    solid[13:17, 9:17, 7:15] = True
    solid[20, 8:18, 6:16] = True
    xi = np.zeros(grid.shape)
    xi[13:17, 9:17, 7:15] = 2.0
    xi[20, 8:18, 6:16] = 0.5
    solver = ScalarFDTD(
        grid,
        rigid_cells=solid,
        obstacle_admittance=xi,
        absorbing_boundary=AbsorbingBoundary(thickness=6),
    )
    solver.add_volume_source(_cell(9, 13, 11), _ricker(80))
    peak = 0.0
    for _ in range(800):
        solver.step()
        assert np.all(np.isfinite(solver.p))
        peak = max(peak, float(np.max(np.abs(solver.p))))
    assert peak > 0.0
    assert np.max(np.abs(solver.p)) < 1e-3 * peak
    assert np.all(solver.p[solid] == 0.0)


# -- input checking ------------------------------------------------------------------------------
def test_admittance_shape_must_match_the_grid():
    solid = np.zeros(GRID.shape, dtype=bool)
    solid[5, 5, 5] = True
    with pytest.raises(ValueError, match="does not match the grid"):
        ScalarFDTD(GRID, rigid_cells=solid, obstacle_admittance=np.zeros((3, 3, 3)))


def test_admittance_without_a_solid_mask_is_rejected():
    with pytest.raises(ValueError, match="rigid_cells"):
        ScalarFDTD(GRID, obstacle_admittance=np.zeros(GRID.shape))


@pytest.mark.parametrize("bad", [-0.1, np.nan, np.inf])
def test_negative_or_non_finite_admittance_at_a_solid_cell_is_rejected(bad):
    solid = np.zeros(GRID.shape, dtype=bool)
    solid[5:8, 5:8, 5:8] = True
    xi = np.where(solid, 0.5, 0.0)
    xi[6, 6, 6] = bad
    with pytest.raises(ValueError, match="admittance"):
        ScalarFDTD(GRID, rigid_cells=solid, obstacle_admittance=xi)
