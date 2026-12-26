"""Rigid obstacles and membranes in the PyTorch backend.

On the CPU in fp64 it must give the bits of the NumPy reference: the fields, the receivers, and the
force, velocity and channels of each membrane. The GPU has fp32 only, so there the comparison is
approximate and proves nothing about exactness. The geometries are those of
``test_scalar_membrane.py``.
"""

import numpy as np
import pytest
from test_scalar_membrane import DX, GRID, WALLS, _block, _cell, _driver, _signal, _wall_and_plug

from ac_fdtd.air import AirAbsorption
from ac_fdtd.boundaries import AbsorbingLayer
from ac_fdtd.membrane import MassSpringDamper, PrescribedVelocity, membrane_faces
from ac_fdtd.scheme import AcousticFDTD

torch = pytest.importorskip("torch")

from ac_fdtd.torch_backend import TorchAcousticFDTD, available_devices  # noqa: E402

needs_mps = pytest.mark.skipif("mps" not in available_devices(), reason="no MPS device")

OPTIONS = {
    "walls": {"walls": WALLS},
    "walls and air": {"walls": WALLS, "air_absorption": AirAbsorption()},
    "walls and layer": {"walls": WALLS, "absorbing_layer": AbsorbingLayer(thickness=2)},
}


def _torch(grid, dtype=torch.float64, **options):
    return TorchAcousticFDTD(grid, dtype=dtype, **options)


def _build(make, rigid, membranes=(), **options):
    """A solver with two sources, one of them in a corner, three receivers and ``membranes``."""
    solver = make(GRID, rigid_cells=rigid, **options)
    for faces, build in membranes:
        solver.add_membrane(faces, build(solver))
    solver.add_volume_source(_cell(1, 1, 1), 100.0 * _signal())
    solver.add_volume_source(_cell(8, 8, 8), 50.0 * _signal(seed=1))
    for cell in ((0, 0, 0), (2, 5, 5), (12, 4, 5)):
        solver.add_pressure_receiver(_cell(*cell))
    return solver


def _assert_same(got, expected):
    np.testing.assert_array_equal(got.p.numpy(), expected.p)
    np.testing.assert_array_equal(got.recorded_pressure, expected.recorded_pressure)
    for ours, theirs in zip(got.velocity, expected.velocity, strict=True):
        np.testing.assert_array_equal(ours.numpy(), theirs)
    assert got.energy() == pytest.approx(expected.energy(), rel=1e-12)
    for number in range(len(expected._membranes)):
        ours, theirs = got.recorded_membrane(number), expected.recorded_membrane(number)
        assert np.max(np.abs(theirs.velocity)) > 0.0
        np.testing.assert_array_equal(ours.force, theirs.force)
        np.testing.assert_array_equal(ours.velocity, theirs.velocity)
        assert ours.driver.keys() == theirs.driver.keys()
        for name in theirs.driver:
            np.testing.assert_array_equal(ours.driver[name], theirs.driver[name])


@pytest.mark.parametrize("name", OPTIONS)
def test_the_mask_matches(name):
    """Solids everywhere, some on a source, so that a wrong face index is wrong somewhere."""
    rigid = np.random.default_rng(4).random(GRID.shape) < 0.15
    rigid[8, 8, 8] = True
    initial = np.where(rigid, 0.0, _signal(rigid.size).reshape(rigid.shape))
    expected, got = (_build(make, rigid, **OPTIONS[name]) for make in (AcousticFDTD, _torch))
    expected.p[:] = initial
    got.p.copy_(torch.as_tensor(initial))
    expected.run(200)
    got.run(200)
    _assert_same(got, expected)
    assert np.all(got.p.numpy()[rigid] == 0.0)


def test_the_mask_shape_is_checked():
    with pytest.raises(ValueError, match="does not match the grid"):
        TorchAcousticFDTD(GRID, rigid_cells=np.zeros((3, 3, 3), dtype=bool))


@pytest.mark.parametrize("name", OPTIONS)
@pytest.mark.parametrize("axis,sign,thickness", [(0, 1, 1), (1, -1, 2), (2, 1, 3), (2, -1, 1)])
def test_a_coupled_membrane_matches(axis, sign, thickness, name):
    rigid, plug = _wall_and_plug(axis, thickness)
    faces = membrane_faces(rigid, plug, axis, sign, DX)
    membranes = [(faces, lambda s: _driver(s, faces))]
    expected, got = (
        _build(make, rigid, membranes, **OPTIONS[name]) for make in (AcousticFDTD, _torch)
    )
    expected.run(300)
    for steps in (1, 99, 0, 200):
        got.run(steps)
    _assert_same(got, expected)


def _three_membranes():
    """Two that face each other over one cell of air, and a folded one, front and back of which
    share cells, against impedance walls."""
    first, plug_1 = _wall_and_plug(0, start=4)
    second, plug_2 = _wall_and_plug(0, start=6)
    folded = _block(GRID.shape, (10, 13), (0, 5), (0, 3))
    folded[11, 1:5, 0:3] = False
    rigid = first | second | folded
    faces = [membrane_faces(rigid, plug, 0, 1, DX) for plug in (plug_1, plug_2, folded)]
    assert np.intersect1d(faces[2].front, faces[2].back).size
    return rigid, [
        (faces[0], lambda s: PrescribedVelocity(_signal(), s.dt)),
        (faces[1], lambda s: _driver(s, faces[1])),
        (faces[2], lambda s: _driver(s, faces[2], ratio=2.0)),
    ]


def test_three_membranes_match():
    """One vector of pressures comes back for all of them: each must read its own part."""
    rigid, membranes = _three_membranes()
    expected, got = (_build(make, rigid, membranes, walls=WALLS) for make in (AcousticFDTD, _torch))
    expected.run(300)
    got.run(300)
    _assert_same(got, expected)


@pytest.mark.parametrize("device", ["cpu", pytest.param("mps", marks=needs_mps)])
def test_single_precision_is_close(device):
    """Approximate by nature: fp32 on both sides, and the operations of another library."""
    rigid, membranes = _three_membranes()
    expected = _build(AcousticFDTD, rigid, membranes, walls=WALLS)
    got = _build(_torch, rigid, membranes, walls=WALLS, dtype=torch.float32, device=device)
    expected.run(200)
    got.run(200)
    peak = np.max(np.abs(expected.recorded_pressure))
    assert np.max(np.abs(got.p.cpu().numpy() - expected.p)) < 1e-5 * peak
    assert got.energy() == pytest.approx(expected.energy(), rel=1e-4)
    for number in range(3):
        ours, theirs = (s.recorded_membrane(number).velocity for s in (got, expected))
        assert np.max(np.abs(ours - theirs)) < 1e-5 * np.max(np.abs(theirs))


def test_a_driver_that_raises_leaves_a_usable_solver():
    """The seven steps before the error are all there, and nothing after them."""

    class Failing:
        moving_mass = 1.0

        def step(self, force):
            if solver.step_index == 7:
                raise RuntimeError("the coil burnt")
            return 0.01

    rigid, plug = _wall_and_plug(0)
    faces = membrane_faces(rigid, plug, 0, 1, DX)
    solver = _build(_torch, rigid, [(faces, lambda s: Failing())])
    with pytest.raises(RuntimeError, match="burnt"):
        solver.run(20)
    whole = _build(AcousticFDTD, rigid, [(faces, lambda s: PrescribedVelocity([0.01] * 7, s.dt))])
    whole.run(7)
    assert solver.step_index == 7
    _assert_same(solver, whole)


def test_refusals():
    """One of each kind: the checks are the reference's own code."""
    rigid, plug = _wall_and_plug(0)
    faces = membrane_faces(rigid, plug, 0, 1, DX)
    solver = _torch(GRID, rigid_cells=rigid)

    def driver(dt=solver.dt, mass=1.0):
        return MassSpringDamper(mass, 0.0, 0.0, dt)

    with pytest.raises(ValueError, match="dt=solver.dt"):
        solver.add_membrane(faces, driver(dt=0.5 * solver.dt))
    with pytest.raises(ValueError, match="moving mass"):
        solver.add_membrane(faces, driver(mass=1e-6))
    with pytest.raises(ValueError, match="rigid_cells"):
        _torch(GRID).add_membrane(faces, driver())
    solver.run(1)
    with pytest.raises(ValueError, match="before the first step"):
        solver.add_membrane(faces, driver())
    # A refused membrane leaves nothing behind.
    assert solver._membrane_cells.numel() == 0 and not solver._membrane_faces
