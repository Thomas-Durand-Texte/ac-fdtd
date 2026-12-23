"""A rigid piston in the 3D grid: a loudspeaker membrane, driven or coupled to its own model.

The membrane is a *plug*: solid cells whose free front and back faces, normal to one axis, all move
with one velocity ``u``, positive towards the front. The solver does not know what moves it. Each
step it hands the net air force on the plug to a driver and gets the velocity back::

    F^n       = -Sd * (mean p^n on the front - mean p^n on the back)
    u^{n+1/2} = driver.step(F^n)

This is the pairing of the scheme's own air faces (``v^{n+1/2}`` from ``p^n``), so the coupling is
explicit and has no lag.

**The time step belongs to the grid, and the driver must use the same one.** ``step(force)`` does
not carry it: one call *is* one grid step. A driver built for another ``dt`` still runs, and gives a
plausible, wrong answer: its resonance and its input signal are scaled in time. So:

* Build the solver first, then the driver with ``dt=solver.dt``. Never retype the number, and build
  a new driver when ``dx``, ``courant`` or the sound speed changes, since ``dt`` follows them.
* A driver that depends on ``dt`` must expose it as an attribute ``dt``, in seconds:
  :meth:`~ac_fdtd.scheme.AcousticFDTD.add_membrane` then refuses a mismatch. Without the attribute
  **nothing can be checked**.
* A driver with substeps exposes the grid's ``dt``, not its substep.

Stability
---------
An air face obeys ``dv = dt/(rho*dx) * dp`` and the membrane ``du = dt*Sd/M * d(mean p)``: it is a
face filled with air of density ``M/(Sd*dx)``. Heavier than air, it only lowers the coupled
system's highest frequency, so ``M >= rho*dx*Sd`` keeps the scheme stable up to ``courant = 1``.
That is sufficient, not necessary: a wide membrane, which cannot follow a checkerboard, stays stable
well below. ``M`` is the moving mass *without* air load: the grid is the air load.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

import numpy as np

__all__ = [
    "MassSpringDamper",
    "MembraneDriver",
    "MembraneFaces",
    "MembraneRecord",
    "PrescribedVelocity",
    "membrane_faces",
    "membrane_force",
]


class MembraneDriver(Protocol):
    """What moves a membrane. Duck-typed: a driver need not import this package.

    Two optional members are used when they exist:

    ``dt`` (float, s)
        The **grid** time step the driver was built for. Any driver whose result depends on the
        time step must have it: it is the only way ``add_membrane`` can refuse a driver built for
        another grid (see the module's notes). Leave it out only if the time step plays no part.
    ``record()`` (returns a mapping of names to floats)
        Extra channels, such as displacement or current, read after each step.
    """

    @property
    def moving_mass(self) -> float:
        """Mass in kg, without air load; ``math.inf`` if the force does not act on the motion."""
        ...

    def step(self, force: float) -> float:
        """Advance by one grid step, from ``t_n - dt/2`` to ``t_n + dt/2``.

        Takes the force in N at ``t_n``, positive towards the front, and returns the velocity in
        m/s at ``t_n + dt/2``. Called once per grid step, starting at ``n = 0``. Holding the force
        over ``[t_n, t_{n+1}]`` instead delays it by half a step, which makes the modes of a closed
        space grow.
        """
        ...


@dataclass(frozen=True, eq=False)
class MembraneFaces:
    """Where a membrane is on the grid. Build it with :func:`membrane_faces`.

    Attributes:
        shape: Shape of the grid the indices belong to.
        axis: Axis the membrane moves along.
        normal_sign: ``+1`` if the front looks towards increasing coordinates, else ``-1``.
        front, back: Flat (C-order) indices of the fluid cells against each side.
        faces: Flat indices, in the velocity array of ``axis``, of the front faces then the back
            faces. All take the same value, ``normal_sign * u``.
        area: ``Sd`` on the grid, n * dx^2 in m^2. The force uses this area and not a datasheet's:
            energy balances only if the area that is pushed is the area that moves air.
    """

    shape: tuple[int, int, int]
    axis: int
    normal_sign: int
    front: np.ndarray
    back: np.ndarray
    faces: np.ndarray
    area: float


@dataclass(frozen=True, eq=False)
class MembraneRecord:
    """History of a membrane, one sample per step.

    ``force[n]`` is at ``n*dt`` and ``velocity[n]`` at ``(n + 1/2)*dt``. ``driver`` holds what
    ``record()`` returned right after it; the driver's documentation says at what instant.
    """

    force: np.ndarray
    velocity: np.ndarray
    driver: dict[str, np.ndarray]


def membrane_faces(
    rigid_cells: np.ndarray, plug_cells: np.ndarray, axis: int, normal_sign: int, dx: float
) -> MembraneFaces:
    """Find the moving faces of a plug.

    Args:
        rigid_cells: The solver's mask of solid cells. It includes the plug.
        plug_cells: Boolean mask of the plug, any number of cells thick. Its sides may touch the
            wall around it or be free; they carry no normal velocity.
        axis: 0, 1 or 2.
        normal_sign: ``+1`` or ``-1``, the direction of the front along ``axis``.
        dx: Grid spacing in metres.

    Raises:
        ValueError: If a front or back face is covered by a solid or by the domain boundary. Its
            two sides would then have different areas, and the plug no single ``Sd``.
    """
    rigid = np.asarray(rigid_cells, dtype=bool)
    plug = np.asarray(plug_cells, dtype=bool)
    if rigid.ndim != 3 or plug.shape != rigid.shape:
        raise ValueError(f"plug_cells {plug.shape} and rigid_cells {rigid.shape} must match, in 3D")
    if axis not in (0, 1, 2):
        raise ValueError(f"axis must be 0, 1 or 2, got {axis!r}")
    if normal_sign not in (-1, 1):
        raise ValueError(f"normal_sign must be +1 or -1, got {normal_sign!r}")
    if not (dx > 0.0 and math.isfinite(dx)):
        raise ValueError(f"dx must be finite and positive, got {dx}")
    if not plug.any():
        raise ValueError("the plug is empty")
    if np.any(plug & ~rigid):
        raise ValueError("every plug cell must be solid in rigid_cells")

    face_shape = tuple(n + (a == axis) for a, n in enumerate(rigid.shape))
    cells = np.argwhere(plug)
    sides = {}
    for direction in (normal_sign, -normal_sign):
        name = "front" if direction == normal_sign else "back"
        neighbour = cells.copy()
        neighbour[:, axis] += direction
        if np.any((neighbour[:, axis] < 0) | (neighbour[:, axis] >= rigid.shape[axis])):
            raise ValueError(f"the {name} of the plug is against the domain boundary")
        outer = ~plug[tuple(neighbour.T)]  # the other cells are inside the plug
        neighbour = neighbour[outer]
        if rigid[tuple(neighbour.T)].any():
            raise ValueError(f"the {name} of the plug is covered by a solid")
        # Face i lies between cells i-1 and i, so it has the index of the upper of the two.
        face = np.maximum(neighbour, cells[outer])
        sides[name] = (
            np.ravel_multi_index(tuple(neighbour.T), rigid.shape),
            np.ravel_multi_index(tuple(face.T), face_shape),
        )
    front, front_faces = sides["front"]
    back, back_faces = sides["back"]
    # Along any grid line a run of plug cells has one end on each side, so the counts are equal.
    return MembraneFaces(
        shape=rigid.shape,
        axis=axis,
        normal_sign=normal_sign,
        front=front,
        back=back,
        faces=np.concatenate([front_faces, back_faces]),
        area=front.size * dx**2,
    )


def membrane_force(p_flat: np.ndarray, faces: MembraneFaces) -> float:
    """Net air force on the membrane in N, positive towards the front.

    The one place where the force is computed. Every backend must gather its cells and call this,
    so that the same pressures give the same force to the last bit whatever the backend.

    The pressure is that of the cells against the membrane, half a cell from its faces: the offset
    every rigid wall of the scheme has.
    """
    # Summed in double even for a single-precision field: the two means nearly cancel.
    front = np.mean(p_flat[faces.front], dtype=np.float64)
    back = np.mean(p_flat[faces.back], dtype=np.float64)
    return float(-faces.area * (front - back))


class PrescribedVelocity:
    """A membrane that follows ``signal`` whatever the air does, then stops.

    Args:
        signal: Velocity in m/s, one sample per grid step. Sample ``n`` is at ``(n + 1/2)*dt``.
        dt: The time step the signal was sampled for: ``solver.dt``.
    """

    moving_mass = math.inf

    def __init__(self, signal: np.ndarray, dt: float) -> None:
        self.signal = np.asarray(signal, dtype=np.float64)
        if self.signal.ndim != 1 or not np.all(np.isfinite(self.signal)):
            raise ValueError("signal must be 1-D and finite")
        self.dt = float(dt)
        self._n = 0

    def step(self, force: float) -> float:
        n, self._n = self._n, self._n + 1
        return float(self.signal[n]) if n < self.signal.size else 0.0


class MassSpringDamper:
    """A passive mass on a spring and a damper: the simplest driver that reacts to the air.

    Staggered like the air: ``x`` at ``n*dt`` and ``u`` at ``(n - 1/2)*dt``. The damping uses the
    mean of the old and new velocities, so it dissipates at any ``resistance``.

    Args:
        mass: Moving mass in kg, without air load.
        stiffness: N/m.
        resistance: N.s/m.
        dt: The grid's time step: ``solver.dt``.
    """

    def __init__(self, mass: float, stiffness: float, resistance: float, dt: float) -> None:
        if not (mass > 0.0 and math.isfinite(mass)):
            raise ValueError(f"mass must be finite and positive, got {mass}")
        if not (dt > 0.0 and math.isfinite(dt)):
            raise ValueError(f"dt must be finite and positive, got {dt}")
        for name, value in (("stiffness", stiffness), ("resistance", resistance)):
            if not (value >= 0.0 and math.isfinite(value)):
                raise ValueError(f"{name} must be finite and not negative, got {value}")
        if stiffness * dt**2 >= 4.0 * mass:
            raise ValueError(
                f"dt = {dt:.3g} s is too long for this resonance: dt < 2*sqrt(mass/stiffness) "
                f"= {2.0 * math.sqrt(mass / stiffness):.3g} s"
            )
        self.mass, self.stiffness, self.resistance = (
            float(mass),
            float(stiffness),
            float(resistance),
        )
        self.dt = float(dt)
        self.x = 0.0
        self.u = 0.0

    @property
    def moving_mass(self) -> float:
        # In the discrete energy the spring takes K*dt^2/4 off the mass, so that is the mass the
        # stability check needs. Negligible for any real loudspeaker.
        return self.mass - 0.25 * self.stiffness * self.dt**2

    def _next_velocity(self, force: float) -> float:
        half_damping = 0.5 * self.dt * self.resistance
        impulse = self.dt * (force - self.stiffness * self.x)
        return ((self.mass - half_damping) * self.u + impulse) / (self.mass + half_damping)

    def step(self, force: float) -> float:
        self.u = self._next_velocity(force)
        self.x += self.dt * self.u
        return self.u

    def record(self) -> Mapping[str, float]:
        """Displacement in m, half a step *after* the velocity it is recorded with."""
        return {"x": self.x}

    def energy(self, force: float) -> float:
        """Mechanical energy in J, at the instant of the stored pressure.

        ``force`` is the present :func:`membrane_force`: like the air's energy, this one pairs the
        velocities on both sides of the instant, ``M/2 * u^{n-1/2} * u^{n+1/2} + K/2 * (x^n)^2``.
        With no resistance its sum with ``AcousticFDTD.energy()`` is constant in a closed space.
        """
        kinetic = 0.5 * self.mass * self.u * self._next_velocity(force)
        return kinetic + 0.5 * self.stiffness * self.x**2
