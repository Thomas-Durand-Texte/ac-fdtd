"""The staggered pressure–velocity leapfrog, as a readable NumPy reference.

The scheme
----------
Pressure sits at cell centres and each velocity component sits on the faces normal to it
(the standard Yee arrangement). One step is two half-updates::

    v^{n+1/2} = v^{n-1/2} - (dt/rho) * grad(p^n)
    p^{n+1}   = p^n - rho*c^2*dt * div(v^{n+1/2})

**The half step between the two fields is real and is not an implementation detail.** Pressure
is known at whole steps and velocity at half steps, so anything that combines them — intensity,
energy, a velocity probe compared against a pressure probe — has to say which instant it means.
Two consequences are wired into this module rather than left to the caller:

* The stored state is *always* the pair ``(p^n, v^{n-1/2})``: pressure one half step ahead of
  velocity. :meth:`AcousticFDTD.step` preserves that invariant, and every diagnostic below is
  written for that pairing. Getting this wrong does not blow up, it just makes energy drift by
  O(dt) and quietly ruins the very test that was supposed to catch bugs.
* A velocity probe therefore reports a quantity offset by ``-dt/2`` from a pressure probe, and
  :meth:`AcousticFDTD.probe_velocity` documents that instead of hiding it.

Why this scheme rather than a pressure-only one
-----------------------------------------------
The second-order wave equation on pressure alone needs two fields instead of four and, on a
memory-bandwidth-bound 3D problem, that is close to a factor two in run time. It is kept as a
planned alternative backend for exactly that reason. What the p–v form buys is the boundary
treatment: impedance walls, PML layers and the air relaxation states all attach naturally to a
first-order system, and all three are the point of this repository.

Energy
------
For rigid walls the discrete divergence and gradient are exact negative adjoints of each other,
which makes the quadratic form

    H = sum[ p^2 / (2*rho*c^2) ] + sum[ (rho/2) * v^{n-1/2}.v^{n+1/2} ]

conserved to round-off — not approximately, exactly, for as long as the run lasts. Expressed in
the stored state it becomes the form evaluated by :meth:`AcousticFDTD.energy`. It is the
sharpest test in the repository: a sign error, an off-by-one in a slice, or a boundary face
that is updated when it should be held at zero all show up as drift, and none of them
necessarily show up in a picture of the field.
"""

from __future__ import annotations

import math

import numpy as np

from .air import AirAbsorption
from .boundaries import (
    AbsorbingLayer,
    WallAdmittances,
    edge_slabs,
    layer_factors,
    wall_update_coefficients,
)
from .grid import Grid, max_stable_time_step
from .inputs import first_step, signal_samples, solid_mask
from .medium import AIR, Medium
from .membrane import MembraneDriver, MembraneFaces, MembraneRecord, membrane_force
from .recordings import channel_of_lists, table_of_lists

__all__ = ["AcousticFDTD"]

_AXES = (0, 1, 2)

# Relative mismatch allowed between a driver's dt and the grid's. Wide enough for one computed in
# another order of operations, and too small to drift by a step in any run.
_DT_TOLERANCE = 1e-9


def _upper(axis: int) -> tuple[slice, ...]:
    """Cells from index 1 upwards along ``axis`` — the far side of each interior face."""
    return tuple(slice(1, None) if a == axis else slice(None) for a in _AXES)


def _lower(axis: int) -> tuple[slice, ...]:
    """Cells up to index -1 along ``axis`` — the near side of each interior face."""
    return tuple(slice(None, -1) if a == axis else slice(None) for a in _AXES)


def _interior_faces(axis: int) -> tuple[slice, ...]:
    """Faces of ``axis`` excluding the two boundary planes, which rigid walls hold at zero."""
    return tuple(slice(1, -1) if a == axis else slice(None) for a in _AXES)


class AcousticFDTD:
    """Propagation in a rectangular box, rigid by default.

    Rigid walls are enforced structurally rather than by a boundary routine: the velocity
    planes that lie on the walls are never written to, so they stay at the zero they were
    allocated with. That is both the fastest and the least fragile way to say ``v.n = 0``, and
    it is what makes the energy identity hold exactly.

    Absorbing walls keep that arrangement — the wall velocity planes stay zero — and add the
    flux through the wall to the pressure update of the boundary cells instead. See
    :mod:`ac_fdtd.boundaries` for why that form, and not the obvious one, is the stable one.

    Args:
        grid: Geometry and spacing.
        medium: Fluid properties. Defaults to air at 20 °C.
        courant: Fraction of the stability limit to run at. The default of 1.0 is the limit
            itself, which is also where numerical dispersion is smallest; lower values are for
            deliberate experiments, not for safety.
        dtype: Working precision. Double by default — this class is the reference the fast
            backends are checked against, so it should not be the one making approximations.
        walls: Normalised admittance of each of the six walls. Default is rigid throughout.
        absorbing_layer: Graded matched layer lining the whole domain, for free-field runs.
            Combines with ``walls``, though there is rarely a reason to use both.
        air_absorption: ISO 9613-1 atmospheric absorption, or ``None`` for lossless air.
        rigid_cells: Boolean mask of grid shape marking solid interior cells (rigid obstacles).
            ``None`` (default) is an empty domain. Every velocity face touching a solid cell is held
            at zero (``v.n = 0``), so obstacles are lossless rigid reflectors of any shape and the
            energy identity still holds; the geometry that produces the mask is the caller's job.
            A source inside a solid, or a prescribed velocity on one of its faces, is silent.
    """

    def __init__(
        self,
        grid: Grid,
        medium: Medium = AIR,
        courant: float = 1.0,
        dtype: np.dtype = np.float64,
        walls: WallAdmittances | None = None,
        absorbing_layer: AbsorbingLayer | None = None,
        air_absorption: AirAbsorption | None = None,
        rigid_cells: np.ndarray | None = None,
    ) -> None:
        if not 0.0 < courant <= 1.0:
            raise ValueError(f"courant must be in (0, 1], got {courant}")

        self.grid = grid
        self.medium = medium
        self.courant = courant
        self.walls = walls or WallAdmittances()
        self.absorbing_layer = absorbing_layer
        self.air_absorption = air_absorption
        self.dtype = np.dtype(dtype)
        self.dt = courant * max_stable_time_step(grid.dx, medium.sound_speed)

        self.p = np.zeros(grid.shape, dtype=self.dtype)
        self.velocity = [np.zeros(grid.velocity_shape(axis), dtype=self.dtype) for axis in _AXES]

        #: Number of completed steps. The state is (p^step_index, v^{step_index - 1/2}).
        self.step_index = 0

        self._velocity_coefficient = self.dtype.type(self.dt / (medium.density * grid.dx))
        self._pressure_coefficient = self.dtype.type(
            medium.density * medium.sound_speed**2 * self.dt / grid.dx
        )
        #: Volume-source term: converts an injected volume velocity per unit volume into the
        #: pressure increment it produces over one step.
        self._source_coefficient = self.dtype.type(medium.density * medium.sound_speed**2 * self.dt)

        # Two scratch buffers keep the pressure update free of hidden temporaries, which at
        # 10^8 cells is the difference between fitting in memory and not.
        self._divergence = np.empty(grid.shape, dtype=self.dtype)
        self._scratch = np.empty(grid.shape, dtype=self.dtype)

        self._sources: list[tuple[tuple[int, int, int], np.ndarray]] = []
        self._receivers: list[tuple[tuple[int, int, int], list[float]]] = []

        # Prescribed (hard) sources: a node held equal to a signal for a window of steps, then
        # released. Kept apart from the soft sources above because they overwrite rather than
        # add, and at a different point in the step — velocity before the pressure update that
        # reads it, pressure after its own update — so each enters exactly once.
        self._prescribed_velocity: list[tuple[int, tuple[int, int, int], int, np.ndarray]] = []
        self._prescribed_pressure: list[tuple[tuple[int, int, int], int, np.ndarray]] = []

        # Absorbing walls: the two coefficients of the closed-form solve, on the boundary cells
        # only. Empty arrays when every wall is rigid, and then the whole mechanism costs one
        # `if` per step.
        indices, coefficient = wall_update_coefficients(grid, medium, self.dt, self.walls)
        self._wall_indices = indices
        self._wall_from_updated = (1.0 / (1.0 + coefficient)).astype(self.dtype)
        self._wall_from_previous = (coefficient / (1.0 + coefficient)).astype(self.dtype)

        # Air absorption: one auxiliary field per relaxation process, integrated exactly over
        # the step rather than with a difference formula. The oxygen process has a relaxation
        # time of a few microseconds, which is *shorter than dt* on any ordinary grid; the
        # trapezoidal rule is stable there but rings at the Nyquist frequency, while the
        # exponential form is exact in that limit and simply pins the state to its target.
        self._relaxation: list[tuple[np.ndarray, float, float, float]] = []
        self._relaxation_scratch = None
        if air_absorption is not None:
            processes = air_absorption.processes(medium.sound_speed, self.dt)
            relaxed_speed_squared = medium.sound_speed**2 / (
                1.0 + sum(process.strength for process in processes)
            )
            for process in processes:
                decay = math.exp(-self.dt / process.relaxation_time)
                # Mean of the exact solution over the step, as a weight on the initial offset
                # from the target. Using the endpoint average instead would lag the damping by
                # half a step -- harmless here, but free to get right.
                mean_weight = (process.relaxation_time / self.dt) * (1.0 - decay)
                gain = medium.density * relaxed_speed_squared * process.strength / grid.dx
                self._relaxation.append(
                    (
                        np.zeros(grid.shape, dtype=self.dtype),
                        self.dtype.type(decay),
                        self.dtype.type(self.dt * mean_weight),
                        self.dtype.type(gain),
                    )
                )
            self._relaxation_scratch = np.empty(grid.shape, dtype=self.dtype)
        # The part of every process's step-average that is proportional to the divergence is
        # the same shape for all of them, so it is summed once instead of per process.
        self._relaxation_target_scale = self.dtype.type(
            self.dt * sum(gain for _, _, _, gain in self._relaxation)
        )

        # Absorbing layer: 1D factors applied only to the slabs where they differ from one.
        self._pressure_damping = []
        self._velocity_damping = [[] for _ in _AXES]
        if absorbing_layer is not None:
            pressure_factors, velocity_factors = layer_factors(
                grid, medium, self.dt, absorbing_layer
            )
            self._pressure_damping = [
                slab
                for axis in _AXES
                for slab in edge_slabs(pressure_factors[axis].astype(self.dtype), axis)
            ]
            for component in _AXES:
                self._velocity_damping[component] = [
                    slab
                    for axis in _AXES
                    for slab in edge_slabs(
                        velocity_factors[component][axis].astype(self.dtype), axis
                    )
                ]

        # Rigid interior obstacles, as in AcousticFDTD2D: a face between a solid cell and any cell
        # is zeroed before the pressure update reads it. That is the same as never updating it,
        # which is how the domain's own walls are rigid, so an obstacle is lossless too. With all
        # its faces at zero a solid cell has no divergence, so its pressure stays zero.
        # The masks are bool, on the interior faces only: the wall planes are never updated.
        self._rigid_cells: np.ndarray | None = None
        self._open: list[np.ndarray] = []
        if rigid_cells is not None:
            rigid = solid_mask(rigid_cells, grid.shape)
            self._rigid_cells = rigid
            self._open = [~(rigid[_lower(axis)] | rigid[_upper(axis)]) for axis in _AXES]

        # Membranes: where they are, what drives them, and one (force, velocity, record) per step.
        self._membranes: list[tuple[MembraneFaces, MembraneDriver, list[tuple]]] = []

    @property
    def vx(self) -> np.ndarray:
        return self.velocity[0]

    @property
    def vy(self) -> np.ndarray:
        return self.velocity[1]

    @property
    def vz(self) -> np.ndarray:
        return self.velocity[2]

    @property
    def time(self) -> float:
        """Instant the stored pressure field belongs to, in seconds."""
        return self.step_index * self.dt

    def add_volume_source(self, point: tuple[float, float, float], signal: np.ndarray) -> None:
        """Inject a volume-velocity source into the cell containing ``point``.

        ``signal`` is a volume velocity per unit volume (1/s), one sample per step. Sample
        ``n`` acts on the step from ``p^n`` to ``p^{n+1}``, so it is centred at ``(n+1/2)*dt``
        — the same instant as the velocity field it competes with, which is what keeps the
        source from introducing a half-step timing error of its own.

        This is a *soft* source: it adds to the field rather than overwriting it, so it does
        not act as a scatterer for waves coming back to it. A hard source is easier to reason
        about at the instant of injection and wrong for everything after.
        """
        index = self.grid.cell_index(point)
        self._sources.append((index, signal_samples(signal, self.dtype)))

    def add_prescribed_source(
        self,
        point: tuple[float, float, float],
        signal: np.ndarray,
        start: int = 0,
        kind: str = "pressure",
        axis: int | None = None,
    ) -> None:
        """Hold one node equal to ``signal`` for a window of steps, then let it go.

        The *hard* counterpart to :meth:`add_volume_source`. Inside the window the node is
        overwritten with the signal *after* the normal update, so it radiates exactly the
        prescribed history; outside ``[start, start + len(signal))`` the node is advanced by the
        equations like any other, with no special case. A finite window is therefore "driven
        while active, free node afterwards" — a loudspeaker switched on and then released.

        ``kind="pressure"`` overwrites the pressure of the cell containing ``point``.
        ``kind="velocity"`` overwrites one velocity component (``axis`` required) on the lower
        face of that cell — the same face :meth:`probe_velocity` reads, half a cell towards the
        origin. A point on the far wall, ``x = Lx``, drives the wall itself. On either wall the
        interior update never touches the face, which then persists as set from step to step: the
        driven-wall / piston case.

        Being hard, a prescribed source conserves no energy and scatters waves that return to
        it; that is the point of it, and why the soft source is kept for additive,
        non-scattering injection.

        Args:
            point: Position in metres; mapped to a cell by :meth:`Grid.cell_index`.
            signal: One sample per step. Its length is the window length.
            start: Step index at which the window opens. Sample ``k`` is imposed on step
                ``start + k`` — for velocity, the ``v^{n+1/2}`` computed on that step; for
                pressure, the ``p^{n+1}`` it produces.
            kind: ``"pressure"`` or ``"velocity"``.
            axis: Velocity component ``0``/``1``/``2`` for ``kind="velocity"``; must be ``None``
                for pressure.
        """
        start = first_step(start)
        samples = signal_samples(signal, self.dtype)
        index = self.grid.cell_index(point)
        if kind == "pressure":
            if axis is not None:
                raise ValueError("axis is meaningless for a pressure source; leave it None")
            self._prescribed_pressure.append((index, start, samples))
        elif kind == "velocity":
            if axis not in (0, 1, 2):
                raise ValueError(f"velocity source needs axis in (0, 1, 2), got {axis!r}")
            face = self.grid.face_index(point, axis)
            self._prescribed_velocity.append((axis, face, start, samples))
        else:
            raise ValueError(f"kind must be 'pressure' or 'velocity', got {kind!r}")

    def add_membrane(self, faces: MembraneFaces, driver: MembraneDriver) -> int:
        """Let a plug of solid cells move as a rigid piston, and return its number.

        Every step, the driver gets the air force on the plug and returns the velocity of its
        faces; see :mod:`ac_fdtd.membrane`.

        **The driver must have been built for this solver's time step**: pass it ``solver.dt``.
        The time step is not sent along with the force. A driver that has a ``dt`` attribute is
        refused here if it differs from :attr:`dt`; one that has none is trusted, and if it
        assumes another time step the run completes and its result is wrong.

        Args:
            faces: From :func:`~ac_fdtd.membrane.membrane_faces`, with this solver's
                ``rigid_cells``.
            driver: A new one per membrane and per run, since it holds the membrane's state.

        Raises:
            ValueError: After the first step, when the driver could no longer start in time with
                the grid; if ``dt`` differs; if the moving mass is less than ``rho*dx*Sd``, under
                which the explicit coupling may be unstable; or if ``faces`` does not fit this
                solver's solids or shares a face with another membrane.
        """
        if self.step_index != 0:
            raise ValueError("a membrane must be added before the first step")
        if self._rigid_cells is None or faces.shape != self.grid.shape:
            raise ValueError("the membrane's faces were not built from this solver's rigid_cells")
        rigid = self._rigid_cells.reshape(-1)
        stride = math.prod(self.grid.shape[faces.axis + 1 :]) * faces.normal_sign
        fluid = np.concatenate([faces.front, faces.back])
        plug = np.concatenate([faces.front - stride, faces.back + stride])
        if rigid[fluid].any() or not rigid[plug].all():
            raise ValueError("the membrane's faces were not built from this solver's rigid_cells")
        area = faces.front.size * self.grid.dx**2
        if not math.isclose(faces.area, area, rel_tol=1e-9):
            raise ValueError(f"the membrane's area {faces.area} m2 is not {area} m2: another dx?")
        for other, other_driver, _ in self._membranes:
            if other_driver is driver:
                raise ValueError("this driver already moves another membrane")
            if other.axis == faces.axis and np.intersect1d(other.faces, faces.faces).size:
                raise ValueError("two membranes share a face")

        driver_dt = getattr(driver, "dt", None)
        if driver_dt is not None and not math.isclose(driver_dt, self.dt, rel_tol=_DT_TOLERANCE):
            raise ValueError(
                f"the driver was built for dt = {driver_dt!r} s and the grid runs at "
                f"{self.dt!r} s: build it with dt=solver.dt"
            )
        air_mass = self.medium.density * self.grid.dx * faces.area
        # `not >=`, so that a NaN is refused too.
        if not driver.moving_mass >= air_mass:
            raise ValueError(
                f"moving mass {driver.moving_mass:.3g} kg is less than rho*dx*Sd = "
                f"{air_mass:.3g} kg: the coupling may be unstable, use a smaller dx"
            )
        self._membranes.append((faces, driver, []))
        return len(self._membranes) - 1

    def recorded_membrane(self, membrane: int) -> MembraneRecord:
        """Force, velocity and driver channels of a membrane, one sample per step."""
        samples = self._membranes[membrane][2]
        extras = [extra for _, _, extra in samples]
        return MembraneRecord(
            force=np.array([force for force, _, _ in samples]),
            velocity=np.array([velocity for _, velocity, _ in samples]),
            driver={name: np.array([e[name] for e in extras]) for name in (extras or [{}])[0]},
        )

    def add_pressure_receiver(self, point: tuple[float, float, float]) -> int:
        """Record the pressure at ``point`` every step from now on, and return its channel.

        Sample ``n`` of the recording is the pressure at ``(n + 1) dt``: the field after the
        first step taken once the receiver existed. Receivers added part-way through a run are
        therefore shorter than the others, which is deliberate — silently padding them would
        put the recordings on different time bases without saying so.
        """
        self._receivers.append((self.grid.cell_index(point), []))
        return len(self._receivers) - 1

    @property
    def recorded_pressure(self) -> np.ndarray:
        """Everything the receivers have recorded, as ``(channel, sample)``.

        Raises:
            ValueError: If they were added at different steps: :meth:`pressure_recording` reads one.
        """
        return table_of_lists([samples for _, samples in self._receivers], "pressure")

    def pressure_recording(self, channel: int) -> np.ndarray:
        """What one receiver has recorded since it was added."""
        return channel_of_lists([samples for _, samples in self._receivers], channel)

    @property
    def sample_rate(self) -> float:
        """Rate the recordings are at, in Hz. Set by the Courant condition, not by choice."""
        return 1.0 / self.dt

    def probe_pressure(self, point: tuple[float, float, float]) -> float:
        """Pressure at ``point``, at time :attr:`time`, in Pa."""
        return float(self.p[self.grid.cell_index(point)])

    def probe_velocity(self, point: tuple[float, float, float], axis: int) -> float:
        """One velocity component near ``point``, in m/s.

        The face returned is the lower face of the cell containing ``point`` on that axis, so
        the sample is half a cell towards the origin.

        Note the instant too: velocity is stored half a step *behind* pressure, so this is the
        field at ``time - dt/2``. Averaging with the value from the next step recentres it on
        ``time``, which is what an intensity calculation needs.
        """
        return float(self.velocity[axis][self.grid.cell_index(point)])

    def step(self) -> None:
        """Advance one time step, preserving the ``(p^n, v^{n-1/2})`` pairing."""
        self._update_velocity()
        self._damp(self.velocity[0], self._velocity_damping[0])
        self._damp(self.velocity[1], self._velocity_damping[1])
        self._damp(self.velocity[2], self._velocity_damping[2])
        self._apply_prescribed_velocity()
        if self._rigid_cells is not None:
            self._apply_rigid_velocity()
        # After the solids, whose faces these are. The pressure is still p^n.
        self._move_membranes()
        self._update_pressure()
        self._damp(self.p, self._pressure_damping)
        self._inject_sources()
        self._apply_prescribed_pressure()
        if self._rigid_cells is not None:
            # Only a source placed inside a solid, or a membrane more than one cell thick (its two
            # sides move, the cells between do not see both), can have put anything here.
            self.p[self._rigid_cells] = 0.0
        self.step_index += 1
        for index, samples in self._receivers:
            samples.append(self.p[index])

    @staticmethod
    def _damp(field: np.ndarray, slabs) -> None:
        for index, factor in slabs:
            field[index] *= factor

    def _apply_rigid_velocity(self) -> None:
        """Hold the velocity at zero on every face touching a solid cell (``v.n = 0``)."""
        for axis in _AXES:
            self.velocity[axis][_interior_faces(axis)] *= self._open[axis]

    def _move_membranes(self) -> None:
        """Set the faces of each membrane to the ``u^{n+1/2}`` its driver answers to ``p^n``."""
        for faces, driver, samples in self._membranes:
            force = membrane_force(self.p.reshape(-1), faces)
            velocity = float(driver.step(force))
            self.velocity[faces.axis].reshape(-1)[faces.faces] = faces.normal_sign * velocity
            record = getattr(driver, "record", None)
            samples.append((force, velocity, dict(record()) if record is not None else {}))

    def run(self, n_steps: int) -> None:
        for _ in range(n_steps):
            self.step()

    def _update_velocity(self) -> None:
        for axis in _AXES:
            self.velocity[axis][_interior_faces(axis)] -= self._velocity_coefficient * (
                self.p[_upper(axis)] - self.p[_lower(axis)]
            )

    def _update_pressure(self) -> None:
        flat = self.p.reshape(-1)
        previous_at_walls = flat[self._wall_indices].copy() if self._wall_indices.size else None

        divergence = self._divergence
        np.subtract(self.velocity[0][_upper(0)], self.velocity[0][_lower(0)], out=divergence)
        for axis in (1, 2):
            component = self.velocity[axis]
            np.subtract(component[_upper(axis)], component[_lower(axis)], out=self._scratch)
            divergence += self._scratch
        self._advance_relaxation(divergence)

        divergence *= self._pressure_coefficient
        self.p -= divergence

        if previous_at_walls is not None:
            # The closed-form solve of the time-centred wall condition. The wall faces of the
            # velocity arrays stay at zero throughout, so the flux through the wall enters here
            # and here only — counting it twice is the one way to get this wrong.
            flat[self._wall_indices] = (
                flat[self._wall_indices] * self._wall_from_updated
                - previous_at_walls * self._wall_from_previous
            )

    def _advance_relaxation(self, divergence: np.ndarray) -> None:
        """Step each relaxation state and add its contribution to the pressure.

        Takes the *unscaled* divergence sum, before the pressure coefficient is folded in, and
        must therefore run before that multiplication rather than after it.
        """
        target = self._scratch
        offset = self._relaxation_scratch
        for state, decay, mean_weight, gain in self._relaxation:
            np.multiply(divergence, gain, out=target)
            np.subtract(state, target, out=offset)

            np.multiply(offset, decay, out=state)
            state += target

            np.multiply(offset, mean_weight, out=offset)
            self.p += offset

        if self._relaxation:
            # The remaining piece of the step-average, dt * target, folded in once.
            np.multiply(divergence, self._relaxation_target_scale, out=target)
            self.p += target

    def _inject_sources(self) -> None:
        for index, signal in self._sources:
            if self.step_index < len(signal):
                self.p[index] += self._source_coefficient * signal[self.step_index]

    def _apply_prescribed_velocity(self) -> None:
        """Overwrite each driven velocity face, after the update that would move it and before
        the pressure update that reads it, so the prescribed value is what radiates this step."""
        step = self.step_index
        for axis, index, start, signal in self._prescribed_velocity:
            offset = step - start
            if 0 <= offset < signal.size:
                self.velocity[axis][index] = signal[offset]

    def _apply_prescribed_pressure(self) -> None:
        """Overwrite each driven pressure cell last, after its own update and any damping, so a
        receiver sharing the node reads the prescribed value rather than the freely-updated one."""
        step = self.step_index
        for index, start, signal in self._prescribed_pressure:
            offset = step - start
            if 0 <= offset < signal.size:
                self.p[index] = signal[offset]

    def energy(self) -> float:
        """Total acoustic energy of the stored state, in joules.

        Written for the ``(p^n, v^{n-1/2})`` pairing: substituting the velocity update into
        ``v^{n-1/2}.v^{n+1/2}`` turns the mixed-time product into terms of the stored state
        plus a coupling correction. Dropping that correction is the classic way to get an
        energy that wobbles at O(dt) and looks like a physics result.

        This is the energy of the air. A membrane's faces are left out: what moves there is the
        membrane, whose energy its driver knows. The air gains from it, per step and exactly,
        ``-dt * u^{n+1/2} * (F^n + F^{n+1}) / 2``.
        """
        medium = self.medium
        cell_volume = self.grid.dx**3

        potential = float(np.dot(self.p.ravel(), self.p.ravel())) / (
            2.0 * medium.density * medium.sound_speed**2
        )

        kinetic = 0.0
        coupling = 0.0
        for axis in _AXES:
            component = self.velocity[axis]
            moving = [faces.faces for faces, _, _ in self._membranes if faces.axis == axis]
            if moving:
                component = component.copy()
                component.reshape(-1)[np.concatenate(moving)] = 0.0
            flat = component.ravel()
            kinetic += 0.5 * medium.density * float(np.dot(flat, flat))
            gradient = (self.p[_upper(axis)] - self.p[_lower(axis)]) / self.grid.dx
            coupling += float(np.sum(component[_interior_faces(axis)] * gradient))

        return cell_volume * (potential + kinetic - 0.5 * self.dt * coupling)
