"""The pressure-only ("scalar", three-level) 2D scheme: the low-memory peer of the first-order one.

(:mod:`ac_fdtd.scheme2d`.)

Why a second scheme
-------------------
:class:`ac_fdtd.scheme2d.AcousticFDTD2D` stores one pressure field and *two* velocity components —
three cell-sized arrays, four in 3D. Eliminating the velocity algebraically leaves the second-order
wave equation on pressure alone,

    p^{n+1} = 2 p^n - p^{n-1} + lam^2 * L(p^n),      lam = c dt / dx,

which stores **two** arrays in any dimension (``p`` and the level before it). That is a third less
memory in 2D and half in 3D, and — because it touches less memory per step on a bandwidth-bound
problem — about two to three times faster. It is **not an approximation**: started from
``p^{-1} = p^0`` (which is the first-order form's ``v^{-1/2} = 0``) it reproduces
:class:`AcousticFDTD2D` to round-off, interior and boundaries alike. ``tests/test_scalar2d.py``
holds that equivalence against the reference.

In single precision one thing is worse. Nothing holds the mean pressure of a room whose walls are
all rigid, and the round-off of three levels makes it drift: about a thousandth of the peak after
20 000 steps, fifty times more than the first-order scheme. Any absorbing wall stops it.

The velocity does not vanish from the physics, only from storage. Where it is still needed — a
velocity probe, a locally-reacting wall, a rigid face — it is an O(1) quantity reconstructed from
the two pressure levels, not a grid. See :meth:`add_velocity_receiver`.

What is derived here
-------------------
Each boundary of :mod:`ac_fdtd.scheme2d` becomes a *three-level* relation on pressure:

* **Rigid wall / rigid obstacle** — the Laplacian uses a zero-gradient (Neumann) one-sided stencil
  at the wall and a closed face next to a solid cell. A solid cell, ringed by closed faces, keeps
  ``p = 0``. This is exactly the first-order form's "never write the wall velocity line".
* **Locally-reacting wall**, normalised admittance ``xi`` — derived by carrying the previous step's
  own wall recurrence (the interior identity does *not* hold at the wall, because ``p^n`` there was
  itself produced by the corrected update):

      (1 + a) p^{n+1} = 2 p^n - (1 - a) p^{n-1} + lam^2 * L_N(p^n),     a = c dt xi / (2 dx),

  with ``a`` summed over the walls meeting at a corner — so edges and corners need no special case,
  exactly as in the first-order form. The damping sits on the ``(p^{n+1} - p^{n-1})`` term, which is
  the discrete first time derivative: a radiation term, as the physics requires.
* **Soft volume source** — injected as the *difference* ``S_n - S_{n-1}``, because the eliminated
  divergence already carries ``S_{n-1}``. Injecting ``S_n`` directly is the classic pressure-only
  source error and shows up as a slow drift. Whatever else is added to a cell, a prescribed value
  included, is taken away in the same manner (:mod:`ac_fdtd.three_level`); not in the absorbing
  shell, which keeps its velocity.
* **First step** — no step has solved the wall condition yet, so a wall cell starts with
  ``(1 + a) p^1 = (1 - a) p^0 - (p^{-1} - p^0) + lam^2 * L_N(p^0)``.

The matched absorbing layer of :class:`AcousticFDTD2D` is *not* here: it is natural in a
first-order system. The air-relaxation states are (one cell array per process), driven by the
divergence the scheme rebuilds from its two pressure levels: see
:meth:`ScalarFDTD2D._relaxed_update`. The open-boundary job is done instead by a CFS-CPML shell
(added in a later revision of this module), which is both a better absorber and the same mechanism
as a tuned partial-absorbing wall.
"""

from __future__ import annotations

import math

import numpy as np

from .air import AirAbsorption
from .boundaries2d import WallAdmittances2D, wall_update_coefficients_2d
from .cpml2d import AbsorbingBoundary2D, cpml_axis_profiles, refuse_oversized_layer
from .grid2d import Grid2D, max_stable_time_step_2d
from .inputs import first_step, signal_samples, solid_mask
from .medium import AIR, Medium
from .recordings import channel_of_lists, table_of_lists
from .three_level import HeldNode, hold, refuse_after_start, release, source_increments

__all__ = ["ScalarFDTD2D"]


class _VelocityFace:
    """One driven velocity face: its one stored value, its windows and its wall coefficients.

    ``value`` is ``v^{n-1/2}`` on the face, the one number the pressure-only form must keep to know
    what the first-order scheme's velocity is. ``windows`` are the prescribed samples in insertion
    order; where windows overlap, the one added later wins, as in the reference. ``closed`` is set
    when a rigid obstacle touches an interior face: the reference masks such a face to zero every
    step, so it is silent and stays at zero. ``a_cell`` and ``a_lower`` are the locally-reacting
    wall coefficients of the two cells the face separates (zero off the wall ring). On a wall line
    there is one cell only: ``lower`` is ``None`` on the low wall, and ``cell`` on the far one.
    """

    __slots__ = ("cell", "lower", "closed", "a_cell", "a_lower", "value", "windows")

    def __init__(
        self,
        cell: tuple[int, int] | None,
        lower: tuple[int, int] | None,
        closed: bool,
        a_cell: np.floating,
        a_lower: np.floating,
        zero: np.floating,
    ) -> None:
        self.cell = cell
        self.lower = lower
        self.closed = closed
        self.a_cell = a_cell
        self.a_lower = a_lower
        self.value = zero
        self.windows: list[tuple[int, np.ndarray]] = []


class ScalarFDTD2D:
    """Pressure-only propagation in a rectangular 2D domain, rigid by default.

    The constructor mirrors :class:`ac_fdtd.scheme2d.AcousticFDTD2D` for the features it shares, so
    the two are drop-in alternatives wherever only pressure is read. The state is the pair
    ``(p^n, p^{n-1})``; at rest the two levels are equal, which is the first-order form's ``v = 0``.

    Args:
        grid: Geometry and spacing.
        medium: Fluid properties. Defaults to air at 20 degrees C.
        courant: Fraction of the stability limit; 1.0 (default) is the limit and least dispersive.
        dtype: Working precision. Double by default — this is a reference, not a fast backend.
        walls: Normalised admittance of each of the four walls. Default is rigid throughout.
        rigid_cells: Boolean mask of grid shape marking solid interior cells (rigid obstacles).
        absorbing_boundary: A CFS-CPML region lining a subset of the walls (open field, or a tuned
            partial absorber). When present, those walls stop being rigid/impedance and the scheme
            runs a first-order CPML update in the boundary shell and the scalar update everywhere
            else; the shell is the only place that stores velocity, so a closed room still holds two
            arrays and an open one holds velocity only in the thin shell. Walls covered by the
            boundary should not also carry an admittance in ``walls`` (the boundary wins).
        air_absorption: Atmospheric absorption (ISO 9613-1) with the first-order scheme's semantics
            and constants: one cell array per relaxation process, driven by a divergence rebuilt
            from the two pressure levels (see :meth:`_relaxed_update`), so no velocity grid. Not
            combinable with ``absorbing_boundary``: the CPML shell has no relaxation states.
        obstacle_admittance: Normalised admittance xi = rho c Y of each solid cell, grid shape
            (requires ``rigid_cells``). Read only at solid cells — fluid values are ignored,
            whatever they are. A solid's xi applies to each of its faces that borders a fluid cell,
            as a locally-reacting surface ``v.n = xi p``: the fluid cell behind it gains the outer
            walls' three-level term, ``a`` summed over its absorbing faces and any outer wall it
            touches. Faces between two solids never count. ``None`` (or all zero) keeps every
            solid rigid, bit-identical to the plain mask. Like the outer walls, ignored inside a
            CPML shell.
    """

    def __init__(
        self,
        grid: Grid2D,
        medium: Medium = AIR,
        courant: float = 1.0,
        dtype: np.dtype = np.float64,
        walls: WallAdmittances2D | None = None,
        rigid_cells: np.ndarray | None = None,
        absorbing_boundary: AbsorbingBoundary2D | None = None,
        air_absorption: AirAbsorption | None = None,
        obstacle_admittance: np.ndarray | None = None,
    ) -> None:
        if not 0.0 < courant <= 1.0:
            raise ValueError(f"courant must be in (0, 1], got {courant}")
        if air_absorption is not None and absorbing_boundary is not None:
            raise ValueError(
                "air_absorption cannot be combined with absorbing_boundary: the CPML shell has no "
                "relaxation states, so the absorption would silently stop at the shell"
            )

        self.grid = grid
        self.medium = medium
        self.courant = courant
        self.walls = walls or WallAdmittances2D()
        self.dtype = np.dtype(dtype)
        self.dt = courant * max_stable_time_step_2d(grid.dx, medium.sound_speed)

        #: Number of completed steps. The state is (p^{step_index}, p^{step_index - 1}).
        self.step_index = 0

        self.p = np.zeros(grid.shape, dtype=self.dtype)
        self.p_old = np.zeros(grid.shape, dtype=self.dtype)
        self._lambda_squared = self.dtype.type((medium.sound_speed * self.dt / grid.dx) ** 2)
        self._source_coefficient = self.dtype.type(medium.density * medium.sound_speed**2 * self.dt)

        # Locally-reacting wall coefficients, shared verbatim with the first-order form so the two
        # schemes are bit-identical: a = (c dt / 2 dx) * xi, summed over walls at a corner cell.
        indices, coefficient = wall_update_coefficients_2d(grid, medium, self.dt, self.walls)
        self._wall_indices = indices
        self._wall_a = coefficient.astype(self.dtype)

        # Rigid obstacles: open-face masks (True where a face is open, one byte each),
        # mirroring AcousticFDTD2D's held-at-zero velocity faces. Built on the x- and y-faces that
        # lie *between* cells; the domain's own walls are handled by the Neumann Laplacian.
        self._rigid_cells: np.ndarray | None = None
        self._x_open: np.ndarray | None = None
        self._y_open: np.ndarray | None = None
        if rigid_cells is not None:
            rigid = solid_mask(rigid_cells, grid.shape)
            self._rigid_cells = rigid
            self._x_open = ~(rigid[:-1, :] | rigid[1:, :])
            self._y_open = ~(rigid[:, :-1] | rigid[:, 1:])

        if obstacle_admittance is not None:
            if self._rigid_cells is None:
                raise ValueError(
                    "obstacle_admittance needs rigid_cells: it is read only at solid cells"
                )
            self._merge_obstacle_admittance(obstacle_admittance)

        # CFS-CPML open boundary (optional). Builds the hybrid: a p-v + CPML shell around the scalar
        # interior. Velocity and the four memory variables live on the full grid here for a readable
        # reference, but are only updated on the faces a shell cell needs — the interior never gains
        # a velocity. The compiled kernel stores the shell slabs only.
        self.absorbing_boundary = absorbing_boundary
        self._cpml = absorbing_boundary is not None
        if absorbing_boundary is not None:
            self._setup_cpml(absorbing_boundary)

        # Air absorption: the first-order scheme's relaxation states, one cell array per process,
        # with the same constants (decay, dt * mean weight, gain), cast the same way. The scheme
        # stays pressure-only: the divergence that drives the states is reconstructed each step
        # from (p^n, p^{n-1}) and the previous step's offset instead of being stored.
        self.air_absorption = air_absorption
        self._relaxation: list[tuple[np.ndarray, np.floating, np.floating, np.floating]] = []
        if air_absorption is not None:
            processes = air_absorption.processes(medium.sound_speed, self.dt)
            relaxed_speed_squared = medium.sound_speed**2 / (
                1.0 + sum(process.strength for process in processes)
            )
            for process in processes:
                decay = math.exp(-self.dt / process.relaxation_time)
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
        # p* = p^n + R^n - alpha D^{n+1/2} is the first-order pressure update with the relaxation
        # folded in: its own rho c^2 dt / dx plus, per process, gain * (dt * mean weight - dt).
        dt = self.dtype.type(self.dt)
        self._pressure_coefficient = self.dtype.type(
            medium.density * medium.sound_speed**2 * self.dt / grid.dx
        )
        self._relaxed_coefficient = self._pressure_coefficient + sum(
            (gain * (weight - dt) for _, _, weight, gain in self._relaxation), self.dtype.type(0.0)
        )
        self._momentum_coefficient = self.dtype.type(self.dt / (medium.density * grid.dx))

        # Cell, signal, the first step it acted on, and what each step adds.
        self._sources: list[tuple[tuple[int, int], np.ndarray, int, np.ndarray]] = []
        self._receivers: list[tuple[tuple[int, int], list[float]]] = []
        self._velocity_receivers: list[list] = []
        self._held: list[HeldNode] = []
        # v^{-1/2} of an initial state, until the first step: for the probes and the driven faces.
        self._start_velocity: list[np.ndarray] | None = None
        # Driven velocity faces, keyed by (axis, index in the velocity grid). Insertion order is
        # the order the corrections are applied in, so the compiled kernel can follow it exactly.
        self._faces: dict[tuple[int, tuple[int, int]], _VelocityFace] = {}

    def _merge_obstacle_admittance(self, obstacle_admittance: np.ndarray) -> None:
        """Fold the absorbing obstacle faces into the sparse wall arrays.

        An exposed absorbing face is the outer wall's case seen from the fluid cell behind it, so
        it joins ``_wall_indices`` / ``_wall_a``: the impedance-wall correction, the air-absorption
        update and the driven velocity faces then pick it up with no separate code path. Runs
        before ``_setup_cpml``, which drops the cells of the shell as it does for the outer walls.
        """
        grid = self.grid
        rigid = self._rigid_cells
        assert rigid is not None
        xi = np.asarray(obstacle_admittance, dtype=np.float64)
        if xi.shape != grid.shape:
            raise ValueError(
                f"obstacle_admittance shape {xi.shape} does not match the grid {grid.shape}"
            )
        solid_xi = xi[rigid]
        if not np.all(np.isfinite(solid_xi)) or np.any(solid_xi < 0.0):
            raise ValueError("obstacle_admittance must be finite and >= 0 at every solid cell")

        # Sum xi over each fluid cell's solid 4-neighbours; zero elsewhere, so a face between two
        # solids (the sum lands on a solid) and fluid-cell values (masked out first) never count.
        weight = np.where(rigid, xi, 0.0)
        total = np.zeros(grid.shape)
        total[:-1, :] += weight[1:, :]
        total[1:, :] += weight[:-1, :]
        total[:, :-1] += weight[:, 1:]
        total[:, 1:] += weight[:, :-1]
        total[rigid] = 0.0
        flat = np.flatnonzero(total.reshape(-1) > 0.0)
        if not flat.size:
            return  # all rigid: leave the wall arrays untouched, so the run is bit-identical

        # a = (c dt / 2 dx) * sum xi in float64, as wall_update_coefficients_2d builds it. Cells
        # also on the outer-wall ring add to their existing (float64) wall term; the other wall
        # cells keep exactly the coefficient they had, so nothing changes where no solid absorbs.
        scale = self.medium.sound_speed * self.dt / (2.0 * grid.dx)
        dense = np.zeros(total.size)
        _, wall_a = wall_update_coefficients_2d(grid, self.medium, self.dt, self.walls)
        dense[self._wall_indices] = wall_a
        dense[flat] += scale * total.reshape(-1)[flat]
        indices = np.union1d(self._wall_indices, flat)
        self._wall_indices = indices
        self._wall_a = dense[indices].astype(self.dtype)

    def _setup_cpml(self, boundary: AbsorbingBoundary2D) -> None:
        grid = self.grid
        nx, ny = grid.shape
        thickness = boundary.thickness
        refuse_oversized_layer(boundary, grid.shape)

        profiles = cpml_axis_profiles(grid, self.medium, self.dt, boundary)
        cast = self.dtype.type
        self._kx_p, self._bx_p, self._ax_p = (c.astype(self.dtype) for c in profiles[("p", 0)])
        self._ky_p, self._by_p, self._ay_p = (c.astype(self.dtype) for c in profiles[("p", 1)])
        self._kx_v, self._bx_v, self._ax_v = (c.astype(self.dtype) for c in profiles[("v", 0)])
        self._ky_v, self._by_v, self._ay_v = (c.astype(self.dtype) for c in profiles[("v", 1)])

        # The gradients below carry the 1/dx explicitly, so these coefficients do not.
        self._inverse_dx = cast(1.0 / grid.dx)
        self._cv = cast(self.dt / self.medium.density)
        self._cp = cast(self.medium.density * self.medium.sound_speed**2 * self.dt)

        self.vx = np.zeros(grid.velocity_shape(0), dtype=self.dtype)
        self.vy = np.zeros(grid.velocity_shape(1), dtype=self.dtype)
        self._psi_vx = np.zeros(grid.velocity_shape(0), dtype=self.dtype)
        self._psi_vy = np.zeros(grid.velocity_shape(1), dtype=self.dtype)
        self._psi_px = np.zeros(grid.shape, dtype=self.dtype)
        self._psi_py = np.zeros(grid.shape, dtype=self.dtype)

        # shell = cells inside any lined layer; the interior runs the scalar update.
        in_x = np.zeros(nx, dtype=bool)
        in_y = np.zeros(ny, dtype=bool)
        low_x, high_x = boundary.has_axis(0)
        low_y, high_y = boundary.has_axis(1)
        if low_x:
            in_x[:thickness] = True
        if high_x:
            in_x[nx - thickness :] = True
        if low_y:
            in_y[:thickness] = True
        if high_y:
            in_y[ny - thickness :] = True
        shell = in_x[:, None] | in_y[None, :]
        self._shell = shell
        self._interior = ~shell
        # a velocity face is needed when either cell it borders is a shell cell
        self._need_x = np.zeros(grid.velocity_shape(0), dtype=bool)
        self._need_x[1:-1, :] = shell[:-1, :] | shell[1:, :]
        self._need_y = np.zeros(grid.velocity_shape(1), dtype=bool)
        self._need_y[:, 1:-1] = shell[:, :-1] | shell[:, 1:]

        # an impedance wall correction only applies to interior wall cells; a shell corner cell is
        # pure p-v + CPML and ignores any admittance on its other face.
        if self._wall_indices.size:
            keep = self._interior.reshape(-1)[self._wall_indices]
            self._wall_indices = self._wall_indices[keep]
            self._wall_a = self._wall_a[keep]

    # -- time and probes -------------------------------------------------------------------
    @property
    def time(self) -> float:
        """Instant the stored pressure field belongs to, in seconds."""
        return self.step_index * self.dt

    @property
    def sample_rate(self) -> float:
        """Rate the recordings are at, in Hz. Set by the Courant condition, not by choice."""
        return 1.0 / self.dt

    def probe_pressure(self, point: tuple[float, float]) -> float:
        """Pressure at ``point``, at time :attr:`time`, in Pa."""
        return float(self.p[self.grid.cell_index(point)])

    def add_velocity_receiver(self, point: tuple[float, float], axis: int) -> int:
        """Record a velocity component on the lower face of ``point`` every step, and return its
        channel into :attr:`recorded_velocity`.

        The velocity grid is eliminated, so the probe keeps one running value instead — the momentum
        step the scheme would have taken, accumulated at this one face:
        ``v^{n+1/2} = v^{n-1/2} - (dt/(rho dx)) (p^n_here - p^n_lower)``. O(1) per probe, not a
        field. Sample ``n`` is at ``(n - 1/2) dt``, and that of a pressure receiver at
        ``(n + 1) dt``: to compare them, average velocity samples ``n + 1`` and ``n + 2``. To be
        added before the first step, except on a face whose velocity is stored: a driven one, or one
        of the absorbing shell. The lower face of a boundary cell is the
        rigid wall line, which is always zero, and so is a face of a solid cell, absorbing or not.
        """
        if axis not in (0, 1):
            raise ValueError(f"a velocity receiver needs axis in (0, 1), got {axis!r}")
        index = self.grid.cell_index(point)
        if not (self._reads_shell(index, axis) or (axis, index) in self._faces):
            refuse_after_start(self.step_index, "add a velocity receiver")
        running = 0.0 if self._start_velocity is None else float(self._start_velocity[axis][index])
        self._velocity_receivers.append([index, axis, running, []])
        return len(self._velocity_receivers) - 1

    def _reads_shell(self, index: tuple[int, int], axis: int) -> bool:
        """Whether the face below ``index`` is one of the shell, whose velocity is stored."""
        return self._cpml and bool((self._need_x, self._need_y)[axis][index])

    @property
    def recorded_velocity(self) -> np.ndarray:
        """Everything the velocity receivers have recorded, as ``(channel, sample)``.

        Raises:
            ValueError: If they were added at different steps: :meth:`velocity_recording` reads one.
        """
        return table_of_lists(
            [samples for _, _, _, samples in self._velocity_receivers], "velocity"
        )

    def velocity_recording(self, channel: int) -> np.ndarray:
        """What one velocity receiver has recorded since it was added."""
        return channel_of_lists([samples for _, _, _, samples in self._velocity_receivers], channel)

    # -- construction API (the subset shared with AcousticFDTD2D) --------------------------
    def set_initial_pressure(self, field: np.ndarray) -> None:
        """Start from a given pressure at rest — both levels equal, so the velocity is zero."""
        refuse_after_start(self.step_index, "set the initial pressure")
        self.p[:] = field
        self.p_old[:] = field

    def set_initial_state(self, pressure: np.ndarray, velocity: list[np.ndarray]) -> None:
        """Seed ``(p^0, p^{-1})`` from a first-order initial pair ``(p^0, v^{-1/2})``.

        The level before the start is the pressure update run backwards one step:
        ``p^{-1} = p^0 + rho c^2 dt * div(v^{-1/2})``. This is what launches a single eigenmode (see
        :func:`ac_fdtd.analytic2d.mode_initial_state`) as a pure sinusoid, exactly as in the
        first-order scheme.
        """
        refuse_after_start(self.step_index, "set the initial state")
        vx, vy = (np.array(component, dtype=self.dtype) for component in velocity)
        if self._x_open is not None:  # no flow through the face of a solid
            vx[1:-1, :] *= self._x_open
            vy[:, 1:-1] *= self._y_open
        if self._cpml:
            self.vx[:] = vx
            self.vy[:] = vy
        self._start_velocity = [vx, vy]
        for receiver in self._velocity_receivers:
            receiver[2] = float(self._start_velocity[receiver[1]][receiver[0]])
        for (axis, cell), face in self._faces.items():
            face.value = self._start_velocity[axis][cell]

        self.p[:] = pressure
        coefficient = self.medium.density * self.medium.sound_speed**2 * self.dt / self.grid.dx
        divergence = np.zeros(self.grid.shape, dtype=self.dtype)
        divergence += vx[1:, :] - vx[:-1, :]
        divergence += vy[:, 1:] - vy[:, :-1]
        self.p_old[:] = self.p + coefficient * divergence

    def add_volume_source(self, point: tuple[float, float], signal: np.ndarray) -> None:
        """Inject a soft volume-velocity source into the cell containing ``point``.

        Identical semantics and timing to :meth:`AcousticFDTD2D.add_volume_source`: ``signal`` is a
        volume velocity per unit area (1/s), one sample per step, sample ``n`` acting on the step
        ``p^n -> p^{n+1}``. Soft (added, not overwritten), so it does not scatter returning waves.
        """
        index = self.grid.cell_index(point)
        samples = signal_samples(signal, self.dtype)
        in_shell = self._cpml and bool(self._shell[index])
        increments = source_increments(samples, self.step_index, in_shell)
        self._sources.append((index, samples, self.step_index, increments))

    def add_prescribed_source(
        self,
        point: tuple[float, float],
        signal: np.ndarray,
        start: int = 0,
        kind: str = "pressure",
        axis: int | None = None,
    ) -> None:
        """Drive one node or one velocity face for a window of steps, then let it go.

        The contract of :meth:`ac_fdtd.scheme2d.AcousticFDTD2D.add_prescribed_source`. A pressure
        source holds the cell at ``signal`` (Pa). A velocity source drives the component ``axis`` on
        the lower face of the cell containing ``point`` (m/s), so a cell on the x_min (or y_min)
        wall drives the wall line itself, as a point on the far wall does. A driven face keeps one
        stored value, folded into the two cells it separates; see :meth:`_update_velocity_faces`
        for the derivation.
        """
        start = first_step(start)
        samples = signal_samples(signal, self.dtype)
        cell = self.grid.cell_index(point)
        if kind == "pressure":
            if axis is not None:
                raise ValueError("axis is meaningless for a pressure source; leave it None")
            in_shell = self._cpml and bool(self._shell[cell])
            self._held.append(HeldNode(cell, start, samples, in_shell, self.dtype.type(0.0)))
        elif kind == "velocity":
            if axis not in (0, 1):
                raise ValueError(f"velocity source needs axis in (0, 1), got {axis!r}")
            if self.air_absorption is not None:
                # The relaxed update rebuilds the divergence from the pressure levels, which a
                # driven face breaks; the combination is refused rather than silently wrong.
                raise ValueError("velocity sources cannot be combined with air_absorption here")
            face = self.grid.face_index(point, axis)
            if self._cpml and any(self._shell[side] for side in self._cells_beside(face, axis)):
                raise ValueError(
                    "a velocity source on a face bordering the absorbing shell is not supported "
                    "(no reference has a CPML plus a driven face)"
                )
            self._velocity_face(axis, face).windows.append((start, samples))
        else:
            raise ValueError(f"kind must be 'pressure' or 'velocity', got {kind!r}")

    def _cells_beside(self, face: tuple[int, int], axis: int) -> list[tuple[int, int]]:
        """The cells a face separates, the upper one first; a wall line has only one."""
        below = list(face)
        below[axis] -= 1
        beside = []
        if face[axis] < self.grid.shape[axis]:
            beside.append(face)
        if below[axis] >= 0:
            beside.append((below[0], below[1]))
        return beside

    def _wall_coefficient(self, cell: tuple[int, int]) -> np.floating:
        """The wall coefficient ``a`` of ``cell``: zero off the wall ring.

        The wall list is short (the ring), so a linear search is cheaper than any cell-sized table,
        which this scheme does not keep for the faces.
        """
        flat = cell[0] * self.grid.ny + cell[1]
        hits = np.flatnonzero(self._wall_indices == flat)
        return self._wall_a[hits[0]] if hits.size else self.dtype.type(0.0)

    def _velocity_face(self, axis: int, index: tuple[int, int]) -> _VelocityFace:
        """A driven face across ``axis``, by its index, created at rest on first use."""
        key = (axis, index)
        face = self._faces.get(key)
        if face is None:
            if self.step_index > 0:
                # A new face starts at v = 0, true only from rest: once the field has moved, the
                # face's v^{n-1/2} is not recoverable from the two pressure levels.
                raise ValueError(
                    "a velocity source on a new face must be added before the first step"
                )
            value = self.dtype.type(0.0)
            if self._start_velocity is not None:
                value = self._start_velocity[axis][index]
            beside = self._cells_beside(index, axis)
            cell = index if index in beside else None
            lower = beside[-1] if beside[-1] != index else None
            zero = self.dtype.type(0.0)
            # On the low wall the cell is zeroed with the other solids, and the value is kept.
            closed = self._rigid_cells is not None and lower is not None
            face = _VelocityFace(
                cell,
                lower,
                closed and any(bool(self._rigid_cells[side]) for side in beside),
                zero if cell is None else self._wall_coefficient(cell),
                zero if lower is None else self._wall_coefficient(lower),
                value,
            )
            self._faces[key] = face
        return face

    def add_pressure_receiver(self, point: tuple[float, float]) -> int:
        """Record the pressure at ``point`` every step from now on, and return its channel."""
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

    # -- the kernel ------------------------------------------------------------------------
    def _laplacian(self, p: np.ndarray) -> np.ndarray:
        """Sum of second differences with zero-gradient (rigid) walls and closed obstacle faces.

        This is exactly the divergence of the velocity the eliminated momentum step would produce:
        a flux across each interior face, masked to zero where a face touches a solid cell, with the
        domain's boundary lines contributing nothing (the Neumann wall).
        """
        lap = np.zeros_like(p)
        flux_x = p[1:, :] - p[:-1, :]
        if self._x_open is not None:
            flux_x = flux_x * self._x_open
        lap[:-1, :] += flux_x
        lap[1:, :] -= flux_x
        flux_y = p[:, 1:] - p[:, :-1]
        if self._y_open is not None:
            flux_y = flux_y * self._y_open
        lap[:, :-1] += flux_y
        lap[:, 1:] -= flux_y
        return lap

    def _apply_impedance_walls(self, p_new: np.ndarray, p: np.ndarray, lap: np.ndarray) -> None:
        """Overwrite the locally-reacting wall cells with their three-level relation.

        ``(1 + a) p^{n+1} = 2 p^n - (1 - a) p^{n-1} + lam^2 L_N(p^n)``. When a CPML boundary is also
        present the indices have been filtered to interior cells, so a shell corner never arrives.
        """
        if not self._wall_indices.size:
            return
        flat_new = p_new.reshape(-1)
        flat_p = p.reshape(-1)
        flat_old = self.p_old.reshape(-1)
        flat_lap = lap.reshape(-1)
        idx = self._wall_indices
        a = self._wall_a
        if self.step_index == 0:
            # No step has solved the wall condition yet: p^{-1} - p^0 is the flow of v^{-1/2} alone.
            start = (1.0 - a) * flat_p[idx] - (flat_old[idx] - flat_p[idx])
            flat_new[idx] = (start + self._lambda_squared * flat_lap[idx]) / (1.0 + a)
            return
        flat_new[idx] = (
            2.0 * flat_p[idx] - (1.0 - a) * flat_old[idx] + self._lambda_squared * flat_lap[idx]
        ) / (1.0 + a)

    def _update_velocity_faces(self, p: np.ndarray, p_new: np.ndarray) -> None:
        """Fold every driven face's momentum step and its prescribed value into ``p_new``.

        The pressure-only update already contains the momentum step of every face, as if nothing
        drove it: ``p^{n+1} = p^n - K div(v_free)``, with ``v_free`` the face's momentum step from
        ``v^{n-1/2}`` and ``p^n``, and ``K = rho c^2 dt / dx``. If the face is instead held at
        ``new``, the cell above it (the one whose lower face it is) gains ``K (new - free)`` and the
        cell below loses as much. A locally-reacting wall cell solves ``(1 + a) p^{n+1} = ...``, so
        its share of the correction is divided by ``1 + a``, the correction entering before that
        solve. A wall line has no momentum step: ``v_free`` is just the stored value, which is held.

        The stored value becomes ``new``, which is what the next step's momentum step starts from
        and what a velocity receiver on this face must read. Faces are visited in insertion order,
        and the compiled kernel applies them in the same order so the two round identically.
        """
        if not self._faces:
            return
        step = self.step_index
        for face in self._faces.values():
            if face.closed:
                face.value = self.dtype.type(0.0)
                continue
            cell = face.cell
            if cell is None or face.lower is None:  # a wall line
                free = face.value
            else:
                free = face.value - self._momentum_coefficient * (p[cell] - p[face.lower])
            driven = self._driven_value(face, step)
            new = free if driven is None else driven
            delta = new - free
            face.value = new
            amount = self._pressure_coefficient * delta
            if cell is not None:
                p_new[cell] += amount / (1.0 + face.a_cell)
            if face.lower is not None:
                p_new[face.lower] -= amount / (1.0 + face.a_lower)

    @staticmethod
    def _driven_value(face: _VelocityFace, step: int) -> np.floating | None:
        """The prescribed value of ``face`` at ``step``: the last active window, or ``None``."""
        value = None
        for start, samples in face.windows:
            offset = step - start
            if 0 <= offset < samples.size:
                value = samples[offset]
        return value

    def _apply_cpml(self, p: np.ndarray, p_new: np.ndarray) -> None:
        """Run the first-order CPML update in the shell and overwrite its pressure in ``p_new``.

        The scalar update has already filled ``p_new`` everywhere (the shell included, then
        replaced). Velocity and the memory variables are advanced only on the faces a shell cell
        reads, so the interior keeps no velocity.
        """
        inverse_dx = self._inverse_dx

        gradient_x = (p[1:, :] - p[:-1, :]) * inverse_dx
        if self._x_open is not None:
            # A face against a solid: with no gradient its memory and its velocity stay at 0.
            gradient_x = gradient_x * self._x_open
        mask_x = self._need_x[1:-1, :]
        self._psi_vx[1:-1, :] = np.where(
            mask_x,
            self._bx_v[1:-1, None] * self._psi_vx[1:-1, :] + self._ax_v[1:-1, None] * gradient_x,
            self._psi_vx[1:-1, :],
        )
        update_x = self._cv * (gradient_x / self._kx_v[1:-1, None] + self._psi_vx[1:-1, :])
        self.vx[1:-1, :] = np.where(mask_x, self.vx[1:-1, :] - update_x, self.vx[1:-1, :])

        gradient_y = (p[:, 1:] - p[:, :-1]) * inverse_dx
        if self._y_open is not None:
            gradient_y = gradient_y * self._y_open
        mask_y = self._need_y[:, 1:-1]
        self._psi_vy[:, 1:-1] = np.where(
            mask_y,
            self._by_v[None, 1:-1] * self._psi_vy[:, 1:-1] + self._ay_v[None, 1:-1] * gradient_y,
            self._psi_vy[:, 1:-1],
        )
        update_y = self._cv * (gradient_y / self._ky_v[None, 1:-1] + self._psi_vy[:, 1:-1])
        self.vy[:, 1:-1] = np.where(mask_y, self.vy[:, 1:-1] - update_y, self.vy[:, 1:-1])

        divergence_x = (self.vx[1:, :] - self.vx[:-1, :]) * inverse_dx
        self._psi_px = self._bx_p[:, None] * self._psi_px + self._ax_p[:, None] * divergence_x
        divergence_y = (self.vy[:, 1:] - self.vy[:, :-1]) * inverse_dx
        self._psi_py = self._by_p[None, :] * self._psi_py + self._ay_p[None, :] * divergence_y
        p_shell = p - self._cp * (
            divergence_x / self._kx_p[:, None]
            + self._psi_px
            + divergence_y / self._ky_p[None, :]
            + self._psi_py
        )
        p_new[self._shell] = p_shell[self._shell]

    def step(self) -> None:
        """Advance one time step, preserving the ``(p^n, p^{n-1})`` pairing."""
        p = self.p
        self._record_velocity(p)

        lap = self._laplacian(p)
        if self._relaxation:
            p_new = self._relaxed_update(p, lap)
        else:
            p_new = 2.0 * p - self.p_old + self._lambda_squared * lap
            self._apply_impedance_walls(p_new, p, lap)
            self._update_velocity_faces(p, p_new)
            if self._cpml:
                self._apply_cpml(p, p_new)
            self._inject_sources(p_new)
            release(self._held, p_new)
        hold(self._held, p_new, self.step_index)
        if self._rigid_cells is not None:
            p_new[self._rigid_cells] = 0.0

        self.p_old = p
        self.p = p_new
        self.step_index += 1
        self._start_velocity = None
        for index, samples in self._receivers:
            samples.append(self.p[index])

    def run(self, n_steps: int) -> None:
        for _ in range(n_steps):
            self.step()

    def _relaxation_sum(self) -> np.ndarray:
        """``R = sum_k (dt * mean weight)_k psi_k``: the pressure offset the states contribute."""
        offset = np.zeros_like(self.p)
        for state, _, weight, _ in self._relaxation:
            offset += weight * state
        return offset

    def _relaxed_update(self, p: np.ndarray, lap: np.ndarray) -> np.ndarray:
        """``p^{n+1}`` with air relaxation, holding the states one step behind (``psi^{n-1}``).

        The first-order step is, with ``D`` the unscaled divergence sum it feeds the states,
        ``R^n = sum_k m_k psi_k^n`` and ``s^n`` the source increment added after the wall solve:

            (1 + a) (p^{n+1} - s^n) = p^n + R^n - alpha D^{n+1/2} - a p^n
            psi_k^{n+1} = d_k (psi_k^n - g_k D^{n+1/2}) + g_k D^{n+1/2}
            D^{n+1/2} = D^{n-1/2} - (dt / (rho dx)) L(p^n)

        So the previous step's own relation, solved for ``D^{n-1/2}``, rebuilds it from the two
        pressure levels and ``R^{n-1}``; that is why the states lag one step: ``psi^{n-1}`` is
        exactly what the rebuild needs, and it is then advanced to ``psi^n`` before use. Exact in
        exact arithmetic; the operations are reordered relative to the first-order scheme, so it
        agrees to round-off, not to the bit. Solid cells have all faces closed: ``L = 0`` and
        ``p = 0`` there, so their divergence and states stay zero.
        """
        alpha = self._relaxed_coefficient
        step = self.step_index
        if step == 0:
            # Nothing to rebuild yet: the states already hold psi^0 = 0, and D^{-1/2} is the
            # start's own divergence, which set_initial_state encodes as p^{-1} = p^0 + K D
            # (zero for a start at rest).
            divergence = (self.p_old - p) / self._pressure_coefficient
        else:
            # Undo what the previous step has added to the nodes, and its wall solve, then divide
            # alpha out.
            unsourced = p.copy()
            for index, signal, first, _ in self._sources:
                if first <= step - 1 < len(signal):
                    unsourced[index] -= self._source_coefficient * signal[step - 1]
            release(self._held, unsourced)
            previous_offset = self._relaxation_sum()
            divergence = self.p_old + previous_offset - unsourced
            if self._wall_indices.size:
                idx = self._wall_indices
                a = self._wall_a
                flat = divergence.reshape(-1)
                flat[idx] = (
                    (1.0 - a) * self.p_old.reshape(-1)[idx]
                    + previous_offset.reshape(-1)[idx]
                    - (1.0 + a) * unsourced.reshape(-1)[idx]
                )
            divergence /= alpha
            # psi^{n-1} -> psi^n, in the first-order scheme's exact exponential form.
            for state, decay, _, gain in self._relaxation:
                target = gain * divergence
                np.subtract(state, target, out=state)
                state *= decay
                state += target

        # The eliminated momentum step, then the first-order pressure update and wall solve.
        divergence -= self._momentum_coefficient * lap
        p_new = p + self._relaxation_sum() - alpha * divergence
        if self._wall_indices.size:
            idx = self._wall_indices
            a = self._wall_a
            flat_new = p_new.reshape(-1)
            flat_new[idx] = (flat_new[idx] - a * p.reshape(-1)[idx]) / (1.0 + a)
        # The full sample, not the difference: the divergence above carries no source.
        for index, signal, _, _ in self._sources:
            if step < len(signal):
                p_new[index] += self._source_coefficient * signal[step]
        return p_new

    def _inject_sources(self, p_new: np.ndarray) -> None:
        step = self.step_index
        for index, _, _, increments in self._sources:
            if step < increments.size and increments[step] != 0.0:
                p_new[index] += self._source_coefficient * increments[step]

    def _record_velocity(self, p: np.ndarray) -> None:
        """Append ``v^{n-1/2}`` for each probe, then advance its running value using ``p = p^n``."""
        if not self._velocity_receivers:
            return
        coefficient = self.dt / (self.medium.density * self.grid.dx)
        for record in self._velocity_receivers:
            index, axis, running, samples = record
            if self._reads_shell(index, axis):
                samples.append((self.vx, self.vy)[axis][index])
                continue
            face = self._faces.get((axis, index))
            if face is not None:
                # A driven face has one value, the stored one: the receiver must read what the
                # reference's velocity array holds there, driven or released, not its own estimate.
                samples.append(face.value)
                continue
            samples.append(running)
            if index[axis] > 0:
                lower = list(index)
                lower[axis] -= 1
                rigid = self._rigid_cells
                if rigid is not None and (rigid[index] or rigid[tuple(lower)]):
                    continue  # closed: the p = 0 stored in a solid is no pressure to differentiate
                record[2] = running - coefficient * (p[index] - p[tuple(lower)])
