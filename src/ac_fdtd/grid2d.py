"""The 2D Cartesian grid: the plane counterpart of :mod:`ac_fdtd.grid`.

Everything here is :mod:`ac_fdtd.grid` with one fewer axis, and the two differences that makes
are worth stating rather than leaving the reader to diff the files:

* **The stability limit is ``dx / (c*sqrt(2))``**, not ``sqrt(3)``. The Courant number counts
  dimensions, so a 2D run is stable at a time step a factor ``sqrt(3/2)`` larger than a 3D run on
  the same grid — and, as in 3D, running *at* the limit is where numerical dispersion is smallest,
  not a risk to be backed away from.
* **Memory and cost drop by a factor of roughly the cell count on the removed axis.** A plane that
  resolves the same bandwidth as a room is cheap enough to run interactively, which is the whole
  reason the 2D scheme exists as a first-class mode.

The staggering is identical in spirit: pressure at cell centres, each velocity component on the
faces normal to it, so the rigid-wall condition lands exactly on the boundary lines ``x = 0`` /
``x = nx*dx`` and ``y = 0`` / ``y = ny*dx``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .grid import containing_cell, counts_of, driven_face

__all__ = ["Grid2D", "max_stable_time_step_2d"]

#: Spatial dimensionality, spelled out because it appears in the stability limit as sqrt(2).
_N_DIMENSIONS = 2


def max_stable_time_step_2d(dx: float, sound_speed: float) -> float:
    """Largest time step the explicit staggered scheme is stable at in 2D, in seconds.

    The Courant limit in 2D is ``c*dt*sqrt(2)/dx <= 1``. Running at the limit is the preferred
    operating point, exactly as in 3D: it is where the scheme's dispersion is smallest.
    """
    return dx / (sound_speed * math.sqrt(_N_DIMENSIONS))


@dataclass(frozen=True)
class Grid2D:
    """A uniform Cartesian grid of square cells.

    Pressure lives at cell centres, so cell ``(i, j)`` is centred at
    ``((i+0.5)*dx, (j+0.5)*dx)``. Each velocity component lives on the faces normal to it, which
    is what puts the rigid-wall condition exactly on the boundary lines rather than half a cell
    inside.
    """

    dx: float
    nx: int
    ny: int
    requested_lengths: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        if not 0.0 < self.dx < math.inf:
            raise ValueError(f"dx must be finite and positive, got {self.dx}")
        if min(self.nx, self.ny) < 1:
            raise ValueError(f"cell counts must be >= 1, got {self.shape}")

    @classmethod
    def from_lengths(cls, lengths: tuple[float, float], dx: float) -> Grid2D:
        """Grid covering a domain of the given dimensions, rounding each axis to whole cells."""
        counts = counts_of(lengths, dx)
        return cls(dx=dx, nx=counts[0], ny=counts[1], requested_lengths=lengths)

    @classmethod
    def from_max_frequency(
        cls,
        lengths: tuple[float, float],
        max_frequency: float,
        sound_speed: float,
        points_per_wavelength: float = 10.0,
    ) -> Grid2D:
        """Grid resolving up to ``max_frequency`` at a given number of points per wavelength.

        Ten points per wavelength is the conventional default for a second-order scheme; what it
        costs in phase error depends on direction, and the honest number comes from measuring the
        dispersion rather than from this default.
        """
        if not max_frequency > 0.0:
            raise ValueError(f"max_frequency must be positive, got {max_frequency}")
        if not points_per_wavelength > 0.0:
            raise ValueError(f"points_per_wavelength must be positive, got {points_per_wavelength}")
        dx = sound_speed / (points_per_wavelength * max_frequency)
        return cls.from_lengths(lengths, dx)

    @property
    def shape(self) -> tuple[int, int]:
        """Shape of the pressure field."""
        return (self.nx, self.ny)

    @property
    def n_cells(self) -> int:
        return self.nx * self.ny

    @property
    def size(self) -> int:
        """:attr:`n_cells` under NumPy's name, so a grid compares directly with an array's size."""
        return self.n_cells

    @property
    def lengths(self) -> tuple[float, float]:
        """Dimensions of the domain actually simulated, in metres."""
        return (self.nx * self.dx, self.ny * self.dx)

    @property
    def length_error(self) -> tuple[float, float]:
        """``simulated - requested`` per axis, in metres; zero when no request was recorded."""
        if self.requested_lengths is None:
            return (0.0, 0.0)
        return tuple(
            simulated - requested
            for simulated, requested in zip(self.lengths, self.requested_lengths, strict=True)
        )

    def velocity_shape(self, axis: int) -> tuple[int, int]:
        """Shape of the velocity component normal to ``axis``: one extra face on that axis."""
        shape = list(self.shape)
        shape[axis] += 1
        return (shape[0], shape[1])

    def cell_index(self, point: tuple[float, float]) -> tuple[int, int]:
        """Index of the cell containing ``point``, clipped to the grid.

        Clipping rather than raising is deliberate (a source nominally *on* a wall is a normal
        request), and the tolerance snaps a coordinate within a millionth of a cell up to the next
        boundary — the same floating-point guard, and for the same reason, as the 3D grid.
        """
        return containing_cell(point, self.shape, self.dx)

    def face_index(self, point: tuple[float, float], axis: int) -> tuple[int, int]:
        """Index of the face across ``axis`` that a velocity source at ``point`` drives.

        It is the lower face of the cell of the point; for a point on the far wall, the wall.
        """
        return driven_face(point, self.shape, self.dx, axis)

    def cell_centres(self, axis: int) -> np.ndarray:
        """Coordinates of the cell centres along one axis, in metres."""
        return (np.arange(self.shape[axis]) + 0.5) * self.dx

    def memory_bytes(self, itemsize: int = 8, extra_fields: int = 0) -> int:
        """Footprint of the state — pressure plus two velocity components — in bytes.

        ``extra_fields`` counts additional cell-sized arrays (such as air-absorption relaxation
        states). The velocity components each hold one extra line; included because the one time
        anyone reads this is when deciding whether a run fits in memory.
        """
        velocity_cells = sum(math.prod(self.velocity_shape(axis)) for axis in range(2))
        cells = self.n_cells * (1 + extra_fields) + velocity_cells
        return cells * itemsize
