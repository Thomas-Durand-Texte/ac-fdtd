"""From objects in metres to the cells of a 3D grid: boxes, tubes, spheres, baffles, membranes.

The solvers take a boolean mask of solid cells and, for each membrane, the faces of a plug of those
cells. This module makes both from a list of objects, and says how far the result is from what was
asked::

    dx = lattice_dx(2000.0, [0.02])                       # the 20 mm walls get whole cells
    built = build_geometry(
        size=(1.2, 1.0, 1.0),
        dx=dx,
        objects=[Box("cabinet", (0.3, 0.3, 0.3), (0.6, 0.7, 0.7), wall=0.02)],
        membranes=[Membrane("woofer", "cabinet", Side.X_MAX, (0.5, 0.5), Disc(0.065))],
        cpml_cells=10,
    )
    solver = ScalarFDTD(built.grid, rigid_cells=built.rigid_cells, absorbing_boundary=...)
    solver.add_membrane(built.membranes["woofer"], driver)    # a driver built with solver.dt
    solver.add_pressure_receiver(built.to_grid((1.0, 0.5, 0.5)))

**Two frames.** Objects, sources and microphones are in metres from the minimum corner of the
*physical domain*. An absorbing layer (CPML) lives inside the solver's grid, so the grid is padded
by ``cpml_cells`` on each absorbing side, and a point in the solver's frame is shifted by that much.
Only :meth:`BuiltGeometry.to_grid` does the shift: pass it every point given to a solver.

**The rule.** A cell is solid when its centre is strictly inside the material of an object. A centre
exactly on a surface is air, whatever the rounding of the metres: the comparison has a margin of a
millionth of a cell. Curved surfaces become staircases, and their area does not converge to the true
one when ``dx`` shrinks (a sphere's tends to 1.5 times it), although the volume does.

**What is refused.** Geometry that would run and give a wrong answer: an object out of the domain, a
wall or a cavity that vanishes between two centres, a wall that leaks, a membrane on an open side,
in a wall that is not flat, or not free on both sides. All the problems are collected in one
:class:`GeometryError`. What is only inexact, such as a wall of 1.5 cells or a cavity 10 % too
large, is a warning in the report.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from .boundaries import FACES, admittance_from_absorption
from .grid import Grid
from .membrane import MembraneFaces, membrane_faces

__all__ = [
    "Baffle",
    "Box",
    "BuiltGeometry",
    "Cylinder",
    "Disc",
    "GeometryError",
    "GeometryReport",
    "Membrane",
    "MembraneReport",
    "ObjectReport",
    "Rect",
    "Side",
    "SolidBox",
    "Sphere",
    "build_geometry",
    "build_size",
    "lattice_dx",
]

#: Margin of every comparison of a centre with a surface, in cells. The metres of a surface that
#: should fall on a centre or on a cell face carry round-off, which must not decide.
_TOLERANCE = 1e-6

#: Relative error of a membrane's area, of the volume of a cavity or of a side of a block above
#: which the report warns.
_SIZE_WARNING = 0.05

Point = tuple[float, float, float]
Span = tuple[float, float]


class GeometryError(ValueError):
    """The geometry cannot be simulated as asked. ``problems`` lists every reason found."""

    def __init__(self, problems: Sequence[str]) -> None:
        self.problems = tuple(problems)
        super().__init__("\n".join(self.problems))


class Side(StrEnum):
    """A side of an object, named by its outward normal."""

    X_MIN = "-x"
    X_MAX = "+x"
    Y_MIN = "-y"
    Y_MAX = "+y"
    Z_MIN = "-z"
    Z_MAX = "+z"

    @property
    def axis(self) -> int:
        return "xyz".index(self.value[1])

    @property
    def sign(self) -> int:
        return 1 if self.value[0] == "+" else -1


# -- the objects -----------------------------------------------------------------------------------
#
# To the builder an object is an outer region minus a cavity. Both are tested on the centres of the
# cells, given in cells from the origin of the physical domain, as three arrays that broadcast.


def _others(axis: int) -> tuple[int, int]:
    """The two axes across ``axis``, in increasing order."""
    return tuple(a for a in range(3) if a != axis)  # type: ignore[return-value]


def _within(centres: Sequence[np.ndarray], spans: Sequence[Span], margin: float) -> np.ndarray:
    """Centres between ``lo + margin`` and ``hi - margin`` on every axis."""
    inside = np.ones((1, 1, 1), dtype=bool)
    for centre, (lo, hi) in zip(centres, spans, strict=True):
        inside = inside & (centre > lo + margin) & (centre < hi - margin)
    return inside


def _block_measures(lengths: Sequence[float]) -> tuple[float, float]:
    """Volume and surface of a rectangular block."""
    a, b, c = lengths
    return a * b * c, 2.0 * (a * b + b * c + c * a)


class _Object:
    """What the builder asks of an object. Lengths are in cells for the regions, else in metres."""

    id: str

    def spans(self) -> list[Span]:
        """Bounding box; infinite along an axis where the object crosses the whole grid."""
        raise NotImplementedError

    def outer(self, centres: Sequence[np.ndarray], dx: float) -> np.ndarray:
        raise NotImplementedError

    def cavity(self, centres: Sequence[np.ndarray], dx: float) -> np.ndarray | None:
        """The air enclosed by the walls, or ``None`` for a solid object."""
        return None

    @property
    def hollow(self) -> bool:
        """Whether walls separate the air inside from that outside, except on the open sides."""
        return False

    @property
    def open_sides(self) -> frozenset[Side]:
        """Where a hollow object has no wall."""
        return frozenset()

    def extents(self) -> list[tuple[int, Span]]:
        """The sides of a block, as (axis, span along it): a thin one may lose much of itself."""
        return []

    def air_volume(self) -> float | None:
        """Exact volume of the cavity, up to the open sides; ``None`` for a solid object."""
        return None

    def walls(self) -> list[tuple[int, Span]]:
        """The flat walls, as (axis, span along it)."""
        return []

    def curved_wall(self) -> float | None:
        """Thickness of a wall that follows no axis."""
        return None

    def smallest(self) -> float:
        """The smallest dimension, walls included."""
        raise NotImplementedError

    def measures(self) -> tuple[float, float] | None:
        """Exact volume and surface of the material, or ``None`` if it depends on the domain."""
        raise NotImplementedError


def _check_spans(name: str, spans: Iterable[Span]) -> None:
    for lo, hi in spans:
        if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
            raise ValueError(f"{name}: a minimum must be less than its maximum, got {lo} and {hi}")


def _check_positive(name: str, what: str, value: float) -> None:
    if not (value > 0.0 and math.isfinite(value)):
        raise ValueError(f"{name}: {what} must be finite and positive, got {value}")


@dataclass(frozen=True)
class SolidBox(_Object):
    """A filled rectangular block between two corners."""

    id: str
    minimum: Point
    maximum: Point

    def __post_init__(self) -> None:
        _check_spans(self.id, self.spans())

    def spans(self) -> list[Span]:
        return list(zip(self.minimum, self.maximum, strict=True))

    def outer(self, centres, dx):
        return _within(centres, [(lo / dx, hi / dx) for lo, hi in self.spans()], _TOLERANCE)

    def extents(self):
        return list(enumerate(self.spans()))

    def smallest(self) -> float:
        return min(hi - lo for lo, hi in self.spans())

    def measures(self):
        return _block_measures([hi - lo for lo, hi in self.spans()])


@dataclass(frozen=True)
class Box(SolidBox):
    """A hollow box. ``minimum`` and ``maximum`` are its *outer* corners.

    Args:
        wall: Thickness of the walls, taken inwards.
        open_faces: Sides with no wall at all; between two that touch, the edge goes too. A box
            with none is closed, and must not leak.
    """

    wall: float
    open_faces: tuple[Side, ...] = ()

    def __post_init__(self) -> None:
        super().__post_init__()
        _check_positive(self.id, "wall", self.wall)
        sides = tuple(dict.fromkeys(Side(side) for side in self.open_faces))  # each one once
        if len(sides) == len(Side):
            raise ValueError(f"{self.id}: a box with all its sides open has no wall")
        object.__setattr__(self, "open_faces", sides)
        if min(hi - lo for lo, hi in self._inner(0.0)) <= 0.0:
            raise ValueError(f"{self.id}: walls of {self.wall} m leave no room inside")

    @property
    def hollow(self) -> bool:
        return True

    @property
    def open_sides(self):
        return frozenset(self.open_faces)

    def extents(self):
        return []  # its walls are looked at one by one

    def air_volume(self) -> float:
        return math.prod(hi - lo for lo, hi in self._inner(0.0))

    def _inner(self, beyond: float) -> list[Span]:
        """The cavity, going ``beyond`` the outer surface on the open sides."""
        spans = []
        for axis, (lo, hi) in enumerate(self.spans()):
            open_signs = {side.sign for side in self.open_faces if side.axis == axis}
            spans.append(
                (
                    lo - beyond if -1 in open_signs else lo + self.wall,
                    hi + beyond if 1 in open_signs else hi - self.wall,
                )
            )
        return spans

    def cavity(self, centres, dx):
        # The margin is outwards: a centre on the inner surface is not strictly inside the wall.
        spans = [(lo / dx, hi / dx) for lo, hi in self._inner(math.inf)]
        return self.outer(centres, dx) & _within(centres, spans, -_TOLERANCE)

    def walls(self):
        found = []
        for axis, (lo, hi) in enumerate(self.spans()):
            sides = {side.sign for side in self.open_faces if side.axis == axis}
            if -1 not in sides:
                found.append((axis, (lo, lo + self.wall)))
            if 1 not in sides:
                found.append((axis, (hi - self.wall, hi)))
        return found

    def smallest(self) -> float:
        return min(self.wall, *(hi - lo for lo, hi in self._inner(0.0)))

    def measures(self):
        volume, area = super().measures()
        lengths = [hi - lo for lo, hi in self._inner(0.0)]
        inner_volume, inner_area = _block_measures(lengths)
        # An open side is a hole of the size of the cavity, missing from the outer surface and
        # from the inner one.
        holes = sum(math.prod(lengths[a] for a in _others(side.axis)) for side in self.open_faces)
        return volume - inner_volume, area + inner_area - 2.0 * holes


@dataclass(frozen=True)
class Cylinder(_Object):
    """A solid cylinder, or a tube.

    Args:
        axis: 0, 1 or 2, the direction of its length.
        centre: Of its section, on the two other axes in increasing order.
        radius: Outer radius.
        span: From where to where along ``axis``.
        wall: Thickness of a tube's wall, taken inwards; ``None`` is a solid cylinder.
        capped: Whether a tube has an end wall, of the same thickness, at its low and high ends.
            With both it is closed, and must not leak.
    """

    id: str
    axis: int
    centre: tuple[float, float]
    radius: float
    span: Span
    wall: float | None = None
    capped: tuple[bool, bool] = (False, False)

    def __post_init__(self) -> None:
        if self.axis not in (0, 1, 2):
            raise ValueError(f"{self.id}: axis must be 0, 1 or 2, got {self.axis!r}")
        _check_positive(self.id, "radius", self.radius)
        _check_spans(self.id, [self.span])
        if self.wall is None:
            if any(self.capped):
                raise ValueError(f"{self.id}: only a tube, with a wall, can be capped")
            return
        _check_positive(self.id, "wall", self.wall)
        lo, hi = self._inner(0.0)
        if self.wall >= self.radius or hi <= lo:
            raise ValueError(f"{self.id}: walls of {self.wall} m leave no room inside")

    @property
    def hollow(self) -> bool:
        return self.wall is not None

    @property
    def open_sides(self):
        if self.wall is None:
            return frozenset()
        ends = [side for side in Side if side.axis == self.axis]
        return frozenset(side for side in ends if not self.capped[side.sign > 0])

    def air_volume(self) -> float | None:
        if self.wall is None:
            return None
        lo, hi = self._inner(0.0)
        return math.pi * (self.radius - self.wall) ** 2 * (hi - lo)

    def spans(self) -> list[Span]:
        spans = [self.span] * 3
        for axis, centre in zip(_others(self.axis), self.centre, strict=True):
            spans[axis] = (centre - self.radius, centre + self.radius)
        return spans

    def _inner(self, beyond: float) -> Span:
        assert self.wall is not None
        lo, hi = self.span
        return (
            lo + self.wall if self.capped[0] else lo - beyond,
            hi - self.wall if self.capped[1] else hi + beyond,
        )

    def _distance(self, centres, dx) -> np.ndarray:
        a, b = (
            centres[axis] - centre / dx
            for axis, centre in zip(_others(self.axis), self.centre, strict=True)
        )
        return np.sqrt(a**2 + b**2)

    def _along(self, centres, span: Span, dx: float, margin: float) -> np.ndarray:
        along = centres[self.axis]
        return (along > span[0] / dx + margin) & (along < span[1] / dx - margin)

    def outer(self, centres, dx):
        inside = self._distance(centres, dx) < self.radius / dx - _TOLERANCE
        return inside & self._along(centres, self.span, dx, _TOLERANCE)

    def cavity(self, centres, dx):
        if self.wall is None:
            return None
        inside = self._distance(centres, dx) < (self.radius - self.wall) / dx + _TOLERANCE
        inside = inside & self._along(centres, self._inner(math.inf), dx, -_TOLERANCE)
        return self.outer(centres, dx) & inside

    def walls(self):
        lo, hi = self.span
        found = []
        if self.capped[0]:
            found.append((self.axis, (lo, lo + self.wall)))
        if self.capped[1]:
            found.append((self.axis, (hi - self.wall, hi)))
        return found

    def curved_wall(self):
        return self.wall

    def smallest(self) -> float:
        sizes = [2.0 * self.radius, self.span[1] - self.span[0]]
        if self.wall is not None:
            lo, hi = self._inner(0.0)
            sizes += [self.wall, 2.0 * (self.radius - self.wall), hi - lo]
        return min(sizes)

    def measures(self):
        def cylinder(radius, length):
            section = math.pi * radius**2
            return section * length, 2.0 * math.pi * radius * length + 2.0 * section

        volume, area = cylinder(self.radius, self.span[1] - self.span[0])
        if self.wall is None:
            return volume, area
        lo, hi = self._inner(0.0)
        inner_radius = self.radius - self.wall
        inner_volume, inner_area = cylinder(inner_radius, hi - lo)
        holes = self.capped.count(False) * math.pi * inner_radius**2
        return volume - inner_volume, area + inner_area - 2.0 * holes


@dataclass(frozen=True)
class Sphere(_Object):
    """A solid sphere."""

    id: str
    centre: Point
    radius: float

    def __post_init__(self) -> None:
        _check_positive(self.id, "radius", self.radius)

    def spans(self) -> list[Span]:
        return [(c - self.radius, c + self.radius) for c in self.centre]

    def outer(self, centres, dx):
        squared = sum((x - c / dx) ** 2 for x, c in zip(centres, self.centre, strict=True))
        return np.sqrt(squared) < self.radius / dx - _TOLERANCE

    def smallest(self) -> float:
        return 2.0 * self.radius

    def measures(self):
        return 4.0 / 3.0 * math.pi * self.radius**3, 4.0 * math.pi * self.radius**2


@dataclass(frozen=True)
class Baffle(_Object):
    """A plate across ``axis``.

    Args:
        axis: The direction of its thickness.
        span: From where to where along ``axis``.
        extent: Its spans on the two other axes, in increasing order. ``None`` crosses the whole
            grid, the absorbing layer included, so that nothing goes round it: an infinite baffle.
    """

    id: str
    axis: int
    span: Span
    extent: tuple[Span, Span] | None = None

    def __post_init__(self) -> None:
        if self.axis not in (0, 1, 2):
            raise ValueError(f"{self.id}: axis must be 0, 1 or 2, got {self.axis!r}")
        _check_spans(self.id, [self.span, *(self.extent or ())])

    def spans(self) -> list[Span]:
        spans = [self.span] * 3
        across = self.extent or ((-math.inf, math.inf),) * 2
        for axis, span in zip(_others(self.axis), across, strict=True):
            spans[axis] = span
        return spans

    def outer(self, centres, dx):
        return _within(centres, [(lo / dx, hi / dx) for lo, hi in self.spans()], _TOLERANCE)

    def walls(self):
        return [(self.axis, self.span)]

    def smallest(self) -> float:
        return min(hi - lo for lo, hi in self.spans())

    def measures(self):
        if self.extent is None:
            return None
        return _block_measures([hi - lo for lo, hi in self.spans()])


@dataclass(frozen=True)
class Disc:
    """A round membrane: flat, or a cone, a dome, or both, moving as one rigid piece.

    From its edge, level with the front of the wall, the cone goes ``cone_depth`` inwards, down to
    ``dome_radius`` or to a point if there is no dome. The dome starts there and its middle is
    ``dome_depth`` further out, or in when it is negative. A dome alone has the ``dome_radius`` of
    the whole membrane and no ``cone_depth``.
    """

    radius: float
    cone_depth: float = 0.0
    dome_radius: float = 0.0
    dome_depth: float = 0.0

    def __post_init__(self) -> None:
        _check_positive("disc", "radius", self.radius)
        if not (self.cone_depth >= 0.0 and math.isfinite(self.cone_depth)):
            raise ValueError(f"disc: cone_depth must not be negative, got {self.cone_depth}")
        if not 0.0 <= self.dome_radius <= self.radius:
            raise ValueError(
                f"disc: dome_radius must be from 0 to the radius, {self.radius:g}, "
                f"got {self.dome_radius}"
            )
        if not math.isfinite(self.dome_depth):
            raise ValueError(f"disc: dome_depth must be finite, got {self.dome_depth}")
        if self.dome_depth and not self.dome_radius:
            raise ValueError("disc: a dome_depth needs a dome_radius")
        if self.cone_depth and self.dome_radius == self.radius:
            raise ValueError("disc: a cone needs a dome_radius smaller than the radius")

    @property
    def area(self) -> float:
        """The projected area: what moves air along the axis, whatever the shape."""
        return math.pi * self.radius**2

    @property
    def half_widths(self) -> tuple[float, float]:
        return (self.radius, self.radius)

    @property
    def is_flat(self) -> bool:
        return self.cone_depth == 0.0 and self.dome_depth == 0.0

    @property
    def depth(self) -> float:
        """Between its furthest points along the axis, its edge included, in metres."""
        ends = (0.0, self.cone_depth, self.cone_depth - self.dome_depth)
        return max(ends) - min(ends)

    def contains(self, a: np.ndarray, b: np.ndarray, dx: float) -> np.ndarray:
        """``a`` and ``b`` are distances from the centre along the two axes, in cells."""
        return np.sqrt(a**2 + b**2) < self.radius / dx - _TOLERANCE

    def inwards(self, a: np.ndarray, b: np.ndarray, dx: float) -> np.ndarray:
        """How far its front is behind that of the wall at these places, in cells; negative when it
        stands out."""
        r = np.sqrt(a**2 + b**2) * dx
        if self.dome_radius == self.radius:
            cone = np.zeros_like(r)
        else:
            cone = self.cone_depth * (self.radius - r) / (self.radius - self.dome_radius)
        if not self.dome_radius:
            return cone / dx
        height = self.dome_depth * np.sqrt(np.maximum(0.0, 1.0 - (r / self.dome_radius) ** 2))
        return np.where(r < self.dome_radius, self.cone_depth - height, cone) / dx


@dataclass(frozen=True)
class Rect:
    """A flat rectangular membrane, its sides along the two axes in increasing order."""

    width: float
    height: float

    def __post_init__(self) -> None:
        _check_positive("rect", "width", self.width)
        _check_positive("rect", "height", self.height)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def half_widths(self) -> tuple[float, float]:
        return (0.5 * self.width, 0.5 * self.height)

    @property
    def is_flat(self) -> bool:
        return True

    def contains(self, a: np.ndarray, b: np.ndarray, dx: float) -> np.ndarray:
        return (np.abs(a) < 0.5 * self.width / dx - _TOLERANCE) & (
            np.abs(b) < 0.5 * self.height / dx - _TOLERANCE
        )


@dataclass(frozen=True)
class Membrane:
    """A piston through a flat wall of another object.

    A flat one is as thick as the wall. A cone or a dome is one cell thick, more where it is steep
    so that it has no hole, and its edge is level with the front of the wall: the hole of the wall
    is open behind it.

    Args:
        host: The ``id`` of that object.
        face: The side of the host the front of the membrane looks to.
        centre: On the two other axes, in increasing order.
        shape: :class:`Disc` or :class:`Rect`.
    """

    id: str
    host: str
    face: Side
    centre: tuple[float, float]
    shape: Disc | Rect

    def __post_init__(self) -> None:
        object.__setattr__(self, "face", Side(self.face))


# -- the results -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class ObjectReport:
    """An object as asked and as built. Volumes in m^3 and areas in m^2, of the material.

    ``volume`` and ``area`` are ``None`` for a baffle across the whole grid. ``grid_area`` counts
    every face of the staircase, so on a curved surface it stays above the true area at any ``dx``.
    The hole a cone or a dome leaves in the wall is taken off its host. ``smallest`` is the smallest
    dimension, walls included, in cells. ``air_volume`` is that of the cavity without its membranes,
    ``None`` for a solid object.
    """

    id: str
    volume: float | None
    grid_volume: float
    area: float | None
    grid_area: float
    smallest: float
    air_volume: float | None
    grid_air_volume: float | None


@dataclass(frozen=True)
class MembraneReport:
    """A membrane as asked and as built.

    ``grid_area`` is the ``Sd`` of the simulation, which the force and the flow both use.
    ``centre_offset`` is the distance in metres between the centre of its cells and the one asked.
    ``thickness_cells`` is that of its thinnest part. ``depth`` and ``grid_depth`` are between its
    furthest points along its axis, in metres, 0 when it is flat.
    """

    id: str
    area: float
    grid_area: float
    centre_offset: float
    thickness_cells: int
    depth: float
    grid_depth: float


@dataclass(frozen=True)
class GeometryReport:
    """How close the grid is to the request. ``size`` is the physical domain actually simulated."""

    size: Point
    objects: tuple[ObjectReport, ...]
    membranes: tuple[MembraneReport, ...]
    warnings: tuple[str, ...]


@dataclass(frozen=True, eq=False)
class BuiltGeometry:
    """What a solver needs.

    Attributes:
        grid: Includes the absorbing layer.
        rigid_cells: The mask of solid cells, plugs included.
        obstacle_admittance: For the solver's argument of that name, or ``None`` when no object
            absorbs: it costs 8 bytes per cell.
        membranes: For ``add_membrane``, by the ``id`` of each membrane.
        cpml_cells, absorbing: For the solver's ``AbsorbingBoundary``: its ``thickness`` and
            ``faces``. The grid is padded for exactly these, so give the solver no others.
        report: What the staircase changed.
    """

    grid: Grid
    rigid_cells: np.ndarray
    obstacle_admittance: np.ndarray | None
    membranes: dict[str, MembraneFaces]
    cpml_cells: int
    absorbing: tuple[tuple[int, int], ...]
    report: GeometryReport

    def to_grid(self, point: Point) -> Point:
        """A point of the physical domain, in the solver's frame.

        Raises:
            ValueError: If it is outside the domain, or in a solid cell, where a source is silent
                and a microphone reads zero.
        """
        shifted = []
        for axis, (x, size) in enumerate(zip(point, self.report.size, strict=True)):
            margin = _TOLERANCE * self.grid.dx
            if not -margin <= x <= size + margin:
                raise ValueError(f"{point} is outside the domain of {self.report.size} m")
            # To the centre of the first or last cell: an edge is in it, not in the layer beyond.
            x = min(max(x, 0.5 * self.grid.dx), size - 0.5 * self.grid.dx)
            shifted.append(x + _padding(self.cpml_cells, self.absorbing, axis)[0] * self.grid.dx)
        moved = (shifted[0], shifted[1], shifted[2])
        if self.rigid_cells[self.grid.cell_index(moved)]:
            raise ValueError(f"{point} is in a solid cell")
        return moved


# -- the builder -----------------------------------------------------------------------------------


def lattice_dx(
    max_frequency: float,
    thicknesses: Sequence[float] = (),
    sound_speed: float = 343.0,
    points_per_wavelength: float = 8.0,
) -> float:
    """The largest ``dx`` that resolves ``max_frequency`` and gives whole cells to each thickness.

    Raises:
        ValueError: If that takes more than 4 times the resolution the frequency needs, that is 256
            times the work: better to change a thickness, or to leave it out and accept its error.
    """
    if not (max_frequency > 0.0 and sound_speed > 0.0 and points_per_wavelength > 0.0):
        raise ValueError("the frequency, speed and points per wavelength must be positive")
    if any(not (t > 0.0 and math.isfinite(t)) for t in thicknesses):
        raise ValueError(f"thicknesses must be finite and positive, got {list(thicknesses)}")
    coarsest = sound_speed / (points_per_wavelength * max_frequency)
    if not thicknesses:
        return coarsest
    thinnest = min(thicknesses)
    count = max(1, math.ceil(thinnest / coarsest - _TOLERANCE))
    while thinnest / count >= coarsest / 4.0:
        dx = thinnest / count
        if all(_is_whole(t / dx) for t in thicknesses):
            return dx
        count += 1
    raise ValueError(
        f"no dx between {coarsest / 4.0:.3g} and {coarsest:.3g} m divides all of "
        f"{list(thicknesses)} m"
    )


def _is_whole(cells: float) -> bool:
    return abs(cells - round(cells)) <= _TOLERANCE * max(1.0, cells)


def _padding(cells: int, absorbing: Iterable[tuple[int, int]], axis: int) -> tuple[int, int]:
    """Cells of absorbing layer before and after the physical domain on one axis."""
    absorbing = tuple(absorbing)
    return (cells * ((axis, 0) in absorbing), cells * ((axis, 1) in absorbing))


@dataclass
class _Raster:
    """The cells of an object, over its bounding box only: a mask per object of the whole grid
    would cost more than the simulation when there are many."""

    window: tuple[slice, slice, slice]
    outer: np.ndarray
    solid: np.ndarray


@dataclass
class _Plug:
    """A membrane on the grid. Each array has one cell a row, as three grid indices.

    ``opened`` are the cells of the wall it leaves empty. ``front_air`` is the air in the hollow of
    a cone, which is outside the host although within its walls, and ``back_air`` the air under a
    dome that stands out, which is inside the host although beyond them. ``shaped`` is false for a
    flat one, which fills the hole of the wall.
    """

    cells: np.ndarray
    opened: np.ndarray
    front_air: np.ndarray
    back_air: np.ndarray
    shaped: bool
    report: MembraneReport

    @property
    def hole(self) -> np.ndarray:
        """All the cells nothing else may be in."""
        return np.concatenate([self.cells, self.opened])


def _faces(
    shape: Disc | Rect,
    offsets: Sequence[np.ndarray],
    section: np.ndarray,
    first: int,
    last: int,
    dx: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Where the front and the back of a membrane are in each column of its section, as depths in
    cells. The wall is from ``first`` to ``last``.

    Air goes from cell to cell through their faces. So it would pass between two columns side by
    side, or between one and the wall, if the back of one were in front of the front of the other.
    """
    if shape.is_flat:
        ones = np.ones(np.count_nonzero(section), dtype=np.int64)
        return first * ones, last * ones
    inwards = shape.inwards(offsets[0][:, None], offsets[1][None, :], dx)
    # As for any object, a centre on the surface is air: the first solid one is strictly behind it.
    front = first + np.floor(inwards - 0.5 + _TOLERANCE).astype(np.int64) + 1
    # One more column around, which is the wall.
    inside = np.pad(section, 1)
    fronts = np.pad(front, 1)
    fronts[~inside] = first
    neighbours = [(shift, axis) for axis in (0, 1) for shift in (-1, 1)]
    edge = np.any([~np.roll(inside, *side) for side in neighbours], axis=0)
    fronts[edge & inside] = np.minimum(fronts[edge & inside], last)
    deepest = np.max([np.roll(fronts, *side) for side in neighbours], axis=0)
    backs = np.maximum(fronts + 1, deepest)
    return fronts[inside], backs[inside]


class _Builder:
    def __init__(self, size, dx, cpml_cells, absorbing) -> None:
        self.dx = dx
        # To the nearest, and a half down: the last centre is then always before the edge asked, so
        # an object that ends there reaches the last cell.
        self.cells = [max(1, math.ceil(length / dx - 0.5 - _TOLERANCE)) for length in size]
        self.pads = [_padding(cpml_cells, absorbing, axis) for axis in range(3)]
        shape = [n + low + high for n, (low, high) in zip(self.cells, self.pads, strict=True)]
        self.grid = Grid(dx, *shape)
        self.problems: list[str] = []
        self.warnings: list[str] = []
        self.size = tuple(n * dx for n in self.cells)
        #: What an object may go to: the edge asked, or the one built when it is further.
        self.edges = [max(pair) for pair in zip(size, self.size, strict=True)]
        for axis, (asked, built) in enumerate(zip(size, self.size, strict=True)):
            if not _is_whole(asked / dx):
                self.warnings.append(
                    f"domain: {asked:g} m along {'xyz'[axis]} is not a whole number of cells, "
                    f"{built:.6g} m is simulated"
                )

    def centres(self, axis: int, window: slice = slice(None)) -> np.ndarray:
        """Centres of the grid's cells, in cells from the origin of the physical domain."""
        return np.arange(self.grid.shape[axis])[window] + 0.5 - self.pads[axis][0]

    def window(self, item: _Object) -> list[slice]:
        """The cells of the bounding box of an object, cut at the edges of the grid."""
        window = []
        for axis, span in enumerate(item.spans()):
            n, low = self.grid.shape[axis], self.pads[axis][0]
            # Cut first: an end may be infinite, or so far that it is once divided by dx.
            first, last = (min(max(end / self.dx, -low), n - low) for end in span)
            window.append(slice(math.floor(first) + low, math.ceil(last) + low))
        return window

    def rasterise(self, item: _Object) -> _Raster:
        window = self.window(item)
        centres = [
            self.centres(axis, part).reshape([-1 if a == axis else 1 for a in range(3)])
            for axis, part in enumerate(window)
        ]
        shape = tuple(part.stop - part.start for part in window)
        outer = np.broadcast_to(item.outer(centres, self.dx), shape)
        cavity = item.cavity(centres, self.dx)
        return _Raster(tuple(window), outer, outer if cavity is None else outer & ~cavity)

    def check_object(self, item: _Object, raster: _Raster) -> None:
        for axis, (lo, hi) in enumerate(item.spans()):
            for value in (lo, hi):
                beyond = max(-value, value - self.edges[axis]) / self.dx
                if math.isfinite(value) and beyond > _TOLERANCE:
                    self.problems.append(
                        f"{item.id}: {value:g} m along {'xyz'[axis]} is outside the domain, "
                        f"0 to {self.edges[axis]:g} m"
                    )
        if not raster.solid.any():
            self.problems.append(f"{item.id}: no cell centre is inside it, use a smaller dx")
            return
        self._check_walls(item)
        self._check_cavity(item, raster)

    def _check_cavity(self, item: _Object, raster: _Raster) -> None:
        asked = item.air_volume()
        if asked is None:
            return
        built = self.air_in(raster)
        if not built:
            self.problems.append(f"{item.id}: no cell centre is in its cavity, use a smaller dx")
        elif abs(built / asked - 1.0) > _SIZE_WARNING:
            self.warnings.append(
                f"{item.id}: the volume inside is {100.0 * (built / asked - 1.0):+.0f} % off, "
                f"{built:.4g} m3 instead of {asked:.4g}: use inner sizes that are multiples of dx"
            )

    def physical(self, raster: _Raster) -> tuple[slice, slice, slice]:
        """The part of a raster that is in the physical domain: a baffle also crosses the layer."""
        return tuple(  # type: ignore[return-value]
            slice(max(low - part.start, 0), max(low + n - part.start, 0))
            for part, n, (low, _) in zip(raster.window, self.cells, self.pads, strict=True)
        )

    def air_in(self, raster: _Raster) -> float:
        """Volume of the cavity, in m^3."""
        part = self.physical(raster)
        return int(np.count_nonzero(raster.outer[part] & ~raster.solid[part])) * self.dx**3

    def inside(self, axis: int, span: Span) -> int:
        """How many centres are strictly inside a span."""
        centres, (lo, hi) = self.centres(axis), span
        inside = (centres > lo / self.dx + _TOLERANCE) & (centres < hi / self.dx - _TOLERANCE)
        return int(np.count_nonzero(inside))

    def _check_walls(self, item: _Object) -> None:
        inexact = []
        for axis, (lo, hi) in item.walls():
            count, asked = self.inside(axis, (lo, hi)), (hi - lo) / self.dx
            where = f"{item.id}: the wall from {lo:g} to {hi:g} m along {'xyz'[axis]}"
            if count == 0:
                # One cell thick or more, both its surfaces are on centres, which are then air.
                needs = "a smaller dx"
                if asked > 1.0 - _TOLERANCE:
                    needs = "a shift of half a cell, or a dx that divides its position"
                self.problems.append(
                    f"{where} has no cell, it is {asked:.3g} cells thick: it needs {needs}"
                )
            elif abs(count - asked) > _TOLERANCE * max(1.0, asked):
                inexact.append(f"{where} is {asked:.3g} cells thick and becomes {count}")
        for axis, (lo, hi) in item.extents():
            count, asked = self.inside(axis, (lo, hi)), (hi - lo) / self.dx
            if abs(count / asked - 1.0) > _SIZE_WARNING:
                inexact.append(
                    f"{item.id}: along {'xyz'[axis]} it is {asked:.3g} cells thick and becomes "
                    f"{count}"
                )
        self.warnings += inexact
        curved = item.curved_wall()
        if curved is not None:
            asked = curved / self.dx
            if asked < 1.0 - _TOLERANCE:
                self.problems.append(
                    f"{item.id}: its round wall is {asked:.3g} cells thick, at least 1 is needed"
                )
            elif not _is_whole(asked):
                self.warnings.append(
                    f"{item.id}: its round wall is {asked:.3g} cells thick, so uneven on the grid"
                )

    def check_leaks(
        self, item: _Object, raster: _Raster, rigid: np.ndarray, plugs: Sequence[_Plug]
    ) -> None:
        """Air must not go from the cavity of an object to the outside, except by its open sides.

        Any way out crosses, somewhere, from an air cell of the outer region to an air cell that is
        not in it, through one face. So it is enough to look at those pairs, with no flood fill.
        ``plugs`` are its membranes, whose shape moves the limit between the two.
        """
        # One more cell around, where the grid has one: past the grid's edge there is a rigid wall.
        low = np.array([part.start for part in raster.window])
        high = np.array([part.stop for part in raster.window])
        for plug in plugs:
            if len(plug.back_air):  # under a dome, so maybe past the bounding box of the host
                low = np.minimum(low, plug.back_air.min(axis=0))
                high = np.maximum(high, plug.back_air.max(axis=0) + 1)
        window = tuple(
            slice(int(max(a - 1, 0)), int(min(b + 1, n)))
            for a, b, n in zip(low, high, self.grid.shape, strict=True)
        )
        inside = np.zeros([part.stop - part.start for part in window], dtype=bool)
        inside[
            tuple(
                slice(part.start - around.start, part.stop - around.start)
                for part, around in zip(raster.window, window, strict=True)
            )
        ] = raster.outer
        start = [part.start for part in window]
        for plug in plugs:
            inside[tuple((plug.front_air - start).T)] = False
            inside[tuple((plug.back_air - start).T)] = True
        air = ~rigid[window]
        for axis in range(3):
            lower = tuple(slice(None, -1) if a == axis else slice(None) for a in range(3))
            upper = tuple(slice(1, None) if a == axis else slice(None) for a in range(3))
            out = [(inside[upper], inside[lower]), (inside[lower], inside[upper])]  # by -, by +
            way_out = np.zeros_like(inside[lower])
            for side in Side:
                if side.axis == axis and side not in item.open_sides:
                    within, beyond = out[side.sign > 0]
                    way_out |= within & ~beyond
            leak = air[lower] & air[upper] & way_out
            if leak.any():
                cell = np.argwhere(leak)[0] + start
                point = [
                    float((i + 0.5 - pad[0]) * self.dx)
                    for i, pad in zip(cell, self.pads, strict=True)
                ]
                self.problems.append(
                    f"{item.id}: its wall leaks through {np.count_nonzero(leak)} cell "
                    f"faces along {'xyz'[axis]}, one near ({', '.join(f'{x:.4g}' for x in point)}) "
                    "m: make the wall thicker, or dx smaller"
                )
                return

    def report_object(self, item: _Object, raster: _Raster, plugs: Sequence[_Plug]) -> ObjectReport:
        """``plugs`` are its membranes."""
        air = self.air_in(raster) if item.hollow else None
        opened = [plug.opened for plug in plugs if len(plug.opened)]
        if opened:
            solid = raster.solid.copy()
            solid[tuple((np.concatenate(opened) - [part.start for part in raster.window]).T)] = (
                False
            )
            raster = _Raster(raster.window, raster.outer, solid)
        solid = raster.solid[self.physical(raster)]
        faces = 0
        for axis, (lo, _) in enumerate(item.spans()):
            # Every change between solid and not, the object's own edges included unless it goes on
            # past the domain.
            edges = [(0, 0)] * 3
            if lo != -math.inf:
                edges[axis] = (1, 1)
            faces += int(np.count_nonzero(np.diff(np.pad(solid, edges), axis=axis)))
        volume, area = item.measures() or (None, None)
        return ObjectReport(
            id=item.id,
            volume=volume,
            grid_volume=int(np.count_nonzero(solid)) * self.dx**3,
            area=area,
            grid_area=faces * self.dx**2,
            smallest=item.smallest() / self.dx,
            air_volume=item.air_volume(),
            grid_air_volume=air,
        )

    def plug(self, membrane: Membrane, item: _Object, host: _Raster) -> _Plug | None:
        """The cells of the membrane, and those of the host it replaces."""
        axis, sign = membrane.face.axis, membrane.face.sign
        if membrane.face in item.open_sides:
            self.problems.append(
                f"{membrane.id}: {item.id} has no wall on its side {membrane.face}"
            )
            return None
        across = _others(axis)
        for a, c, half in zip(across, membrane.centre, membrane.shape.half_widths, strict=True):
            # Part of it would be cut off with no other sign than its area.
            if min(c - half, self.size[a] - c - half) < -_TOLERANCE * self.dx:
                self.problems.append(f"{membrane.id}: it goes out of the domain")
                return None
        offsets = [
            self.centres(a, host.window[a]) - c / self.dx
            for a, c in zip(across, membrane.centre, strict=True)
        ]
        # The whole section, to know when the membrane is wider than its host.
        full = [self.centres(a) - c / self.dx for a, c in zip(across, membrane.centre, strict=True)]
        section = membrane.shape.contains(offsets[0][:, None], offsets[1][None, :], self.dx)
        wanted = np.count_nonzero(
            membrane.shape.contains(full[0][:, None], full[1][None, :], self.dx)
        )
        if not wanted:
            self.problems.append(f"{membrane.id}: no cell centre is inside it, use a smaller dx")
            return None

        # Columns of the host's cells under the membrane, from the front inwards.
        columns = np.moveaxis(host.solid, axis, 0)[:, section]
        if sign > 0:
            columns = columns[::-1]
        first = columns.argmax(axis=0)  # where each one meets the host
        if np.count_nonzero(section) < wanted or not columns.any(axis=0).all():
            self.problems.append(f"{membrane.id}: it is wider than its host {membrane.host}")
            return None
        # Length of the run of solid cells that starts there: it stops at the first air cell.
        order = np.arange(len(columns))[:, None]
        after = (order >= first) & ~columns
        last = np.where(after.any(axis=0), after.argmax(axis=0), len(columns))
        if np.ptp(first) or np.ptp(last):
            self.problems.append(
                f"{membrane.id}: the wall of {membrane.host} behind it is not flat and of one "
                "thickness: a curved side, or a membrane that reaches another wall"
            )
            return None

        front, back = _faces(membrane.shape, offsets, section, int(first[0]), int(last[0]), self.dx)
        a, b = (index.astype(np.int64) for index in np.nonzero(section))

        def cells(start, stop) -> np.ndarray:
            """Those from ``start`` to ``stop``, depths in each column of the section."""
            counts = np.maximum(stop - start, 0)
            column = np.repeat(np.arange(a.size), counts)
            depth = np.arange(column.size) - np.repeat(np.cumsum(counts) - counts, counts)
            depth += np.repeat(start, counts)
            window = host.window[axis]
            index = np.zeros((column.size, 3), dtype=np.int64)
            index[:, axis] = window.stop - 1 - depth if sign > 0 else window.start + depth
            index[:, across[0]] = a[column] + host.window[across[0]].start
            index[:, across[1]] = b[column] + host.window[across[1]].start
            return index

        plug = cells(front, back)
        if np.any((plug[:, axis] < 0) | (plug[:, axis] >= self.grid.shape[axis])):
            self.problems.append(f"{membrane.id}: it goes out of the domain")
            return None
        # Behind the wall, where only a shape goes.
        beyond = np.arange(len(columns))[:, None]
        if np.any(columns & (beyond >= last) & (beyond < back)):
            self.problems.append(f"{membrane.id}: it is so deep that it touches {membrane.host}")
            return None

        ends = (0, int(front.min() - first[0]), int(front.max() - first[0]))  # 0 is the edge
        shape = membrane.shape
        report = MembraneReport(
            id=membrane.id,
            area=shape.area,
            grid_area=a.size * self.dx**2,
            centre_offset=self.dx * float(np.hypot(offsets[0][a].mean(), offsets[1][b].mean())),
            thickness_cells=int((back - front).min()),
            depth=0.0 if shape.is_flat else shape.depth,
            grid_depth=self.dx * (max(ends) - min(ends)),
        )
        error = report.grid_area / report.area - 1.0
        if abs(error) > _SIZE_WARNING:
            self.warnings.append(
                f"{membrane.id}: its area on the grid is {100.0 * error:+.1f} % off, "
                f"{report.grid_area:.4g} m2 instead of {report.area:.4g}"
            )
        off = abs(report.grid_depth - report.depth) / self.dx
        if off > 1.0 + _TOLERANCE or (report.depth and not report.grid_depth):
            self.warnings.append(
                f"{membrane.id}: its shape is {report.grid_depth:.4g} m deep on the grid instead "
                f"of {report.depth:.4g}: a smaller dx would keep it"
            )
        return _Plug(
            cells=plug,
            opened=np.concatenate(
                [cells(first, np.minimum(front, last)), cells(np.maximum(back, first), last)]
            ),
            front_air=cells(first, front),
            back_air=cells(back, first),
            shaped=not shape.is_flat,
            report=report,
        )

    def touching(self, one: _Plug, other: _Plug) -> bool:
        """Whether two membranes are side by side, with no wall between them."""
        mine = np.ravel_multi_index(tuple(one.hole.T), self.grid.shape)
        for step in np.vstack([np.eye(3, dtype=np.int64), -np.eye(3, dtype=np.int64)]):
            moved = np.ravel_multi_index(
                tuple((other.hole + step).T), self.grid.shape, mode="clip"
            )  # clipped, a cell stays in its own hole
            if np.isin(moved, mine).any():
                return True
        return False

    def in_layer(self, cells: np.ndarray) -> bool:
        """Whether any of these cells (flat indices) is in the absorbing layer."""
        return any(
            np.any((index < low) | (index >= low + n))
            for index, n, (low, _) in zip(
                np.unravel_index(cells, self.grid.shape), self.cells, self.pads, strict=True
            )
        )


def build_size(
    size: Point,
    dx: float,
    objects: Sequence[_Object] = (),
    membranes: int = 0,
    cpml_cells: int = 0,
    absorbing: tuple[tuple[int, int], ...] = FACES,
    absorption: bool = False,
) -> tuple[Grid, int]:
    """The grid :func:`build_geometry` would use and the bytes it would need at most, from numbers
    only: nothing is allocated, whatever the size.

    ``membranes`` is their number, ``absorption`` whether some object absorbs.
    """
    builder = _Builder(size, dx, cpml_cells, tuple(absorbing) if cpml_cells else ())
    cells = builder.grid.n_cells
    # The mask, and 8 bytes of admittance.
    needed = cells * (1 + 8 * absorption)
    making = 3 * cells if membranes else 0  # a plug, and two masks while its faces are sought
    for item in objects:
        window = math.prod(part.stop - part.start for part in builder.window(item))
        # Two masks over its window, kept until the end, and a few more bytes while they are made:
        # three distances in fp64 for a sphere, else masks.
        needed += 2 * window
        making = max(making, (26 if isinstance(item, Sphere) else 4) * window)
    needed += making
    return builder.grid, needed


def build_geometry(
    size: Point,
    dx: float,
    objects: Sequence[_Object] = (),
    membranes: Sequence[Membrane] = (),
    cpml_cells: int = 0,
    absorbing: tuple[tuple[int, int], ...] = FACES,
    absorption: Mapping[str, float] | None = None,
) -> BuiltGeometry:
    """Rasterise objects and membranes on a grid of spacing ``dx``.

    Objects may overlap: the solid is their union. A membrane may not overlap anything but its host.

    Args:
        size: The physical domain in metres, rounded to whole cells.
        dx: See :func:`lattice_dx`.
        objects: :class:`Box`, :class:`SolidBox`, :class:`Cylinder`, :class:`Sphere` or
            :class:`Baffle`, each with its own ``id``.
        membranes: Each with its own ``id`` too.
        cpml_cells: Thickness of the absorbing layer, added around the physical domain.
        absorbing: The ``(axis, side)`` pairs it is added on, all six by default.
        absorption: Normal-incidence absorption coefficient of the surface of some objects, by
            ``id``; the others are rigid. Where objects overlap, the last one listed gives its own
            to the cells they share. Membranes stay rigid, whatever their host. It has no effect in
            the absorbing layer.

    Raises:
        GeometryError: With every problem found.
    """
    if not (dx > 0.0 and math.isfinite(dx)):
        raise ValueError(f"dx must be finite and positive, got {dx}")
    if len(size) != 3 or not all(length > 0.0 and math.isfinite(length) for length in size):
        raise ValueError(f"size must be three finite and positive lengths, got {size}")
    if cpml_cells < 0:
        raise ValueError(f"cpml_cells must not be negative, got {cpml_cells}")
    if unknown := set(absorbing) - set(FACES):
        raise ValueError(f"absorbing must hold (axis, side) pairs, got {sorted(unknown)}")
    absorbing = tuple(absorbing) if cpml_cells else ()
    names = [item.id for item in (*objects, *membranes)]
    if len(set(names)) < len(names):
        raise GeometryError(
            [f"the id {n!r} is used twice" for n in sorted(set(names)) if names.count(n) > 1]
        )

    absorption = {name: admittance_from_absorption(a) for name, a in (absorption or {}).items()}
    if unknown_ids := set(absorption) - {item.id for item in objects}:
        raise ValueError(f"absorption is given for {sorted(unknown_ids)}, which are not objects")

    builder = _Builder(size, dx, cpml_cells, absorbing)
    rigid = np.zeros(builder.grid.shape, dtype=bool)
    rasters: dict[str, _Raster] = {}
    for item in objects:
        raster = rasters[item.id] = builder.rasterise(item)
        builder.check_object(item, raster)
        rigid[raster.window] |= raster.solid
    admittance = None
    if any(absorption.values()):
        admittance = np.zeros(builder.grid.shape)
        for item in objects:  # the rigid ones too: they may cover one that absorbs
            raster = rasters[item.id]
            admittance[raster.window][raster.solid] = absorption.get(item.id, 0.0)

    # All the membranes are placed before any looks for the air on its two sides: another may be
    # there, whichever was listed first.
    by_id = {item.id: item for item in objects}
    plugs: dict[str, _Plug] = {}
    for membrane in membranes:
        host = rasters.get(membrane.host)
        if host is None:
            builder.problems.append(f"{membrane.id}: there is no object {membrane.host!r}")
            continue
        built = builder.plug(membrane, by_id[membrane.host], host)
        if built is None:
            continue
        hole = np.zeros_like(rigid)  # what its solid leaves empty included: nothing may be there
        hole[tuple(built.hole.T)] = True
        others = [
            name
            for name, raster in rasters.items()
            if name != membrane.host and np.any(hole[raster.window] & raster.solid)
        ]
        others += [name for name, other in plugs.items() if hole[tuple(other.hole.T)].any()]
        if others:
            builder.problems.append(f"{membrane.id}: it overlaps {', '.join(others)}")
            continue
        # The edge of a shaped one is closed against the wall, which is not where another one is.
        beside = [
            name
            for name, other in plugs.items()
            if built.shaped and other.shaped and builder.touching(built, other)
        ]
        if beside:
            builder.problems.append(
                f"{membrane.id}: there is no wall between it and {', '.join(beside)}: move them "
                "one cell apart"
            )
            continue
        plugs[membrane.id] = built
        if admittance is not None:
            admittance[hole] = 0.0  # the solvers refuse a membrane that absorbs
        rigid[tuple(built.opened.T)] = False
        rigid[tuple(built.cells.T)] = True

    faces: dict[str, MembraneFaces] = {}
    for membrane in membranes:
        if membrane.id not in plugs:
            continue
        plug = np.zeros_like(rigid)
        plug[tuple(plugs[membrane.id].cells.T)] = True
        try:
            found = membrane_faces(rigid, plug, membrane.face.axis, membrane.face.sign, dx)
        except ValueError as error:
            builder.problems.append(f"{membrane.id}: {error}")
            continue
        if builder.in_layer(np.concatenate([found.front, found.back])):
            builder.problems.append(f"{membrane.id}: it touches the absorbing layer")
            continue
        faces[membrane.id] = found

    own = {
        item.id: [plugs[m.id] for m in membranes if m.host == item.id and m.id in plugs]
        for item in objects
    }
    if not builder.problems:  # else a wall already known to be missing is reported twice
        for item in objects:
            if item.hollow:
                builder.check_leaks(item, rasters[item.id], rigid, own[item.id])
    if builder.problems:
        raise GeometryError(builder.problems)
    return BuiltGeometry(
        grid=builder.grid,
        rigid_cells=rigid,
        obstacle_admittance=admittance,
        membranes=faces,
        cpml_cells=cpml_cells if absorbing else 0,
        absorbing=absorbing,
        report=GeometryReport(
            size=builder.size,
            objects=tuple(
                builder.report_object(item, rasters[item.id], own[item.id]) for item in objects
            ),
            membranes=tuple(plug.report for plug in plugs.values()),
            warnings=tuple(builder.warnings),
        ),
    )
