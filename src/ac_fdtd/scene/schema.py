"""Scene files: a whole simulation written in JSON, read and checked before anything is computed.

:func:`load_scene` turns the JSON into a :class:`Scene` of frozen dataclasses. It allocates no field
and runs nothing, so a scene from anyone, a language model included, is safe to load::

    scene = load_scene(Path("scene.json"))      # or a dict, or the JSON text itself

:data:`ANNOTATED_EXAMPLE` shows every field. Lengths are in metres from the minimum corner of the
physical domain, as in :mod:`ac_fdtd.geometry`, and each key ends with its unit.

**Errors.** Whoever wrote the scene needs to fix it in one go, so all the problems are collected in
one :class:`SceneError`. Each has the place in the JSON, what is wrong and how to mend it::

    speakers[0].membrane.face: "x+" is not one of -x, +x, -y, +y, -z, +z (hint: did you mean "+x"?)

An unknown key is an error too: a misspelt optional field would otherwise be ignored in silence.

**Absorption** coefficients are at *normal incidence*, between 0 (rigid) and 1. The value in a table
of materials is usually for sound from all directions, and higher: a surface of 0.15 here has 0.25
there. Use :func:`ac_fdtd.boundaries.random_incidence_absorption` to compare. Walls must be given
one, and a rigid room must say 0: nothing in it takes energy out, so its sound never decays.

**What is not checked here** is all that needs the grid: objects out of the domain, leaks, walls
thinner than a cell, memory and time. ``drive.params`` is for the driver, which checks it itself.

**Files.** A string is always JSON text, never a file name, and a scene cannot name a file of
samples unless ``allow_files`` is set. So a text from outside cannot make this module read the disk.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from ..boundaries import WallAdmittances, admittance_from_absorption
from ..geometry import Baffle, Box, Cylinder, Disc, Membrane, Rect, Side, SolidBox, Sphere
from ..medium import AIR, Medium

__all__ = [
    "ANNOTATED_EXAMPLE",
    "SCHEMA",
    "Axis",
    "Backend",
    "Boundary",
    "Domain",
    "Drive",
    "DriveKind",
    "Dtype",
    "GaussianPulse",
    "GridSpec",
    "Limits",
    "LogSweep",
    "Mic",
    "ObjectType",
    "Quantity",
    "Samples",
    "Scene",
    "SceneError",
    "SceneIssue",
    "SceneObject",
    "Scheme",
    "Sine",
    "Source",
    "Speaker",
    "Waveform",
    "example_scene",
    "load_scene",
]

SCHEMA = "ac-fdtd-scene/1"

# Caps on the request itself. They bound the work done before the cost of the run is estimated.
MAX_SCENE_BYTES = 256 * 1024
MAX_OBJECTS = 64
MAX_SPEAKERS = 16
MAX_SOURCES = 16
MAX_MICS = 64
MAX_SAMPLES = 16384
MAX_CPML_CELLS = 64

#: Unknown keys reported for one object. Finding the closest known key is slow, and a scene of the
#: maximum size can hold tens of thousands of keys.
_MAX_UNKNOWN_KEYS = 10

#: No length, frequency or time of a scene is larger, or smaller than its inverse. Within that, the
#: products and quotients that give the size of the run stay finite.
_LARGEST = 1e12

#: Ids and names become file names and keys of the results, so no separator and no leading dot.
_ID = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.\-]{0,63}")


# -- the vocabulary --------------------------------------------------------------------------------


class Boundary(StrEnum):
    OPEN = "open"
    ROOM = "room"


class Scheme(StrEnum):
    PRESSURE_ONLY = "pressure-only"
    PRESSURE_VELOCITY = "pressure-velocity"


class Backend(StrEnum):
    AUTO = "auto"
    NUMPY = "numpy"
    C = "c"
    TORCH = "torch"


class Dtype(StrEnum):
    FLOAT64 = "float64"
    FLOAT32 = "float32"


class ObjectType(StrEnum):
    BOX = "box"
    SOLID_BOX = "solid_box"
    CYLINDER = "cylinder"
    SPHERE = "sphere"
    BAFFLE = "baffle"


class DriveKind(StrEnum):
    VELOCITY = "velocity"
    DRIVER = "driver"


class Waveform(StrEnum):
    SINE = "sine"
    GAUSSIAN_PULSE = "gaussian_pulse"
    LOG_SWEEP = "log_sweep"
    SAMPLES = "samples"


class Quantity(StrEnum):
    PRESSURE = "pressure"
    VELOCITY = "velocity"


class Axis(StrEnum):
    X = "x"
    Y = "y"
    Z = "z"

    @property
    def number(self) -> int:
        """0, 1 or 2, as the solvers count the axes."""
        return "xyz".find(self.value)


# -- errors ----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SceneIssue:
    """One problem: where in the JSON (``$`` is the whole scene), what, and how to mend it."""

    path: str
    message: str
    hint: str

    def __str__(self) -> str:
        return f"{self.path}: {self.message} (hint: {self.hint})"


class SceneError(ValueError):
    """The scene is not valid. ``issues`` lists every problem found."""

    def __init__(self, issues: Sequence[SceneIssue]) -> None:
        self.issues = tuple(issues)
        super().__init__("\n".join(str(issue) for issue in self.issues))


# -- the scene -------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Domain:
    """What is around the air.

    ``open_faces`` let the sound out, through a layer of ``cpml_cells``; there are none for a room,
    and ``cpml_cells`` is then 0. ``wall_absorption`` has the other faces, in the order of ``Side``.
    """

    size_m: tuple[float, float, float]
    boundary: Boundary
    cpml_cells: int
    open_faces: tuple[Side, ...]
    wall_absorption: Mapping[Side, float]

    @property
    def walls(self) -> WallAdmittances:
        """The absorption of the walls as the solvers take it; 0 on the open faces."""
        return WallAdmittances(
            *(admittance_from_absorption(self.wall_absorption.get(side, 0.0)) for side in Side)
        )


@dataclass(frozen=True)
class GridSpec:
    """``dx_m`` is ``None`` when it is to be derived from the two other fields."""

    f_max_hz: float
    points_per_wavelength: float
    dx_m: float | None


@dataclass(frozen=True)
class Sine:
    amplitude: float
    frequency_hz: float


@dataclass(frozen=True)
class GaussianPulse:
    """Its spectrum is 40 dB down at ``f_max_hz``, as :func:`ac_fdtd.sources.gaussian_pulse`."""

    amplitude: float
    f_max_hz: float


@dataclass(frozen=True)
class LogSweep:
    """From ``f_start_hz`` to ``f_end_hz`` in ``duration_s``, then silence."""

    amplitude: float
    f_start_hz: float
    f_end_hz: float
    duration_s: float


@dataclass(frozen=True)
class Samples:
    """``amplitude`` times the samples, which are either inline or in a file."""

    amplitude: float
    sample_rate_hz: float
    samples: tuple[float, ...] | None
    file: Path | None


Input = Sine | GaussianPulse | LogSweep | Samples


@dataclass(frozen=True)
class Drive:
    """What moves a membrane.

    ``VELOCITY``: ``input`` is its velocity, in m/s. ``DRIVER``: ``driver`` names a registered
    model, ``params`` goes to it untouched and ``input`` is its voltage, ``None`` if it takes none.
    """

    kind: DriveKind
    input: Input | None
    driver: str | None = None
    params: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SceneObject:
    """An object and the absorption coefficient of its surface."""

    shape: SolidBox | Box | Cylinder | Sphere | Baffle
    absorption: float


@dataclass(frozen=True)
class Speaker:
    """``membrane.id`` is the speaker's ``id``."""

    id: str
    membrane: Membrane
    drive: Drive


@dataclass(frozen=True)
class Source:
    """A point source of volume velocity: the amplitude of ``input`` is in m^3/s.

    The solvers take a volume velocity per unit volume: divide by the volume of a cell, ``dx**3``.
    """

    id: str
    position_m: tuple[float, float, float]
    input: Input


@dataclass(frozen=True)
class Mic:
    """``axis`` is the component recorded, for a velocity only."""

    id: str
    position_m: tuple[float, float, float]
    quantity: Quantity
    axis: Axis | None


@dataclass(frozen=True)
class Limits:
    """``None`` leaves the machine's own limit. Whatever is asked, it can only lower it."""

    max_memory_gb: float | None
    max_wall_time_s: float | None


@dataclass(frozen=True)
class Scene:
    """A valid scene, defaults filled in. ``canonical_json`` is the scene as given, for the record
    of the run: keys sorted, no spaces, so the same content always has the same ``scene_hash``."""

    name: str
    domain: Domain
    grid: GridSpec
    medium: Medium
    air_absorption: bool
    scheme: Scheme
    backend: Backend
    dtype: Dtype
    duration_s: float
    objects: tuple[SceneObject, ...]
    speakers: tuple[Speaker, ...]
    sources: tuple[Source, ...]
    mics: tuple[Mic, ...]
    limits: Limits
    canonical_json: str

    @property
    def scene_hash(self) -> str:
        """sha256 of ``canonical_json``. A file of samples counts by its name, not its content."""
        return hashlib.sha256(self.canonical_json.encode()).hexdigest()


# -- the example -----------------------------------------------------------------------------------

#: A valid scene once its ``//`` comments are removed, which :func:`example_scene` does.
ANNOTATED_EXAMPLE = """\
{
  "schema": "ac-fdtd-scene/1",
  "name": "closed-box-woofer",          // letters, digits, _ - . only; optional
  "domain": {
    "size_m": [1.0, 0.8, 0.8],          // the air simulated; positions are from its corner 0,0,0
    "boundary": "open",                 // open (sound leaves) | room (six walls)
    "open_faces": ["-x", "+x", "-y", "+y", "+z"],  // open only; the others are walls
    "cpml_cells": 10,                   // open only: thickness of the layer around, outside size_m
    "wall_absorption": { "-z": 0.1 }    // needed for each wall, here the floor: 0 rigid, up to 1;
                                        // at normal incidence. One number is for all walls: 0.1
  },
  "grid": {
    "f_max_hz": 2000,                   // highest frequency of interest
    "points_per_wavelength": 8          // at f_max_hz; dx is lowered to give walls whole cells
                                        // or "dx_m": 0.02 instead, to choose dx
  },
  "medium": {                           // optional: air at 20 degrees C
    "c_m_s": 343.0,
    "rho_kg_m3": 1.204,
    "air_absorption": false
  },
  "scheme": "pressure-only",            // pressure-only (half the memory) | pressure-velocity
  "backend": "auto",                    // auto | numpy | c | torch
  "run": {
    "duration_s": 0.02,                 // simulated time
    "dtype": "float64"                  // float64 | float32
  },
  "objects": [
    // type: box (hollow) | solid_box | cylinder | sphere | baffle
    { "id": "cabinet", "type": "box",
      "min_m": [0.2, 0.2, 0.2], "max_m": [0.5, 0.6, 0.6],  // outer corners
      "wall_m": 0.02,                   // taken inwards
      "absorption": 0.05,               // any object: its surface, as wall_absorption; 0 by default
      "open_faces": [] },               // sides with no wall, such as ["-x"]
    { "id": "block", "type": "solid_box", "min_m": [0.8, 0.0, 0.0], "max_m": [0.9, 0.1, 0.1] },
    { "id": "pillar", "type": "cylinder",
      "axis": "z", "range_m": [0.0, 0.8],  // from where to where along the axis
      "centre_m": [0.8, 0.7],           // on the two other axes, in the order x, y, z
      "radius_m": 0.05 },               // a tube has "wall_m" too, and "capped_faces": ["-z", "+z"]
    { "id": "ball", "type": "sphere", "centre_m": [0.8, 0.4, 0.2], "radius_m": 0.05 },
    { "id": "shelf", "type": "baffle",
      "axis": "z", "range_m": [0.7, 0.72],
      "extent_m": [[0.0, 0.4], [0.0, 0.1]] }  // on the other axes; without it, it is infinite
  ],
  "speakers": [
    { "id": "woofer",
      "membrane": {
        "host": "cabinet",              // id of the object whose wall it goes through
        "face": "+x",                   // the side of the host its front looks to
        "centre_m": [0.4, 0.4],         // on the two other axes, in the order x, y, z
        "disc_radius_m": 0.065 },       // or "rect_m": [0.1, 0.2], its sides on those axes
        // a disc is flat, or a cone with "cone_depth_m" inwards, a dome with "dome_radius_m" in its
        // middle and "dome_depth_m" outwards (negative: inwards), or both
      "drive": {
        "kind": "velocity",             // velocity | driver
                                        // driver: "driver": "ac-loudspeaker/ts", "params": {...},
                                        // and "input" with "amplitude_v", if it takes a voltage
        "input": {
          "waveform": "gaussian_pulse", // sine | gaussian_pulse | log_sweep | samples
          "amplitude_m_s": 0.1,         // peak
          "f_max_hz": 1500 } } }        // the spectrum is 40 dB down there
  ],
  "sources": [                          // points that push air in and out
    { "id": "clap", "position_m": [0.7, 0.1, 0.4],
      "input": { "waveform": "sine", "amplitude_m3_s": 1e-5, "frequency_hz": 500 } }
      // log_sweep: "f_start_hz", "f_end_hz", "duration_s"
      // samples: "samples": [0, 1, 0] times the amplitude, and "sample_rate_hz"; from the command
      // line also "samples_file" instead of "samples"
  ],
  "mics": [
    { "id": "front", "position_m": [0.9, 0.4, 0.4], "quantity": "pressure" },
    { "id": "flow", "position_m": [0.7, 0.4, 0.4], "quantity": "velocity", "axis": "x" }
  ],
  "limits": {                           // optional; can only lower the machine's own limits
    "max_memory_gb": 4,
    "max_wall_time_s": 600
  }
}
"""


def example_scene() -> dict[str, Any]:
    """The scene of :data:`ANNOTATED_EXAMPLE`."""
    return json.loads(re.sub(r"\s*//.*", "", ANNOTATED_EXAMPLE))


# -- reading ---------------------------------------------------------------------------------------


class _Bad(Exception):
    """A value that cannot be converted. ``at`` is where, relative to the value: ``[2]``."""

    def __init__(self, message: str, hint: str, at: str = "") -> None:
        super().__init__(message)
        self.message, self.hint, self.at = message, hint, at


Convert = Callable[[Any], Any]


def _show(value: Any) -> str:
    """The value as JSON, cut: it goes into a message that may be read in a small context."""
    text = json.dumps(value) if not isinstance(value, dict | list) else type(value).__name__
    text = {"dict": "an object", "list": "a list"}.get(text, text)
    return text if len(text) <= 60 else text[:57] + "..."


def _number(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        quoted = isinstance(value, str)
        raise _Bad(
            f"{_show(value)} is not a number",
            "write it without quotes and without a unit" if quoted else "give a number",
        )
    try:
        number = float(value)
    except OverflowError:
        number = math.inf
    if not math.isfinite(number):
        raise _Bad("it is not a finite number", "give a finite number")
    if number and not 1.0 / _LARGEST <= abs(number) <= _LARGEST:
        raise _Bad(f"{_show(value)} is out of any useful range", "check the unit")
    return number


def _positive(value: Any) -> float:
    number = _number(value)
    if number <= 0.0:
        raise _Bad(f"{_show(value)} is not positive", "give a number above 0")
    return number


def _not_negative(value: Any) -> float:
    number = _number(value)
    if number < 0.0:
        raise _Bad(f"{_show(value)} is negative", "give 0 or more")
    return number


def _absorption(value: Any) -> float:
    number = _number(value)
    if not 0.0 <= number <= 1.0:
        hint = f"write {number / 100:g}" if 1.0 < number <= 100.0 else "0 is rigid"
        raise _Bad(f"{_show(value)} is not from 0 to 1", hint)
    return number


def _integer(low: int, high: int) -> Convert:
    def convert(value: Any) -> int:
        number = _number(value)
        if number != int(number) or not low <= number <= high:
            raise _Bad(f"{_show(value)} is not a whole number from {low} to {high}", "change it")
        return int(number)

    return convert


def _boolean(value: Any) -> bool:
    if not isinstance(value, bool):
        raise _Bad(f"{_show(value)} is not true or false", "write true or false, without quotes")
    return value


def _identifier(value: Any) -> str:
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise _Bad(
            f"{_show(value)} is not a valid name",
            "use 1 to 64 letters, digits, _ - or . and do not start with - or .",
        )
    return value


def _text(value: Any) -> str:
    if not isinstance(value, str) or not value:
        raise _Bad(f"{_show(value)} is not a text", "write a text between quotes")
    return value


def _closest(word: str, known: Sequence[str]) -> str | None:
    """The known word this one was meant to be. Same letters in another order count: ``x+``."""
    word = word[:64].strip().lower()
    for candidate in known:
        if sorted(candidate) == sorted(word):
            return candidate
    found = difflib.get_close_matches(word, known, n=1)
    return found[0] if found else None


def _one_of(kind: type[StrEnum], among: Sequence[StrEnum] | None = None) -> Convert:
    known = [member.value for member in among or kind]

    def convert(value: Any) -> StrEnum:
        if isinstance(value, str) and value in known:
            return kind(value)
        close = _closest(value, known) if isinstance(value, str) else None
        raise _Bad(
            f"{_show(value)} is not one of {', '.join(known)}",
            f'did you mean "{close}"?' if close else f'write one of them, such as "{known[0]}"',
        )

    return convert


def _list_of(convert: Convert, count: int | None = None, most: int | None = None) -> Convert:
    def convert_list(value: Any) -> tuple:
        if not isinstance(value, list):
            raise _Bad(f"{_show(value)} is not a list", "write it between [ and ]")
        if count is not None and len(value) != count:
            raise _Bad(f"it has {len(value)} values, not {count}", f"give {count} values")
        if most is not None and len(value) > most:
            raise _Bad(f"it has {len(value)} values, more than {most}", f"give at most {most}")
        found = []
        for i, item in enumerate(value):
            try:
                found.append(convert(item))
            except _Bad as bad:
                raise _Bad(bad.message, bad.hint, f"[{i}]{bad.at}") from None
        return tuple(found)

    return convert_list


def _faces(among: Sequence[Side] = tuple(Side)) -> Convert:
    each = _list_of(_one_of(Side, among))
    return lambda value: tuple(dict.fromkeys(each(value)))  # each one once


def _range(value: Any) -> tuple[float, float]:
    low, high = _list_of(_number, count=2)(value)
    if low >= high:
        raise _Bad(f"it goes from {low:g} to {high:g}", "give the smaller value first")
    return low, high


def _parameters(value: Any) -> dict[str, Any]:
    """Any JSON object. Only what is not JSON is refused: ``NaN``, which Python's reader lets by."""
    if not isinstance(value, dict):
        raise _Bad(f"{_show(value)} is not an object", "write it between { and }")

    def walk(item: Any, at: str) -> None:
        if isinstance(item, dict):
            for key, inner in item.items():
                walk(inner, f"{at}.{key}")
        elif isinstance(item, list):
            for i, inner in enumerate(item):
                walk(inner, f"{at}[{i}]")
        elif isinstance(item, float) and not math.isfinite(item):
            raise _Bad("it is not a finite number", "give a finite number", at)

    walk(value, "")
    return value


_point = _list_of(_number, count=3)
_pair = _list_of(_number, count=2)

_REQUIRED = object()


class _Reader:
    """One JSON object. It remembers the keys asked for, so that :meth:`close` finds the others.

    A failed value is reported and read as ``None``: go on, to find the other problems, then build
    nothing if :attr:`failed`.
    """

    def __init__(self, value: Any, path: str, issues: list[SceneIssue]) -> None:
        self.path, self.issues = path, issues
        self._before = len(issues)
        self._asked: list[str] = []
        self._value = value if isinstance(value, dict) else {}
        self.is_object = isinstance(value, dict)
        if not self.is_object:
            self.report("", f"{_show(value)} is not an object", "write it between { and }")

    @property
    def failed(self) -> bool:
        return len(self.issues) > self._before

    def at(self, key: str) -> str:
        """The path of a key, or of the object itself with ``""``."""
        if not key:
            return self.path or "$"
        return f"{self.path}.{key}" if self.path else key

    def report(self, key: str, message: str, hint: str) -> None:
        self.issues.append(SceneIssue(self.at(key), message, hint))

    def has(self, key: str) -> bool:
        return key in self._value

    def is_dict(self, key: str) -> bool:
        return isinstance(self._value.get(key), dict)

    def take(self, key: str, convert: Convert, default: Any = _REQUIRED) -> Any:
        self._asked.append(key)
        if key not in self._value:
            if default is not _REQUIRED:
                return default
            if self.is_object:  # else already reported
                self.report(key, "it is missing", f'add "{key}"')
            return None
        try:
            return convert(self._value[key])
        except _Bad as bad:
            self.report(key + bad.at, bad.message, bad.hint)
            return None

    def child(self, key: str, required: bool = True) -> _Reader:
        """An object inside this one. An optional one that is absent reads as empty."""
        value = self.take(key, lambda v: v, _REQUIRED if required else {})
        missing = required and not self.has(key)
        reader = _Reader({} if missing else value, self.at(key), self.issues)
        if missing:
            reader.is_object = False  # one issue for the object, not one more for each of its keys
        return reader

    def children(self, key: str, most: int) -> list[_Reader]:
        """The objects of an optional list."""
        items = self.take(key, _list_of(lambda item: item, most=most), ())
        return [
            _Reader(item, f"{self.at(key)}[{i}]", self.issues) for i, item in enumerate(items or ())
        ]

    def close(self) -> None:
        """Report the keys nobody asked for."""
        unknown = [key for key in self._value if key not in self._asked]
        for key in unknown[:_MAX_UNKNOWN_KEYS]:
            close = _closest(key, [k for k in self._asked if k not in self._value])
            self.report(
                "",
                f"unknown key {_show(key)}",
                f'did you mean "{close}"?' if close else f"known here: {', '.join(self._asked)}",
            )
        if len(unknown) > _MAX_UNKNOWN_KEYS:
            rest = len(unknown) - _MAX_UNKNOWN_KEYS
            self.report("", f"{rest} more unknown keys", "remove them")

    def build(self, make: Callable[[], Any]) -> Any:
        """Check for unknown keys, then make the result if all went well. The classes of
        :mod:`ac_fdtd.geometry` have checks of their own, such as walls that fill a box."""
        self.close()
        if self.failed:
            return None
        try:
            return make()
        except ValueError as error:
            self.report("", str(error), "change the dimensions")
            return None


# -- one function per part of the scene ------------------------------------------------------------


def _read_domain(node: _Reader) -> Domain | None:
    size = node.take("size_m", _list_of(_positive, count=3))
    boundary = node.take("boundary", _one_of(Boundary), Boundary.OPEN)
    cells, faces = 0, ()
    if boundary is Boundary.OPEN:
        cells = node.take("cpml_cells", _integer(1, MAX_CPML_CELLS), 10)
        faces = node.take("open_faces", _faces(), tuple(Side))
        if faces == ():
            node.report("open_faces", "it is empty", 'use "boundary": "room" instead')
    elif boundary is Boundary.ROOM:
        for key in ("cpml_cells", "open_faces"):
            if node.has(key):
                node.take(key, lambda value: value)
                node.report(key, "a room has no open face", 'remove it, or use "boundary": "open"')
    absorption: dict[Side, float] = {}
    if boundary is None or not faces and boundary is Boundary.OPEN:
        # Which faces are walls is not known. The error is reported already; the keys are right.
        for key in ("cpml_cells", "open_faces", "wall_absorption"):
            node.take(key, lambda value: value, None)
    else:
        absorption = _read_wall_absorption(node, [side for side in Side if side not in faces])
    return node.build(lambda: Domain(size, boundary, cells, faces, absorption))


def _read_wall_absorption(node: _Reader, walls: Sequence[Side]) -> dict[Side, float]:
    """One number for all the walls, or an object with one for each."""
    key = "wall_absorption"
    if not walls:
        if node.has(key):
            node.take(key, lambda value: value)
            node.report(key, "all the faces are open", 'remove it, or list fewer "open_faces"')
        return {}
    if not node.has(key):
        node.take(key, lambda value: value, None)
        names = ", ".join(walls)
        node.report(key, f"it is missing, for the walls {names}", "give 0 for rigid walls, up to 1")
        return {}
    if not node.is_dict(key):
        value = node.take(key, _absorption)
        return {} if value is None else dict.fromkeys(walls, value)
    each = node.child(key)
    found = {side: each.take(side.value, _absorption) for side in walls}
    each.close()
    return found


def _read_grid(node: _Reader) -> GridSpec | None:
    f_max = node.take("f_max_hz", _positive)
    points = node.take("points_per_wavelength", _positive, 8.0)
    dx = node.take("dx_m", _positive, None)
    if points is not None and points < 2.0:
        node.report("points_per_wavelength", f"{points:g} is less than 2", "use 8 or more")
    if node.has("dx_m") and node.has("points_per_wavelength"):
        node.report("dx_m", "points_per_wavelength sets dx already", "keep only one of the two")
    return node.build(lambda: GridSpec(f_max, points, dx))


def _read_object(node: _Reader) -> SceneObject | None:
    absorption = node.take("absorption", _absorption, 0.0)
    shape = _read_shape(node)  # it ends the reading of the node, so the absorption comes before
    return None if shape is None else SceneObject(shape, absorption)


def _read_shape(node: _Reader) -> SolidBox | Box | Cylinder | Sphere | Baffle | None:
    name = node.take("id", _identifier)
    kind = node.take("type", _one_of(ObjectType))
    if kind is None:
        return None  # the other keys depend on it
    if kind in (ObjectType.BOX, ObjectType.SOLID_BOX):
        low, high = node.take("min_m", _point), node.take("max_m", _point)
        for i, axis in enumerate(Axis):
            if low is not None and high is not None and low[i] >= high[i]:
                node.report(
                    f"max_m[{i}]",
                    f"{high[i]:g} is not above min_m, {low[i]:g}, along {axis}",
                    "min_m and max_m are two opposite corners, the smaller values in min_m",
                )
        if kind is ObjectType.SOLID_BOX:
            return node.build(lambda: SolidBox(name, low, high))
        wall = node.take("wall_m", _positive)
        open_faces = node.take("open_faces", _faces(), ())
        return node.build(lambda: Box(name, low, high, wall, open_faces))
    if kind is ObjectType.SPHERE:
        centre, radius = node.take("centre_m", _point), node.take("radius_m", _positive)
        return node.build(lambda: Sphere(name, centre, radius))

    axis = node.take("axis", _one_of(Axis))
    span = node.take("range_m", _range)
    if kind is ObjectType.BAFFLE:
        extent = node.take("extent_m", _list_of(_range, count=2), None)
        return node.build(lambda: Baffle(name, axis.number, span, extent))
    centre, radius = node.take("centre_m", _pair), node.take("radius_m", _positive)
    wall = node.take("wall_m", _positive, None)
    ends = [side for side in Side if axis is None or side.axis == axis.number]
    capped_faces = node.take("capped_faces", _faces(ends), ())
    if capped_faces and not node.has("wall_m"):
        node.report("capped_faces", "a solid cylinder has no caps", 'add "wall_m" to make a tube')
    return node.build(
        lambda: Cylinder(
            name,
            axis.number,
            centre,
            radius,
            span,
            wall,
            tuple(end in capped_faces for end in ends),
        )
    )


def _read_input(node: _Reader, amplitude_key: str, allow_files: bool, folder: Path) -> Input | None:
    waveform = node.take("waveform", _one_of(Waveform))
    amplitude = node.take(amplitude_key, _number)
    if waveform is None:
        return None
    if waveform is Waveform.SINE:
        frequency = node.take("frequency_hz", _positive)
        return node.build(lambda: Sine(amplitude, frequency))
    if waveform is Waveform.GAUSSIAN_PULSE:
        f_max = node.take("f_max_hz", _positive)
        return node.build(lambda: GaussianPulse(amplitude, f_max))
    if waveform is Waveform.LOG_SWEEP:
        start, end = node.take("f_start_hz", _positive), node.take("f_end_hz", _positive)
        duration = node.take("duration_s", _positive)
        if start is not None and start == end:
            node.report("f_end_hz", "it equals f_start_hz", 'use "waveform": "sine"')
        return node.build(lambda: LogSweep(amplitude, start, end, duration))

    rate = node.take("sample_rate_hz", _positive)
    file = None
    if node.has("samples_file"):
        file = node.take("samples_file", _text)
        if not allow_files:
            node.report("samples_file", "files are not allowed here", 'use "samples", a list')
        elif node.has("samples"):
            node.report("samples_file", "there are samples too", "keep only one of the two")
        elif file is not None:
            file = folder / file
            if not file.is_file():
                node.report("samples_file", "there is no such file", f"it is sought in {folder}")
    samples = node.take(
        "samples",
        _list_of(_number, most=MAX_SAMPLES),
        None if node.has("samples_file") else _REQUIRED,
    )
    if samples == ():
        node.report("samples", "it is empty", "give at least one sample")
    return node.build(lambda: Samples(amplitude, rate, samples, file))


def _read_membrane(node: _Reader, name: str | None) -> Membrane | None:
    host = node.take("host", _identifier)
    face = node.take("face", _one_of(Side))
    centre = node.take("centre_m", _pair)
    shape = None
    if node.has("rect_m") and node.has("disc_radius_m"):
        node.report("rect_m", "disc_radius_m gives a shape already", "keep only one of the two")
    radius = node.take("disc_radius_m", _positive, None if node.has("rect_m") else _REQUIRED)
    sides = node.take("rect_m", _list_of(_positive, count=2), None)
    relief = {}
    if not node.has("rect_m"):  # else unknown keys: only a disc has a shape
        relief = {
            "cone_depth": node.take("cone_depth_m", _not_negative, 0.0),
            "dome_radius": node.take("dome_radius_m", _not_negative, 0.0),
            "dome_depth": node.take("dome_depth_m", _number, 0.0),
        }
    if radius is not None:
        # Made in build, which reports what the shape itself refuses.
        return node.build(lambda: Membrane(name or "", host, face, centre, Disc(radius, **relief)))
    if sides is not None:
        shape = Rect(*sides)
    return node.build(lambda: Membrane(name or "", host, face, centre, shape))


def _read_drive(node: _Reader, allow_files: bool, folder: Path) -> Drive | None:
    kind = node.take("kind", _one_of(DriveKind))
    if kind is None:
        return None
    if kind is DriveKind.VELOCITY:
        signal = _read_input(node.child("input"), "amplitude_m_s", allow_files, folder)
        return node.build(lambda: Drive(kind, signal))
    driver = node.take("driver", _text)
    params = node.take("params", _parameters, {})
    signal = None
    if node.has("input"):
        signal = _read_input(node.child("input"), "amplitude_v", allow_files, folder)
    else:
        node.take("input", _parameters, None)  # known, for the hints
    return node.build(lambda: Drive(kind, signal, driver, params))


def _read_speaker(node: _Reader, allow_files: bool, folder: Path) -> Speaker | None:
    name = node.take("id", _identifier)
    membrane = _read_membrane(node.child("membrane"), name)
    drive = _read_drive(node.child("drive"), allow_files, folder)
    return node.build(lambda: Speaker(name, membrane, drive))


def _read_source(node: _Reader, allow_files: bool, folder: Path) -> Source | None:
    name = node.take("id", _identifier)
    position = node.take("position_m", _point)
    signal = _read_input(node.child("input"), "amplitude_m3_s", allow_files, folder)
    return node.build(lambda: Source(name, position, signal))


def _read_mic(node: _Reader) -> Mic | None:
    name = node.take("id", _identifier)
    position = node.take("position_m", _point)
    quantity = node.take("quantity", _one_of(Quantity), Quantity.PRESSURE)
    axis = None
    if quantity is Quantity.VELOCITY:
        axis = node.take("axis", _one_of(Axis))
    elif node.has("axis"):
        node.take("axis", _one_of(Axis))
        node.report("axis", "a pressure has no direction", 'remove it, or use "velocity"')
    return node.build(lambda: Mic(name, position, quantity, axis))


def _check_ids(root: _Reader, issues: list[SceneIssue]) -> None:
    """Every id once in the whole scene, and every host an object."""
    seen: dict[str, str] = {}
    hosts = []
    # An object with no readable id may be the host sought: its own error is enough then.
    all_known = isinstance(root._value.get("objects", []), list)
    for part in ("objects", "speakers", "sources", "mics"):
        items = root._value.get(part)
        for i, item in enumerate(items if isinstance(items, list) else ()):
            name = item.get("id") if isinstance(item, dict) else None
            if not isinstance(name, str):
                all_known &= part != "objects"
                continue
            path = f"{part}[{i}].id"
            if name in seen:
                issues.append(
                    SceneIssue(
                        path,
                        f"{_show(name)} is the id of {seen[name]} already",
                        "give each object, speaker, source and mic its own id",
                    )
                )
                continue
            seen[name] = path.removesuffix(".id")
            if part == "objects":
                hosts.append(name)
    speakers = root._value.get("speakers")
    for i, item in enumerate(speakers if isinstance(speakers, list) else ()):
        membrane = item.get("membrane") if isinstance(item, dict) else None
        host = membrane.get("host") if isinstance(membrane, dict) else None
        if all_known and isinstance(host, str) and host not in hosts:
            close = _closest(host, hosts)
            issues.append(
                SceneIssue(
                    f"speakers[{i}].membrane.host",
                    f"there is no object {_show(host)}",
                    f'did you mean "{close}"?' if close else "give the id of one of the objects",
                )
            )


def _parse(text: str) -> Any:
    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        found: dict[str, Any] = {}
        for key, value in pairs:
            if key in found:
                raise _Bad(f"the key {_show(key)} is there twice in one object", "keep only one")
            found[key] = value
        return found

    try:
        return json.loads(text, object_pairs_hook=unique)
    except _Bad as bad:
        raise SceneError([SceneIssue("$", bad.message, bad.hint)]) from None
    except RecursionError:
        issue = SceneIssue("$", "it is nested too deeply", "a scene needs less than 10 levels")
        raise SceneError([issue]) from None
    except ValueError as error:
        hint = "write valid JSON: double quotes, no comment, no comma after the last item"
        if not text.lstrip().startswith("{"):
            hint = "a string is read as JSON text; to read a file, give a pathlib.Path"
        raise SceneError([SceneIssue("$", f"it is not JSON: {error}", hint)]) from None


def _text_of(source: str | Path | Mapping[str, Any]) -> str:
    """The JSON text, whatever the source, so that all of them go through the same checks."""
    if isinstance(source, str):
        text = source
    elif isinstance(source, Path):
        try:
            with source.open("rb") as file:
                text = file.read(MAX_SCENE_BYTES + 1).decode("utf-8-sig", errors="replace")
        except OSError as error:
            issue = SceneIssue("$", f"cannot read {source}: {error.strerror}", "check the path")
            raise SceneError([issue]) from None
    else:
        try:
            text = json.dumps(source)
        except (TypeError, ValueError, RecursionError) as error:
            issue = SceneIssue("$", f"it is not JSON: {error}", "use dicts, lists, texts, numbers")
            raise SceneError([issue]) from None
    if len(text.encode(errors="replace")) > MAX_SCENE_BYTES:
        issue = SceneIssue(
            "$",
            f"it is larger than {MAX_SCENE_BYTES // 1024} KiB",
            "put long signals in a samples_file, or use another waveform",
        )
        raise SceneError([issue])
    return text


def load_scene(source: str | Path | Mapping[str, Any], allow_files: bool = False) -> Scene:
    """Read and validate a scene.

    Args:
        source: A :class:`~pathlib.Path` to a file, the JSON text, or its content as a dict. A
            string is never taken for a file name.
        allow_files: Whether ``samples_file`` may name a file, sought from the folder of the scene
            or else from the current one. Only for scenes written by the person who runs them.

    Raises:
        SceneError: With every problem found.
    """
    document = _parse(_text_of(source))
    folder = source.parent if isinstance(source, Path) else Path()
    issues: list[SceneIssue] = []
    root = _Reader(document, "", issues)
    if not root.is_object:
        raise SceneError(issues)

    def schema(value: Any) -> str:
        if value != SCHEMA:
            raise _Bad(f'{_show(value)} is not "{SCHEMA}"', f'write "schema": "{SCHEMA}"')
        return SCHEMA

    root.take("schema", schema)
    name = root.take("name", _identifier, "scene")
    domain = _read_domain(root.child("domain"))
    grid = _read_grid(root.child("grid"))

    node = root.child("medium", required=False)
    speed = node.take("c_m_s", _positive, AIR.sound_speed)
    density = node.take("rho_kg_m3", _positive, AIR.density)
    air_absorption = node.take("air_absorption", _boolean, False)
    node.close()

    scheme = root.take("scheme", _one_of(Scheme), Scheme.PRESSURE_ONLY)
    backend = root.take("backend", _one_of(Backend), Backend.AUTO)

    node = root.child("run")
    duration = node.take("duration_s", _positive)
    dtype = node.take("dtype", _one_of(Dtype), Dtype.FLOAT64)
    node.close()

    objects = [_read_object(item) for item in root.children("objects", MAX_OBJECTS)]
    speakers = [
        _read_speaker(item, allow_files, folder) for item in root.children("speakers", MAX_SPEAKERS)
    ]
    sources = [
        _read_source(item, allow_files, folder) for item in root.children("sources", MAX_SOURCES)
    ]
    mics = [_read_mic(item) for item in root.children("mics", MAX_MICS)]
    _check_ids(root, issues)

    node = root.child("limits", required=False)
    memory = node.take("max_memory_gb", _positive, None)
    wall_time = node.take("max_wall_time_s", _positive, None)
    node.close()
    root.close()

    if issues:
        raise SceneError(issues)
    return Scene(
        name=name,
        domain=domain,
        grid=grid,
        medium=Medium(speed, density),
        air_absorption=air_absorption,
        scheme=scheme,
        backend=backend,
        dtype=dtype,
        duration_s=duration,
        objects=tuple(objects),
        speakers=tuple(speakers),
        sources=tuple(sources),
        mics=tuple(mics),
        limits=Limits(memory, wall_time),
        canonical_json=json.dumps(document, sort_keys=True, separators=(",", ":")),
    )
