"""Driving the compiled time loop, and building it on demand.

The library is compiled on first use rather than vendored, so there is no architecture-specific
binary in the repository and it is built by whatever compiler is present. Compilation takes a
few hundred milliseconds, the result is cached next to the source (or in the user's cache, when
that folder is read-only), and its name holds a fingerprint of the source, the compiler and the
flags — an edit cannot be silently ignored.

There is nothing to install first: threading is pthreads rather than OpenMP, for reasons the
C file explains, so the build needs only a C compiler.

**Precision is a build option.** The kernel is compiled twice, once with ``REAL=float`` and once
with ``REAL=double``. Single precision is not a formality here: it halves the memory traffic on
a problem where memory traffic is the cost.

``-ffp-contract=off`` is deliberate. At ``-O3`` clang fuses ``a*b+c`` into a single
fused multiply-add, which is *more* accurate than doing it in two steps but not *equal* to what
NumPy does — and a backend that differs from the reference by a few ulp is harder to dismiss
than one that differs by a lot, because it reads as a physics result.
"""

from __future__ import annotations

import ctypes
import functools
import hashlib
import math
import os
import platform
import subprocess
import sys
import sysconfig
import tempfile
from collections.abc import Callable
from pathlib import Path

import numpy as np

from .air import AirAbsorption
from .boundaries import AbsorbingLayer, WallAdmittances, layer_factors, wall_update_coefficients
from .boundaries2d import (
    AbsorbingLayer2D,
    WallAdmittances2D,
    layer_factors_2d,
    wall_update_coefficients_2d,
)
from .cpml import AbsorbingBoundary, cpml_axis_profiles_3d
from .cpml2d import AbsorbingBoundary2D, cpml_axis_profiles, refuse_oversized_layer
from .grid import Grid, max_stable_time_step
from .grid2d import Grid2D, max_stable_time_step_2d
from .inputs import first_step, signal_samples, solid_mask
from .medium import AIR, Medium
from .membrane import MembraneDriver, MembraneFaces, MembraneRecord, membrane_force
from .recordings import channel_of_chunks, table_of_chunks
from .scalar2d import ScalarFDTD2D
from .scheme import AcousticFDTD
from .three_level import refuse_after_start, source_increments

__all__ = [
    "CAcousticFDTD",
    "CAcousticFDTD2D",
    "CScalarFDTD",
    "CScalarFDTD2D",
    "build",
    "build_report",
    "is_available",
]

SOURCE = Path(__file__).resolve().parent / "c" / "acfdtd.c"
_CACHE = Path("~/.cache/ac-fdtd/lib")
_MAX_RELAXATION = 4
# The 0/1 masks of the solids: one byte per face or cell whatever the field's precision. A mask per
# axis in fp64 would take more memory than the two pressure levels of the scalar scheme.
_MASK_POINTER = ctypes.POINTER(ctypes.c_uint8)

_BASE_FLAGS = ["-O3", "-fno-fast-math", "-ffp-contract=off", "-shared", "-fPIC", "-pthread"]

#: How :mod:`ac_fdtd.wasm_build` compiles the same source for a browser. There is no C library to
#: compile against, hence freestanding.
WASM_FLAGS = [
    "--target=wasm32-unknown-emscripten",
    "-msimd128",
    "-O3",
    "-fno-fast-math",
    "-ffp-contract=off",
    "-fPIC",
    "-fvisibility=default",
    "-ffreestanding",
]

_libraries: dict[str, ctypes.CDLL] = {}


def _real(dtype: np.dtype) -> np.dtype:
    """The precision asked, refused unless a kernel is compiled for it.

    The kernels get bare addresses: any other type, or the other byte order, would be read as if it
    were one of these two, beyond the end of the array for a smaller one.
    """
    dtype = np.dtype(dtype)
    if dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise ValueError(f"the compiled kernels take float32 or float64, not {dtype.str!r}")
    return dtype


def _compiler() -> list[str]:
    return (sysconfig.get_config_var("CC") or "cc").split()


def _library_name(dtype: np.dtype) -> tuple[str, str]:
    """The file name of a library: what it is for, then a fingerprint of what it is made from.

    A library is used only for the very source, compiler and flags that made it. Dates are no help:
    a copy or an install can give a new source an older one.
    """
    machine = f"{platform.system()}-{platform.machine()}".lower()
    kind = f"acfdtd_{'f64' if dtype == np.float64 else 'f32'}-{machine}-"
    made_from = [SOURCE.read_bytes(), " ".join([*_compiler(), *_BASE_FLAGS]).encode()]
    suffix = sysconfig.get_config_var("SHLIB_SUFFIX") or ".so"
    return kind, hashlib.sha256(b"\0".join(made_from)).hexdigest()[:12] + suffix


def wasm_library_name(dtype: np.dtype) -> str:
    """The file name of a library for a browser, with the same kind of fingerprint."""
    made_from = [SOURCE.read_bytes(), " ".join(WASM_FLAGS).encode()]
    fingerprint = hashlib.sha256(b"\0".join(made_from)).hexdigest()[:12]
    return f"acfdtd_{'f64' if _real(dtype) == np.float64 else 'f32'}-wasm32-{fingerprint}.so"


def _compile(target: Path, dtype: np.dtype) -> None:
    """Compile under a name of our own, then give it the real one: no other process ever sees half
    a library, and one that uses the old file keeps it."""
    real = "double" if dtype == np.float64 else "float"
    handle, name = tempfile.mkstemp(dir=target.parent, prefix=".acfdtd-", suffix=target.suffix)
    os.close(handle)
    command = [*_compiler(), *_BASE_FLAGS, f"-DREAL={real}", str(SOURCE), "-o", name, "-lm"]
    try:
        subprocess.run(command, check=True, capture_output=True, text=True)
        os.replace(name, target)
    finally:
        Path(name).unlink(missing_ok=True)


def build(dtype: np.dtype = np.float64, force: bool = False) -> Path:
    """Compile the shared library for one precision, skipping work that is already done.

    Next to the source, or in the user's cache when that folder cannot be written. Raises
    ``RuntimeError``, with what the compiler said.
    """
    dtype = _real(dtype)
    if sys.platform == "emscripten":  # a browser: made beforehand, or not at all
        made = SOURCE.with_name(wasm_library_name(dtype))
        if not made.exists():
            raise RuntimeError(f"{made.name} is not there: see ac_fdtd.wasm_build")
        return made
    kind, fingerprint = _library_name(dtype)
    folders = [SOURCE.parent, _CACHE.expanduser()]
    if not force:
        for folder in folders:
            if (folder / (kind + fingerprint)).exists():
                return folder / (kind + fingerprint)

    problems = []
    for folder in folders:
        target = folder / (kind + fingerprint)
        try:
            folder.mkdir(parents=True, exist_ok=True)
            _compile(target, dtype)
        except subprocess.CalledProcessError as error:
            raise RuntimeError(f"could not compile {SOURCE}:\n{error.stderr}") from error
        except OSError as error:  # a folder that cannot be written, or no compiler at all
            problems.append(str(error))
            continue
        if folder == SOURCE.parent:  # the cache may serve several versions of the package
            for old in [*folder.glob(f"{kind}*"), _legacy_library(dtype)]:
                if old != target:
                    old.unlink(missing_ok=True)
        return target
    raise RuntimeError(f"could not compile {SOURCE}: {'; '.join(problems)}")


def _legacy_library(dtype: np.dtype) -> Path:
    """The name a library had before it said what it is made from."""
    suffix = sysconfig.get_config_var("SHLIB_SUFFIX") or ".so"
    return SOURCE.with_name(f"acfdtd_{'f64' if dtype == np.float64 else 'f32'}{suffix}")


def _library(dtype: np.dtype) -> ctypes.CDLL:
    dtype = _real(dtype)
    key = str(dtype)
    if key not in _libraries:
        try:
            library = ctypes.CDLL(str(build(dtype)))
        except OSError:  # a damaged file: made again, once
            library = ctypes.CDLL(str(build(dtype, force=True)))
        library.acfdtd_struct_size.restype = ctypes.c_size_t
        library.acfdtd_scalar_struct_size.restype = ctypes.c_size_t
        library.acfdtd_scalar_run.restype = None
        library.acfdtd_scalar_run.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64]
        library.acfdtd_thread_count.restype = ctypes.c_int
        library.acfdtd_set_threads.restype = ctypes.c_int
        library.acfdtd_set_threads.argtypes = [ctypes.c_int]
        library.acfdtd_is_double.restype = ctypes.c_int
        library.acfdtd_run.restype = None
        library.acfdtd_run.argtypes = [ctypes.c_void_p] + [ctypes.c_int64] * 3
        library.acfdtd2d_struct_size.restype = ctypes.c_size_t
        library.acfdtd2d_run.restype = None
        library.acfdtd2d_scalar_struct_size.restype = ctypes.c_size_t
        library.acfdtd2d_scalar_run.restype = None
        _libraries[key] = library
    return _libraries[key]


def is_available() -> bool:
    """Whether the kernels can be built and loaded here."""
    try:
        _library(np.float64)
        return True
    except (RuntimeError, OSError):
        return False


def build_report() -> dict[str, object]:
    """How the library was built and what it can use. Read this before quoting a timing."""
    library = _library(np.float64)
    return {
        "compiler": " ".join(_compiler()),
        "flags": list(_BASE_FLAGS),
        "threads": int(library.acfdtd_thread_count()),
    }


def _check_field(name: str, field: np.ndarray, shape: tuple[int, ...], dtype: np.dtype) -> None:
    """Refuse a field that was replaced by an array the kernel would misread."""
    fits = isinstance(field, np.ndarray) and field.shape == shape and field.dtype == dtype
    if not (fits and field.flags.c_contiguous and field.flags.writeable):
        raise ValueError(
            f"{name} must stay a {dtype} array of shape {shape}, writeable and in C order: "
            f"to set its values, write into it ({name}[:] = ...)"
        )


def _structure(dtype: np.dtype) -> type[ctypes.Structure]:
    real = ctypes.c_double if dtype == np.float64 else ctypes.c_float
    pointer = ctypes.POINTER(real)
    index_pointer = ctypes.POINTER(ctypes.c_int64)

    class State(ctypes.Structure):
        _fields_ = [
            ("nx", ctypes.c_int32),
            ("ny", ctypes.c_int32),
            ("nz", ctypes.c_int32),
            ("n_relax", ctypes.c_int32),
            ("n_wall", ctypes.c_int64),
            ("n_sources", ctypes.c_int64),
            ("n_receivers", ctypes.c_int64),
            ("n_steps", ctypes.c_int64),
            ("source_length", ctypes.c_int64),
            ("vel_coef", real),
            ("pres_coef", real),
            ("src_coef", real),
            ("relax_scale", real),
            ("p", pointer),
            ("vx", pointer),
            ("vy", pointer),
            ("vz", pointer),
            ("psi", pointer),
            ("relax_decay", real * _MAX_RELAXATION),
            ("relax_mean", real * _MAX_RELAXATION),
            ("relax_gain", real * _MAX_RELAXATION),
            ("cell", pointer * 3),
            ("face", pointer * 3),
            ("has_layer", ctypes.c_int32),
            ("wall_index", index_pointer),
            ("wall_from_updated", pointer),
            ("wall_from_previous", pointer),
            ("wall_scratch", pointer),
            ("source_index", index_pointer),
            ("source_signal", pointer),
            ("receiver_index", index_pointer),
            ("recording", pointer),
            ("x_open", _MASK_POINTER),
            ("y_open", _MASK_POINTER),
            ("z_open", _MASK_POINTER),
            ("p_keep", _MASK_POINTER),
            ("has_rigid", ctypes.c_int32),
            ("solid_span", ctypes.POINTER(ctypes.c_int32)),
            ("n_membranes", ctypes.c_int64),
            ("membrane_offset", index_pointer),
            ("membrane_index", index_pointer),
            ("membrane_axis", ctypes.POINTER(ctypes.c_int32)),
            ("membrane_value", pointer),
        ]

    return State


def _structure_2d(dtype: np.dtype) -> type[ctypes.Structure]:
    real = ctypes.c_double if dtype == np.float64 else ctypes.c_float
    pointer = ctypes.POINTER(real)
    index_pointer = ctypes.POINTER(ctypes.c_int64)

    class State2D(ctypes.Structure):
        _fields_ = [
            ("nx", ctypes.c_int32),
            ("ny", ctypes.c_int32),
            ("n_relax", ctypes.c_int32),
            ("n_wall", ctypes.c_int64),
            ("n_sources", ctypes.c_int64),
            ("n_receivers", ctypes.c_int64),
            ("n_steps", ctypes.c_int64),
            ("source_length", ctypes.c_int64),
            ("vel_coef", real),
            ("pres_coef", real),
            ("src_coef", real),
            ("relax_scale", real),
            ("p", pointer),
            ("vx", pointer),
            ("vy", pointer),
            ("psi", pointer),
            ("relax_decay", real * _MAX_RELAXATION),
            ("relax_mean", real * _MAX_RELAXATION),
            ("relax_gain", real * _MAX_RELAXATION),
            ("cell", pointer * 2),
            ("face", pointer * 2),
            ("has_layer", ctypes.c_int32),
            ("wall_index", index_pointer),
            ("wall_from_updated", pointer),
            ("wall_from_previous", pointer),
            ("wall_scratch", pointer),
            ("source_index", index_pointer),
            ("source_signal", pointer),
            ("receiver_index", index_pointer),
            ("recording", pointer),
            ("vx_open", _MASK_POINTER),
            ("vy_open", _MASK_POINTER),
            ("p_keep", _MASK_POINTER),
            ("has_rigid", ctypes.c_int32),
            ("solid_span", ctypes.POINTER(ctypes.c_int32)),
            ("n_pres_pressure", ctypes.c_int64),
            ("n_pres_velocity", ctypes.c_int64),
            ("pres_length", ctypes.c_int64),
            ("pp_index", index_pointer),
            ("pp_start", index_pointer),
            ("pp_length", index_pointer),
            ("pp_signal", pointer),
            ("pv_axis", ctypes.POINTER(ctypes.c_int32)),
            ("pv_index", index_pointer),
            ("pv_start", index_pointer),
            ("pv_length", index_pointer),
            ("pv_signal", pointer),
            ("pv_row", index_pointer),
            ("absolute", ctypes.c_int64),
        ]

    return State2D


@functools.cache  # one type per precision: the 2D structure has one as a field
def _scalar_structure(dtype: np.dtype) -> type[ctypes.Structure]:
    real = ctypes.c_double if dtype == np.float64 else ctypes.c_float

    class ScalarState(ctypes.Structure):
        _fields_ = [
            ("nx", ctypes.c_int32),
            ("ny", ctypes.c_int32),
            ("nz", ctypes.c_int32),
            ("n_steps", ctypes.c_int64),
            ("lambda_squared", real),
            ("current", ctypes.POINTER(real)),
            ("previous", ctypes.POINTER(real)),
            ("n_wall", ctypes.c_int64),
            ("wall_index", ctypes.POINTER(ctypes.c_int64)),
            ("wall_a", ctypes.POINTER(real)),
            ("wall_scratch", ctypes.POINTER(real)),
            ("step_offset", ctypes.c_int64),
            ("at_start", ctypes.c_int32),
            ("src_coef", real),
            ("n_sources", ctypes.c_int64),
            ("source_index", ctypes.POINTER(ctypes.c_int64)),
            ("source_offset", ctypes.POINTER(ctypes.c_int64)),
            ("source_length", ctypes.POINTER(ctypes.c_int64)),
            ("source_pool", ctypes.POINTER(real)),
            ("n_receivers", ctypes.c_int64),
            ("receiver_index", ctypes.POINTER(ctypes.c_int64)),
            ("recording", ctypes.POINTER(real)),
            ("n_velocity", ctypes.c_int64),
            ("velocity_cell", ctypes.POINTER(ctypes.c_int64)),
            ("velocity_lower", ctypes.POINTER(ctypes.c_int64)),
            ("velocity_stored", ctypes.c_void_p),
            ("velocity_difference", ctypes.POINTER(real)),
            ("x_open", _MASK_POINTER),
            ("y_open", _MASK_POINTER),
            ("z_open", _MASK_POINTER),
            ("p_keep", _MASK_POINTER),
            ("has_rigid", ctypes.c_int32),
            ("solid_span", ctypes.POINTER(ctypes.c_int32)),
            ("n_membranes", ctypes.c_int64),
            ("membrane_offset", ctypes.POINTER(ctypes.c_int64)),
            ("membrane_index", ctypes.POINTER(ctypes.c_int64)),
            ("membrane_divisor", ctypes.POINTER(real)),
            ("membrane_value", ctypes.POINTER(real)),
            ("n_cpml_regions", ctypes.c_int64),
            ("cpml_region", ctypes.POINTER(ctypes.c_int64)),
            ("inner", ctypes.c_int32 * 6),
            ("z_plain_p", ctypes.c_int32 * 2),
            ("z_plain_v", ctypes.c_int32 * 2),
            ("inverse_dx", real),
            ("cpml_cv", real),
            ("cpml_cp", real),
            *((name, ctypes.POINTER(real)) for name in _CPML_PROFILE_NAMES_3D),
            *((name, ctypes.POINTER(real)) for name in _CPML_FIELD_NAMES_3D),
        ]

    return ScalarState


# The CPML arrays of the 3D scalar struct, in struct order. Profiles: (kappa, b, a) at cell centres
# then at faces, x, y, z. Fields: the per-box pools of the shell state.
_CPML_PROFILE_NAMES_3D = (
    "kx_p", "bx_p", "ax_p", "ky_p", "by_p", "ay_p", "kz_p", "bz_p", "az_p",
    "kx_v", "bx_v", "ax_v", "ky_v", "by_v", "ay_v", "kz_v", "bz_v", "az_v",
)  # fmt: skip
_CPML_FIELD_NAMES_3D = (
    "vx", "psi_vx", "vy", "psi_vy", "vz", "psi_vz", "psi_px", "psi_py", "psi_pz",
)  # fmt: skip
# Columns of one row of the 3D region table; must match the CPML3_* enum of the C file.
_CPML_COLUMNS_3D = 10


def _scalar_structure_2d(dtype: np.dtype) -> type[ctypes.Structure]:
    real = ctypes.c_double if dtype == np.float64 else ctypes.c_float
    pointer = ctypes.POINTER(real)
    index_pointer = ctypes.POINTER(ctypes.c_int64)
    int32_pointer = ctypes.POINTER(ctypes.c_int32)

    class ScalarState2D(ctypes.Structure):
        _fields_ = [
            ("wave", _scalar_structure(dtype)),
            ("vel_coef", real),
            ("pres_coef", real),
            ("n_faces", ctypes.c_int64),
            ("face_cell", index_pointer),
            ("face_lower", index_pointer),
            ("face_a_cell", pointer),
            ("face_a_lower", pointer),
            ("face_closed", int32_pointer),
            ("face_value", pointer),
            ("face_drive", pointer),
            ("face_driven", int32_pointer),
            ("n_windows", ctypes.c_int64),
            ("window_kind", int32_pointer),
            ("window_target", index_pointer),
            ("window_start", index_pointer),
            ("window_length", index_pointer),
            ("window_offset", index_pointer),
            ("window_pool", pointer),
            ("window_added", pointer),
        ]

    return ScalarState2D


def _two_levels(shape: tuple[int, ...], dtype: np.dtype) -> list[np.ndarray]:
    """The two pressure levels of a pressure-only scheme, at rest, at different places in a page.

    Large arrays all start at the beginning of a page. The processor first compares addresses by
    their last bits, so writing a cell of one level then holds back the reading of the same cell of
    the other: measured 2 to 4 times slower, for some grid sizes only. Half a kilobyte apart is
    enough; 2 kB also keeps the neighbouring rows apart.
    """
    size = math.prod(shape)
    page, shift = 16384 // dtype.itemsize, 2048 // dtype.itemsize
    second = size + (shift - size) % page
    both = np.zeros(second + size, dtype=dtype)
    return [both[:size].reshape(shape), both[second:].reshape(shape)]


def _solid_masks(rigid: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
    """The 0/1 factors of a 3D mask: per axis, of the interior faces (0 on a face touching a solid),
    and of the cells (0 in a solid)."""
    faces = []
    for axis in range(3):
        lower = tuple(slice(None, -1) if a == axis else slice(None) for a in range(3))
        upper = tuple(slice(1, None) if a == axis else slice(None) for a in range(3))
        faces.append(np.ascontiguousarray(~(rigid[lower] | rigid[upper]), dtype=np.uint8))
    return faces, np.ascontiguousarray(~rigid, dtype=np.uint8)


def _solid_spans(rigid: np.ndarray) -> np.ndarray:
    """For each (x, y) row, the first cell the solids touch and one past the last; 0, 0 in free air.

    A cell is touched when it is solid or has a face on a solid: only those need the masks, and the
    kernels skip them everywhere else.
    """
    touched = rigid.copy()
    for axis in range(3):
        lower = tuple(slice(None, -1) if a == axis else slice(None) for a in range(3))
        upper = tuple(slice(1, None) if a == axis else slice(None) for a in range(3))
        touched[lower] |= rigid[upper]
        touched[upper] |= rigid[lower]
    some = touched.any(axis=2)
    first = np.where(some, touched.argmax(axis=2), 0)
    end = np.where(some, rigid.shape[2] - touched[:, :, ::-1].argmax(axis=2), 0)
    return np.ascontiguousarray(np.stack([first, end], axis=2), dtype=np.int32)


def _plain_range(kappa: np.ndarray, b: np.ndarray, a: np.ndarray) -> tuple[int, int]:
    """The range between the two layers of an axis, where its coefficients change nothing.

    There ``kappa`` is 1 and ``a`` is 0, so the memory field stays at 0 whatever ``b`` is. The
    layers are at the ends of the axis: what is left between them is one range.
    """
    plain = np.flatnonzero((kappa == 1) & (a == 0))
    return (int(plain[0]), int(plain[-1]) + 1) if plain.size else (0, 0)


def _shell_boxes(
    shape: tuple[int, int, int], lined: list[tuple[bool, bool]], thickness: int
) -> tuple[list[tuple[int, int]], np.ndarray, list[int]]:
    """An absorbing shell cut into disjoint boxes, one per lined wall, as the kernels read it.

    The x slabs take the whole y-z cross-section, the y slabs fill the x range between them, the z
    slabs the x-y rectangle between both. Returns the range of cells inside the shell per axis, the
    table of boxes (bounds, then the offsets of each box in the pools of cells and of x, y and z
    faces), and the sizes of the pools, in the order of ``_CPML_FIELD_NAMES_3D``.
    """
    inner = [
        (thickness if low else 0, n - thickness if high else n)
        for n, (low, high) in zip(shape, lined, strict=True)
    ]
    rows = []
    cells = x_faces = y_faces = z_faces = 0
    for axis in range(3):
        for side, is_lined in enumerate(lined[axis]):
            if not is_lined:
                continue
            n = shape[axis]
            bounds = [(0, size) for size in shape]
            bounds[axis] = (0, thickness) if side == 0 else (n - thickness, n)
            for earlier in range(axis):  # the axes whose slabs already took the edges
                bounds[earlier] = inner[earlier]
            (i0, i1), (j0, j1), (k0, k1) = bounds
            rows.append((i0, i1, j0, j1, k0, k1, cells, x_faces, y_faces, z_faces))
            ni, nj, nk = i1 - i0, j1 - j0, k1 - k0
            cells += ni * nj * nk
            x_faces += (ni + 1) * nj * nk
            y_faces += ni * (nj + 1) * nk
            z_faces += ni * nj * (nk + 1)
    sizes = [x_faces, x_faces, y_faces, y_faces, z_faces, z_faces, cells, cells, cells]
    return inner, np.array(rows, dtype=np.int64).reshape(-1), sizes


class _MembraneHost:
    """The membranes of the two compiled 3D schemes, driven from Python.

    The drivers are Python objects, so with a membrane the C loop returns after every step: Python
    computes ``F^n`` from the array the kernel writes into, with the same :func:`membrane_force` as
    the references, and hands ``u^{n+1/2}`` to the next step. That costs some 10 microseconds per
    step and membrane, whatever the grid. Without a membrane nothing changes.
    """

    def _init_membranes(self) -> None:
        self._membranes: list[tuple[MembraneFaces, MembraneDriver, list[tuple]]] = []
        # The tables of the C struct; membrane m owns [offset[m], offset[m + 1]) of the index.
        self._membrane_offset = np.zeros(1, dtype=np.int64)
        self._membrane_index = np.zeros(0, dtype=np.int64)
        self._membrane_value = np.zeros(0, dtype=self.dtype)

    def _attach_membrane(
        self, faces: MembraneFaces, driver: MembraneDriver, index: np.ndarray
    ) -> int:
        """Check a membrane, and add its cells or faces to the C tables."""
        # The checks and the bookkeeping are the reference's own code: it reads the grid, medium,
        # dt, mask and membrane list, which this object has under the same names.
        number = AcousticFDTD.add_membrane(self, faces, driver)
        self._membrane_index = np.append(self._membrane_index, index)
        self._membrane_offset = np.append(self._membrane_offset, self._membrane_index.size)
        self._membrane_value = np.append(self._membrane_value, self.dtype.type(0.0))
        return number

    def recorded_membrane(self, membrane: int) -> MembraneRecord:
        """Force, velocity and driver channels of a membrane, one sample per step."""
        return AcousticFDTD.recorded_membrane(self, membrane)

    def _kernel_value(self, membrane: int, velocity: float) -> float | np.floating:
        """What the kernel needs to know of a membrane's new velocity."""
        raise NotImplementedError

    def _advance(self, kernel: Callable[[int, int], None], n_steps: int) -> None:
        """Run ``kernel(first, last)`` over a chunk, in one call or step by step with a membrane."""
        if not self._membranes:
            kernel(0, n_steps)
            return
        for step in range(n_steps):
            p = self.p.reshape(-1)
            for number, (faces, driver, samples) in enumerate(self._membranes):
                force = membrane_force(p, faces)
                velocity = float(driver.step(force))
                self._membrane_value[number] = self._kernel_value(number, velocity)
                record = getattr(driver, "record", None)
                samples.append((force, velocity, dict(record()) if record is not None else {}))
            kernel(step, step + 1)


class CAcousticFDTD(_MembraneHost):
    """The staggered scheme with its time loop compiled, fused into two sweeps per step.

    Same physics and same state pairing as :class:`~ac_fdtd.scheme.AcousticFDTD`; the fields are
    ordinary NumPy arrays that C writes into, so they can be inspected between runs at no cost.

    The one API difference is that :meth:`run` is the unit of work rather than ``step``: the
    whole loop happens inside C, which is the entire point. A single step is ``run(1)``.

    Rigid obstacles (``rigid_cells``) and membranes (:meth:`add_membrane`) are the reference's. In
    fp64 the result is bit-identical to it, except with an absorbing layer or air absorption, whose
    products and sums the kernel groups differently: those agree to round-off.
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
        self.dtype = np.dtype(dtype)
        self.walls = walls or WallAdmittances()
        self.absorbing_layer = absorbing_layer
        self.air_absorption = air_absorption
        self.dt = courant * max_stable_time_step(grid.dx, medium.sound_speed)
        self.step_index = 0

        self._library = _library(self.dtype)
        self._state_type = _structure(self.dtype)
        if ctypes.sizeof(self._state_type) != self._library.acfdtd_struct_size():
            raise RuntimeError(
                "the ctypes mirror of the C struct no longer matches the C definition: "
                f"{ctypes.sizeof(self._state_type)} bytes here, "
                f"{self._library.acfdtd_struct_size()} bytes there"
            )

        self.p = np.zeros(grid.shape, dtype=self.dtype)
        self.velocity = [np.zeros(grid.velocity_shape(axis), dtype=self.dtype) for axis in range(3)]

        processes = air_absorption.processes(medium.sound_speed, self.dt) if air_absorption else ()
        if len(processes) > _MAX_RELAXATION:
            raise ValueError(f"the kernel holds at most {_MAX_RELAXATION} relaxation processes")
        self._relaxation_states = np.zeros((len(processes), *grid.shape), dtype=self.dtype)

        relaxed_speed_squared = medium.sound_speed**2 / (
            1.0 + sum(process.strength for process in processes)
        )
        self._decay = np.zeros(_MAX_RELAXATION)
        self._mean = np.zeros(_MAX_RELAXATION)
        self._gain = np.zeros(_MAX_RELAXATION)
        for slot, process in enumerate(processes):
            decay = math.exp(-self.dt / process.relaxation_time)
            self._decay[slot] = decay
            self._mean[slot] = self.dt * (process.relaxation_time / self.dt) * (1.0 - decay)
            self._gain[slot] = medium.density * relaxed_speed_squared * process.strength / grid.dx
        self._relaxation_scale = self.dt * float(self._gain.sum())

        indices, coefficient = wall_update_coefficients(grid, medium, self.dt, self.walls)
        self._wall_index = np.ascontiguousarray(indices, dtype=np.int64)
        self._wall_from_updated = (1.0 / (1.0 + coefficient)).astype(self.dtype)
        self._wall_from_previous = (coefficient / (1.0 + coefficient)).astype(self.dtype)
        self._wall_scratch = np.zeros(self._wall_index.size, dtype=self.dtype)

        if absorbing_layer is None:
            self._cell = [np.ones(grid.shape[axis], dtype=self.dtype) for axis in range(3)]
            self._face = [np.ones(grid.shape[axis] + 1, dtype=self.dtype) for axis in range(3)]
        else:
            pressure_factors, velocity_factors = layer_factors(
                grid, medium, self.dt, absorbing_layer
            )
            self._cell = [pressure_factors[axis].astype(self.dtype) for axis in range(3)]
            self._face = [velocity_factors[axis][axis].astype(self.dtype) for axis in range(3)]

        self._solid_span = np.zeros(2, dtype=np.int32)
        self._rigid_cells: np.ndarray | None = None
        # Placeholders, never read: they only keep the struct pointers valid.
        self._open, self._p_keep = [np.ones(1, dtype=np.uint8)] * 3, np.ones(1, dtype=np.uint8)
        if rigid_cells is not None:
            rigid = solid_mask(rigid_cells, grid.shape)
            self._rigid_cells = rigid
            self._open, self._p_keep = _solid_masks(rigid)
            self._solid_span = _solid_spans(rigid)
        self._init_membranes()
        self._membrane_axis = np.zeros(0, dtype=np.int32)

        self._source_index = np.zeros(0, dtype=np.int64)
        self._source_signal = np.zeros((0, 0), dtype=self.dtype)
        self._receiver_index = np.zeros(0, dtype=np.int64)
        self._recordings: list[np.ndarray] = []

    @property
    def sample_rate(self) -> float:
        return 1.0 / self.dt

    @property
    def time(self) -> float:
        return self.step_index * self.dt

    @property
    def threads(self) -> int:
        """Threads the compiled library will use."""
        return int(self._library.acfdtd_thread_count())

    def set_threads(self, count: int) -> int:
        """Set the pool size; ``0`` means one per online processor. Returns what was set.

        The pool is shared by every instance using the same precision, because it belongs to
        the library rather than to a solver.
        """
        return int(self._library.acfdtd_set_threads(int(count)))

    def add_volume_source(self, point: tuple[float, float, float], signal: np.ndarray) -> None:
        """Add a volume-velocity source.

        Signals of different lengths are zero-padded to a common length, because the kernel
        indexes them as one rectangular array. Padding with silence is what a shorter signal
        means anyway.
        """
        flat = int(np.ravel_multi_index(self.grid.cell_index(point), self.grid.shape))
        signal = signal_samples(signal, self.dtype)
        length = max(self._source_signal.shape[1], signal.size)

        padded = np.zeros((self._source_signal.shape[0] + 1, length), dtype=self.dtype)
        padded[:-1, : self._source_signal.shape[1]] = self._source_signal
        padded[-1, : signal.size] = signal

        self._source_index = np.append(self._source_index, flat)
        self._source_signal = padded

    def add_membrane(self, faces: MembraneFaces, driver: MembraneDriver) -> int:
        """As :meth:`ac_fdtd.scheme.AcousticFDTD.add_membrane`, above all in this: **the driver must
        have been built with** ``dt=solver.dt``."""
        number = self._attach_membrane(faces, driver, faces.faces)
        self._membrane_axis = np.append(self._membrane_axis, np.int32(faces.axis))
        return number

    def _kernel_value(self, membrane: int, velocity: float) -> float:
        return self._membranes[membrane][0].normal_sign * velocity

    def add_pressure_receiver(self, point: tuple[float, float, float]) -> int:
        flat = int(np.ravel_multi_index(self.grid.cell_index(point), self.grid.shape))
        self._receiver_index = np.append(self._receiver_index, flat)
        return self._receiver_index.size - 1

    @property
    def recorded_pressure(self) -> np.ndarray:
        """Everything the receivers have recorded, as ``(channel, sample)``.

        Raises:
            ValueError: If they were added at different steps: :meth:`pressure_recording` reads one.
        """
        return table_of_chunks(self._recordings, self._receiver_index.size, self.dtype, "pressure")

    def pressure_recording(self, channel: int) -> np.ndarray:
        """What one receiver has recorded since it was added."""
        return channel_of_chunks(self._recordings, self._receiver_index.size, channel, self.dtype)

    def _pointer(self, array: np.ndarray):
        real = ctypes.c_double if self.dtype == np.float64 else ctypes.c_float
        return array.ctypes.data_as(ctypes.POINTER(real))

    def _indices(self, array: np.ndarray):
        return array.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))

    def run(self, n_steps: int) -> None:
        """Advance ``n_steps`` inside the compiled loop, or one by one with a membrane."""
        if n_steps <= 0:
            return
        _check_field("p", self.p, self.grid.shape, self.dtype)
        for axis, component in enumerate(self.velocity):
            shape = self.grid.velocity_shape(axis)
            _check_field(f"velocity[{axis}]", component, shape, self.dtype)

        recording = np.zeros((self._receiver_index.size, n_steps), dtype=self.dtype)
        pointer_array = (
            ctypes.POINTER(ctypes.c_double if self.dtype == np.float64 else ctypes.c_float) * 3
        )

        state = self._state_type(
            nx=self.grid.nx,
            ny=self.grid.ny,
            nz=self.grid.nz,
            n_relax=self._relaxation_states.shape[0],
            n_wall=self._wall_index.size,
            n_sources=self._source_index.size,
            n_receivers=self._receiver_index.size,
            n_steps=n_steps,
            source_length=self._source_signal.shape[1],
            vel_coef=self.dt / (self.medium.density * self.grid.dx),
            pres_coef=self.medium.density * self.medium.sound_speed**2 * self.dt / self.grid.dx,
            src_coef=self.medium.density * self.medium.sound_speed**2 * self.dt,
            relax_scale=self._relaxation_scale,
            p=self._pointer(self.p),
            vx=self._pointer(self.velocity[0]),
            vy=self._pointer(self.velocity[1]),
            vz=self._pointer(self.velocity[2]),
            psi=self._pointer(self._relaxation_states),
            relax_decay=(ctypes.c_double * 4 if self.dtype == np.float64 else ctypes.c_float * 4)(
                *self._decay
            ),
            relax_mean=(ctypes.c_double * 4 if self.dtype == np.float64 else ctypes.c_float * 4)(
                *self._mean
            ),
            relax_gain=(ctypes.c_double * 4 if self.dtype == np.float64 else ctypes.c_float * 4)(
                *self._gain
            ),
            cell=pointer_array(*[self._pointer(profile) for profile in self._cell]),
            face=pointer_array(*[self._pointer(profile) for profile in self._face]),
            has_layer=int(self.absorbing_layer is not None),
            wall_index=self._indices(self._wall_index),
            wall_from_updated=self._pointer(self._wall_from_updated),
            wall_from_previous=self._pointer(self._wall_from_previous),
            wall_scratch=self._pointer(self._wall_scratch),
            source_index=self._indices(self._source_index),
            source_signal=self._pointer(self._source_signal),
            receiver_index=self._indices(self._receiver_index),
            recording=self._pointer(recording),
            x_open=self._open[0].ctypes.data_as(_MASK_POINTER),
            y_open=self._open[1].ctypes.data_as(_MASK_POINTER),
            z_open=self._open[2].ctypes.data_as(_MASK_POINTER),
            p_keep=self._p_keep.ctypes.data_as(_MASK_POINTER),
            has_rigid=int(self._rigid_cells is not None),
            solid_span=self._solid_span.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            n_membranes=len(self._membranes),
            membrane_offset=self._indices(self._membrane_offset),
            membrane_index=self._indices(self._membrane_index),
            membrane_axis=self._membrane_axis.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            membrane_value=self._pointer(self._membrane_value),
        )
        start = self.step_index

        def kernel(first: int, last: int) -> None:
            self._library.acfdtd_run(ctypes.byref(state), start, first, last)
            self.step_index = start + last

        try:
            self._advance(kernel, n_steps)
        finally:
            # A driver may raise: what was recorded up to there is kept, and only that.
            if self._receiver_index.size:
                self._recordings.append(recording[:, : self.step_index - start])

    def step(self) -> None:
        self.run(1)

    def energy(self) -> float:
        """Total acoustic energy, in joules, for the stored ``(p^n, v^{n-1/2})`` pairing."""
        return AcousticFDTD.energy(self)


class CAcousticFDTD2D:
    """The 2D staggered scheme with its time loop compiled (``ac_fdtd.scheme2d`` in C).

    Same physics and same ``(p^n, v^{n-1/2})`` pairing as
    :class:`~ac_fdtd.scheme2d.AcousticFDTD2D`; the fields are ordinary NumPy arrays that C writes
    into. As with the 3D kernel, :meth:`run` is the unit of work rather than ``step``, and the two
    share the one compiled library and its thread pool.

    ``rigid_cells`` carries interior rigid obstacles exactly as in the reference scheme: a boolean
    mask of solid cells whose touching velocity faces are held at ``v.n = 0``. It composes with
    absorbing walls and the layer (the resonator-in-an-absorbing-room case), and the compiled run
    is the same computation as :class:`~ac_fdtd.scheme2d.AcousticFDTD2D` with the same mask.
    """

    def __init__(
        self,
        grid: Grid2D,
        medium: Medium = AIR,
        courant: float = 1.0,
        dtype: np.dtype = np.float64,
        walls: WallAdmittances2D | None = None,
        absorbing_layer: AbsorbingLayer2D | None = None,
        air_absorption: AirAbsorption | None = None,
        rigid_cells: np.ndarray | None = None,
    ) -> None:
        if not 0.0 < courant <= 1.0:
            raise ValueError(f"courant must be in (0, 1], got {courant}")

        self.grid = grid
        self.medium = medium
        self.courant = courant
        self.dtype = np.dtype(dtype)
        self.walls = walls or WallAdmittances2D()
        self.absorbing_layer = absorbing_layer
        self.air_absorption = air_absorption
        self.dt = courant * max_stable_time_step_2d(grid.dx, medium.sound_speed)
        self.step_index = 0

        self._library = _library(self.dtype)
        self._state_type = _structure_2d(self.dtype)
        if ctypes.sizeof(self._state_type) != self._library.acfdtd2d_struct_size():
            raise RuntimeError(
                "the ctypes mirror of the 2D C struct no longer matches the C definition: "
                f"{ctypes.sizeof(self._state_type)} bytes here, "
                f"{self._library.acfdtd2d_struct_size()} bytes there"
            )

        self.p = np.zeros(grid.shape, dtype=self.dtype)
        self.velocity = [np.zeros(grid.velocity_shape(axis), dtype=self.dtype) for axis in range(2)]

        processes = air_absorption.processes(medium.sound_speed, self.dt) if air_absorption else ()
        if len(processes) > _MAX_RELAXATION:
            raise ValueError(f"the kernel holds at most {_MAX_RELAXATION} relaxation processes")
        self._relaxation_states = np.zeros((len(processes), *grid.shape), dtype=self.dtype)

        relaxed_speed_squared = medium.sound_speed**2 / (
            1.0 + sum(process.strength for process in processes)
        )
        self._decay = np.zeros(_MAX_RELAXATION)
        self._mean = np.zeros(_MAX_RELAXATION)
        self._gain = np.zeros(_MAX_RELAXATION)
        for slot, process in enumerate(processes):
            decay = math.exp(-self.dt / process.relaxation_time)
            self._decay[slot] = decay
            self._mean[slot] = self.dt * (process.relaxation_time / self.dt) * (1.0 - decay)
            self._gain[slot] = medium.density * relaxed_speed_squared * process.strength / grid.dx
        self._relaxation_scale = self.dt * float(self._gain.sum())

        indices, coefficient = wall_update_coefficients_2d(grid, medium, self.dt, self.walls)
        self._wall_index = np.ascontiguousarray(indices, dtype=np.int64)
        self._wall_from_updated = (1.0 / (1.0 + coefficient)).astype(self.dtype)
        self._wall_from_previous = (coefficient / (1.0 + coefficient)).astype(self.dtype)
        self._wall_scratch = np.zeros(self._wall_index.size, dtype=self.dtype)

        if absorbing_layer is None:
            self._cell = [np.ones(grid.shape[axis], dtype=self.dtype) for axis in range(2)]
            self._face = [np.ones(grid.shape[axis] + 1, dtype=self.dtype) for axis in range(2)]
        else:
            pressure_factors, velocity_factors = layer_factors_2d(
                grid, medium, self.dt, absorbing_layer
            )
            self._cell = [pressure_factors[axis].astype(self.dtype) for axis in range(2)]
            self._face = [velocity_factors[axis][axis].astype(self.dtype) for axis in range(2)]

        self._source_index = np.zeros(0, dtype=np.int64)
        self._source_signal = np.zeros((0, 0), dtype=self.dtype)
        self._receiver_index = np.zeros(0, dtype=np.int64)
        self._recordings: list[np.ndarray] = []

        # Rigid obstacles as 0/1 factors the C sweeps multiply by (see the reference scheme for the
        # construction), in the span of each row that the solids touch. When there is no mask the
        # flag is off, and the one-element placeholders only keep the struct pointers valid.
        self._has_rigid = rigid_cells is not None
        if rigid_cells is None:
            self._vx_open = np.ones(1, dtype=np.uint8)
            self._vy_open = np.ones(1, dtype=np.uint8)
            self._p_keep = np.ones(1, dtype=np.uint8)
            self._solid_span = np.zeros(2, dtype=np.int32)
        else:
            rigid = solid_mask(rigid_cells, grid.shape)
            vx_open = np.ones(grid.velocity_shape(0), dtype=np.uint8)
            vx_open[1:-1, :] = ~(rigid[:-1, :] | rigid[1:, :])
            vy_open = np.ones(grid.velocity_shape(1), dtype=np.uint8)
            vy_open[:, 1:-1] = ~(rigid[:, :-1] | rigid[:, 1:])
            self._vx_open = np.ascontiguousarray(vx_open.reshape(-1))
            self._vy_open = np.ascontiguousarray(vy_open.reshape(-1))
            self._p_keep = np.ascontiguousarray((~rigid).astype(np.uint8).reshape(-1))
            self._solid_span = _solid_spans(rigid[:, None, :])

        # Prescribed (hard) sources, the counterpart of the reference scheme's prescribed sources.
        # (flat index, start, signal) for pressure, and (axis, flat index, start, signal) for
        # velocity. Flat indices are into p / vx / vy; they are packed into matrices in run().
        self._pressure_sources: list[tuple[int, int, np.ndarray]] = []
        self._velocity_sources: list[tuple[int, int, int, np.ndarray]] = []

    @property
    def sample_rate(self) -> float:
        return 1.0 / self.dt

    @property
    def time(self) -> float:
        return self.step_index * self.dt

    @property
    def threads(self) -> int:
        return int(self._library.acfdtd_thread_count())

    def set_threads(self, count: int) -> int:
        return int(self._library.acfdtd_set_threads(int(count)))

    def add_volume_source(self, point: tuple[float, float], signal: np.ndarray) -> None:
        """Add a volume-velocity source; signals are zero-padded to a common length, as in 3D."""
        flat = int(np.ravel_multi_index(self.grid.cell_index(point), self.grid.shape))
        signal = signal_samples(signal, self.dtype)
        length = max(self._source_signal.shape[1], signal.size)

        padded = np.zeros((self._source_signal.shape[0] + 1, length), dtype=self.dtype)
        padded[:-1, : self._source_signal.shape[1]] = self._source_signal
        padded[-1, : signal.size] = signal

        self._source_index = np.append(self._source_index, flat)
        self._source_signal = padded

    def add_pressure_receiver(self, point: tuple[float, float]) -> int:
        flat = int(np.ravel_multi_index(self.grid.cell_index(point), self.grid.shape))
        self._receiver_index = np.append(self._receiver_index, flat)
        return self._receiver_index.size - 1

    def add_prescribed_source(
        self,
        point: tuple[float, float],
        signal: np.ndarray,
        start: int = 0,
        kind: str = "pressure",
        axis: int | None = None,
    ) -> None:
        """Hard-drive a node for a window of steps (see ``AcousticFDTD2D.add_prescribed_source``).

        The same contract as the reference scheme: a ``pressure`` node is set after the volume
        sources, a ``velocity`` face (``axis`` 0 or 1) before the pressure update reads it. The flat
        index is into the pressure field or the chosen velocity grid, computed here so the kernel
        just writes it.
        """
        start = first_step(start)
        samples = signal_samples(signal, self.dtype)
        cell = self.grid.cell_index(point)
        if kind == "pressure":
            if axis is not None:
                raise ValueError("axis is meaningless for a pressure source; leave it None")
            flat = int(np.ravel_multi_index(cell, self.grid.shape))
            self._pressure_sources.append((flat, start, samples))
        elif kind == "velocity":
            if axis not in (0, 1):
                raise ValueError(f"velocity source needs axis in (0, 1), got {axis!r}")
            face = self.grid.face_index(point, axis)
            flat = int(np.ravel_multi_index(face, self.grid.velocity_shape(axis)))
            self._velocity_sources.append((axis, flat, start, samples))
        else:
            raise ValueError(f"kind must be 'pressure' or 'velocity', got {kind!r}")

    @property
    def recorded_pressure(self) -> np.ndarray:
        """Everything the receivers have recorded, as ``(channel, sample)``.

        Raises:
            ValueError: If they were added at different steps: :meth:`pressure_recording` reads one.
        """
        return table_of_chunks(self._recordings, self._receiver_index.size, self.dtype, "pressure")

    def pressure_recording(self, channel: int) -> np.ndarray:
        """What one receiver has recorded since it was added."""
        return channel_of_chunks(self._recordings, self._receiver_index.size, channel, self.dtype)

    def _pointer(self, array: np.ndarray):
        real = ctypes.c_double if self.dtype == np.float64 else ctypes.c_float
        return array.ctypes.data_as(ctypes.POINTER(real))

    def _indices(self, array: np.ndarray):
        return array.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))

    def run(self, n_steps: int) -> None:
        """Advance ``n_steps`` inside the compiled 2D loop."""
        if n_steps <= 0:
            return
        _check_field("p", self.p, self.grid.shape, self.dtype)
        for axis, component in enumerate(self.velocity):
            shape = self.grid.velocity_shape(axis)
            _check_field(f"velocity[{axis}]", component, shape, self.dtype)

        recording = np.zeros((self._receiver_index.size, n_steps), dtype=self.dtype)
        real = ctypes.c_double if self.dtype == np.float64 else ctypes.c_float
        pointer_array = ctypes.POINTER(real) * 2
        array4 = (ctypes.c_double * 4) if self.dtype == np.float64 else (ctypes.c_float * 4)

        # Pack the prescribed sources into matrices the kernel reads row by row (kept alive as
        # locals through the C call). pres_length is the length of a row; each source has its
        # own, or a short one would hold its node at 0 until the longest ends.
        pres_length = max(
            [0, *(sig.size for _, _, sig in self._pressure_sources)]
            + [sig.size for _, _, _, sig in self._velocity_sources]
        )
        pp_index = np.array([i for i, _, _ in self._pressure_sources], dtype=np.int64)
        pp_start = np.array([s for _, s, _ in self._pressure_sources], dtype=np.int64)
        pp_length = np.array([sig.size for _, _, sig in self._pressure_sources], dtype=np.int64)
        pp_signal = np.zeros((len(self._pressure_sources), pres_length), dtype=self.dtype)
        for row, (_, _, sig) in enumerate(self._pressure_sources):
            pp_signal[row, : sig.size] = sig
        # The kernel drives the faces of a row when it does that row. A stable sort: on one face the
        # source added last still wins.
        ny = self.grid.ny
        row_of = [index // (ny + axis) for axis, index, _, _ in self._velocity_sources]
        by_row = sorted(range(len(row_of)), key=row_of.__getitem__)
        velocity_sources = [self._velocity_sources[k] for k in by_row]
        pv_row = np.searchsorted(np.sort(row_of), np.arange(self.grid.nx + 2)).astype(np.int64)
        pv_axis = np.array([a for a, _, _, _ in velocity_sources], dtype=np.int32)
        pv_index = np.array([i for _, i, _, _ in velocity_sources], dtype=np.int64)
        pv_start = np.array([s for _, _, s, _ in velocity_sources], dtype=np.int64)
        pv_length = np.array([sig.size for _, _, _, sig in velocity_sources], dtype=np.int64)
        pv_signal = np.zeros((len(velocity_sources), pres_length), dtype=self.dtype)
        for row, (_, _, _, sig) in enumerate(velocity_sources):
            pv_signal[row, : sig.size] = sig

        state = self._state_type(
            nx=self.grid.nx,
            ny=self.grid.ny,
            n_relax=self._relaxation_states.shape[0],
            n_wall=self._wall_index.size,
            n_sources=self._source_index.size,
            n_receivers=self._receiver_index.size,
            n_steps=n_steps,
            source_length=self._source_signal.shape[1],
            vel_coef=self.dt / (self.medium.density * self.grid.dx),
            pres_coef=self.medium.density * self.medium.sound_speed**2 * self.dt / self.grid.dx,
            src_coef=self.medium.density * self.medium.sound_speed**2 * self.dt,
            relax_scale=self._relaxation_scale,
            p=self._pointer(self.p),
            vx=self._pointer(self.velocity[0]),
            vy=self._pointer(self.velocity[1]),
            psi=self._pointer(self._relaxation_states),
            relax_decay=array4(*self._decay),
            relax_mean=array4(*self._mean),
            relax_gain=array4(*self._gain),
            cell=pointer_array(*[self._pointer(profile) for profile in self._cell]),
            face=pointer_array(*[self._pointer(profile) for profile in self._face]),
            has_layer=int(self.absorbing_layer is not None),
            wall_index=self._indices(self._wall_index),
            wall_from_updated=self._pointer(self._wall_from_updated),
            wall_from_previous=self._pointer(self._wall_from_previous),
            wall_scratch=self._pointer(self._wall_scratch),
            source_index=self._indices(self._source_index),
            source_signal=self._pointer(self._source_signal),
            receiver_index=self._indices(self._receiver_index),
            recording=self._pointer(recording),
            vx_open=self._vx_open.ctypes.data_as(_MASK_POINTER),
            vy_open=self._vy_open.ctypes.data_as(_MASK_POINTER),
            p_keep=self._p_keep.ctypes.data_as(_MASK_POINTER),
            has_rigid=int(self._has_rigid),
            solid_span=self._solid_span.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            n_pres_pressure=len(self._pressure_sources),
            n_pres_velocity=len(self._velocity_sources),
            pres_length=pres_length,
            pp_index=self._indices(pp_index),
            pp_start=self._indices(pp_start),
            pp_length=self._indices(pp_length),
            pp_signal=self._pointer(pp_signal),
            pv_axis=pv_axis.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            pv_index=self._indices(pv_index),
            pv_start=self._indices(pv_start),
            pv_length=self._indices(pv_length),
            pv_signal=self._pointer(pv_signal),
            pv_row=self._indices(pv_row),
        )

        self._library.acfdtd2d_run(ctypes.byref(state), ctypes.c_int64(self.step_index))
        self.step_index += n_steps
        if self._receiver_index.size:
            self._recordings.append(recording)

    def step(self) -> None:
        self.run(1)

    def energy(self) -> float:
        """Total acoustic energy per metre of depth, for the stored ``(p^n, v^{n-1/2})`` pairing."""
        medium = self.medium
        cell_area = self.grid.dx**2

        potential = float(np.dot(self.p.ravel(), self.p.ravel())) / (
            2.0 * medium.density * medium.sound_speed**2
        )

        kinetic = 0.0
        coupling = 0.0
        for axis in range(2):
            component = self.velocity[axis]
            flat = component.ravel()
            kinetic += 0.5 * medium.density * float(np.dot(flat, flat))
            upper = tuple(slice(1, None) if a == axis else slice(None) for a in range(2))
            lower = tuple(slice(None, -1) if a == axis else slice(None) for a in range(2))
            interior = tuple(slice(1, -1) if a == axis else slice(None) for a in range(2))
            gradient = (self.p[upper] - self.p[lower]) / self.grid.dx
            coupling += float(np.sum(component[interior] * gradient))

        return cell_area * (potential + kinetic - 0.5 * self.dt * coupling)


class CScalarFDTD(_MembraneHost):
    """The pressure-only variant: the same scheme with velocity eliminated.

    Two cell-sized arrays instead of four, and three array touches per cell per step instead of
    twelve. It is not an approximation — starting from ``p^{-1} = p^0`` it reproduces a
    pressure-velocity run started from ``v^{-1/2} = 0`` to the last bit, which is what
    ``tests/test_scalar_variant.py`` checks.

    Rigid and locally-reacting walls (``walls``, as in :class:`~ac_fdtd.scalar.ScalarFDTD`). With
    any absorbing wall the kernel evaluates the reference's arithmetic in the reference's order, so
    it is bit-identical to ``ScalarFDTD`` in fp64; the all-rigid room keeps a faster sweep that
    agrees to round-off. Rigid obstacles (``rigid_cells``) close every face touching a solid cell
    and zero the solid cells after each step, as the reference does; a mask with any solid cell
    selects the exact sweep, so it is bit-identical too, all-rigid room included. Only the part of
    each row that touches a solid pays for the masks (:func:`_solid_spans`). Absorbing obstacles
    (``obstacle_admittance``, xi per solid cell) are folded into the wall table exactly as the
    reference folds them, so the C wall pass handles them with no code of its own.

    An open boundary (``absorbing_boundary``) is the reference's CFS-CPML shell, bit-identical in
    fp64: a p-v + CPML update on the shell cells, with the velocity and memory fields stored per
    lined wall in slabs of the shell only (see :meth:`_setup_cpml`), so the interior is still two
    arrays. The scalar update, the exact one, stops at the shell; both are done plane by plane in
    one sweep.
    The relaxation states (air absorption) are not compiled here.

    Membranes (:meth:`add_membrane`) are the reference's too, bit-identical in fp64.

    Soft volume sources and pressure and velocity receivers follow the reference too, with the same
    signatures. Their tables are handed to C once per :meth:`run` chunk and the recordings of
    successive chunks are concatenated, so a run can be split anywhere.
    """

    def __init__(
        self,
        grid: Grid,
        medium: Medium = AIR,
        courant: float = 1.0,
        dtype: np.dtype = np.float64,
        walls: WallAdmittances | None = None,
        rigid_cells: np.ndarray | None = None,
        absorbing_boundary: AbsorbingBoundary | None = None,
        obstacle_admittance: np.ndarray | None = None,
    ) -> None:
        if not 0.0 < courant <= 1.0:
            raise ValueError(f"courant must be in (0, 1], got {courant}")

        self.grid = grid
        self.medium = medium
        self.courant = courant
        self.walls = walls or WallAdmittances()
        self.absorbing_boundary = absorbing_boundary
        self.dtype = np.dtype(dtype)
        self.dt = courant * max_stable_time_step(grid.dx, medium.sound_speed)
        self.step_index = 0

        self._library = _library(self.dtype)
        self._state_type = _scalar_structure(self.dtype)
        if ctypes.sizeof(self._state_type) != self._library.acfdtd_scalar_struct_size():
            raise RuntimeError("the ctypes mirror of acfdtd_scalar no longer matches the C one")

        self._buffers = _two_levels(grid.shape, self.dtype)
        #: Which buffer holds the newest level. The C loop swaps its own pointers once per
        #: step, so after an odd number of steps the roles have changed places.
        self._newest = 0

        # The reference casts lam^2 and a to the working precision before using them; doing the
        # same here is part of being bit-identical (and of matching it in fp32).
        self._lambda_squared = self.dtype.type((medium.sound_speed * self.dt / grid.dx) ** 2)
        # Rigid faces contribute nothing, so an all-rigid room has no wall cells and the C side
        # takes its fast rigid sweep; any absorbing face selects the exact one.
        indices, coefficient = wall_update_coefficients(grid, medium, self.dt, self.walls)
        self._wall_index = np.ascontiguousarray(indices, dtype=np.int64)
        self._wall_a = coefficient.astype(self.dtype)

        # Rigid obstacles as the reference builds them: per axis, a face is open iff neither of its
        # cells is solid, as the 0/1 factors the C Laplacian multiplies by. A mask with no
        # solid cell is no mask (multiplying by 1 changes nothing), which keeps the fast rigid sweep
        # for it; the one-element placeholders only keep the struct pointers valid.
        placeholder = np.ones(1, dtype=np.uint8)
        self._open = [placeholder, placeholder, placeholder]
        self._p_keep = placeholder
        self._solid_span = np.zeros(2, dtype=np.int32)
        self._has_rigid = False
        self._rigid_cells: np.ndarray | None = None
        if rigid_cells is not None:
            rigid = solid_mask(rigid_cells, grid.shape)
            self._rigid_cells = rigid
            if rigid.any():
                self._has_rigid = True
                self._open, self._p_keep = _solid_masks(rigid)
                self._solid_span = _solid_spans(rigid)

        # Flat indices of the solids that absorb, kept so that add_membrane can refuse them.
        self._absorbing_solids = np.empty(0, dtype=np.int64)
        # Before _setup_cpml, which drops the shell's cells from the wall table: the obstacle faces
        # joined there are dropped with them, as the reference drops them.
        if obstacle_admittance is not None:
            if rigid_cells is None:
                raise ValueError(
                    "obstacle_admittance needs rigid_cells: it is read only at solid cells"
                )
            self._merge_obstacle_admittance(obstacle_admittance)

        self._cpml_region = np.zeros(0, dtype=np.int64)
        # The cells the shell leaves to the wave update, and the plain ones along z.
        self._inner = [(0, n) for n in grid.shape]
        self._z_plain = ((0, 0), (0, 0))
        self._cpml_constants = (0.0, 0.0, 0.0)
        self._cpml_profiles: list[np.ndarray] = []
        self._cpml_fields: list[np.ndarray] = []
        if absorbing_boundary is not None:
            self._setup_cpml(absorbing_boundary)
        self._wall_scratch = np.zeros(self._wall_index.size, dtype=self.dtype)

        # Cast as ScalarFDTD casts it; the velocity coefficient stays a Python float, as there.
        self._src_coef = self.dtype.type(medium.density * medium.sound_speed**2 * self.dt)
        self._vel_coef = self.dt / (medium.density * grid.dx)

        self._init_membranes()
        # 1 + a of each cell in the table, negative behind the membrane.
        self._membrane_divisor = np.zeros(0, dtype=self.dtype)
        self._membrane_velocity: list[np.floating] = []  # u^{n-1/2}, the one velocity stored
        # (axis, flat face index) -> membrane number, for the velocity receivers.
        self._membrane_of_face: dict[tuple[int, int], int] = {}
        self._membrane_coefficient = self.dtype.type(
            medium.density * medium.sound_speed**2 * self.dt / grid.dx
        )

        self._sources: list[tuple[int, np.ndarray]] = []
        self._receivers: list[int] = []
        self._recordings: list[np.ndarray] = []
        # Velocity probes: (flat cell, flat cell below along the axis or -1 on the lower wall).
        # The running value v^{n-1/2} of each is carried across chunks in fp64, as the reference
        # carries it.
        self._velocity_probes: list[tuple[int, int]] = []
        self._velocity_faces: list[tuple[int, int]] = []  # (axis, flat face index) of each
        self._velocity_running = np.zeros(0)
        # The address of the velocity of each face of the shell, 0 for the others.
        self._velocity_stored = np.zeros(0, dtype=np.uintp)
        self._velocity_recordings: list[np.ndarray] = []

    @property
    def p(self) -> np.ndarray:
        """The newest pressure level."""
        return self._buffers[self._newest]

    @property
    def sample_rate(self) -> float:
        return 1.0 / self.dt

    @property
    def time(self) -> float:
        return self.step_index * self.dt

    def _merge_obstacle_admittance(self, obstacle_admittance: np.ndarray) -> None:
        """Fold the absorbing obstacle faces into the wall table, as ``ScalarFDTD`` does.

        Each fluid cell next to solid cells gets ``a = (c dt / 2 dx) * sum(xi)`` in float64, added
        to its outer-wall coefficient if it has one; the table is cast to ``dtype`` only at the
        end. Runs before ``_setup_cpml`` so the shell filter sees the merged table.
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

        self._absorbing_solids = np.flatnonzero(rigid & (xi > 0.0))

        # Fluid-cell values are masked out first and solid-solid faces land on solid cells, which
        # are zeroed, so neither ever counts.
        weight = np.where(rigid, xi, 0.0)
        total = np.zeros(grid.shape)
        for axis in range(3):
            lower = tuple(slice(None, -1) if a == axis else slice(None) for a in range(3))
            upper = tuple(slice(1, None) if a == axis else slice(None) for a in range(3))
            total[lower] += weight[upper]
            total[upper] += weight[lower]
        total[rigid] = 0.0
        flat = np.flatnonzero(total.reshape(-1) > 0.0)
        if not flat.size:
            return  # nothing absorbs: leave the wall arrays untouched

        scale = self.medium.sound_speed * self.dt / (2.0 * grid.dx)
        dense = np.zeros(total.size)
        indices, wall_a = wall_update_coefficients(grid, self.medium, self.dt, self.walls)
        dense[indices] = wall_a
        dense[flat] += scale * total.reshape(-1)[flat]
        merged = np.union1d(indices, flat)
        self._wall_index = np.ascontiguousarray(merged, dtype=np.int64)
        self._wall_a = dense[merged].astype(self.dtype)

    def _setup_cpml(self, boundary: AbsorbingBoundary) -> None:
        """The shell of ``ScalarFDTD._setup_cpml``, cut into one box per lined wall.

        The reference keeps the shell state on full-grid arrays and masks its updates; here each
        lined wall gets a box of the shell: the x slabs take the whole y-z cross-section, the y
        slabs fill the x range between them, the z slabs the x-y rectangle between both. The boxes
        are disjoint and cover exactly the shell; each stores its cells and every face bordering
        them, so a face on an edge or corner of the shell is stored by two boxes (the C struct
        explains why that is safe). Profiles and constants are cast as the reference casts them,
        so the kernel multiplies the same rounded numbers.
        """
        grid = self.grid
        shape = grid.shape
        thickness = boundary.thickness
        refuse_oversized_layer(boundary, grid.shape)

        profiles = cpml_axis_profiles_3d(grid, self.medium, self.dt, boundary)
        self._cpml_profiles = [
            np.ascontiguousarray(c, dtype=self.dtype)
            for kind in ("p", "v")
            for axis in range(3)
            for c in profiles[(kind, axis)]
        ]
        cast = self.dtype.type
        self._cpml_constants = (
            cast(1.0 / grid.dx),
            cast(self.dt / self.medium.density),
            cast(self.medium.density * self.medium.sound_speed**2 * self.dt),
        )

        # Per axis, the range of cells left once that axis' lined slabs are taken off.
        lined = [boundary.has_axis(axis) for axis in range(3)]
        self._inner, self._cpml_region, sizes = _shell_boxes(shape, lined, thickness)
        self._z_plain = (
            _plain_range(*self._cpml_profiles[6:9]),
            _plain_range(*self._cpml_profiles[15:18]),
        )
        # vx, psi_vx, vy, psi_vy, vz, psi_vz, psi_px, psi_py, psi_pz: the state that persists
        # across run calls. ``faces=()`` leaves them empty, a valid (empty) shell as there.
        self._cpml_fields = [np.zeros(size, dtype=self.dtype) for size in sizes]

        # As in the reference, the impedance-wall correction applies to interior wall cells only.
        keep = ~self._in_shell(self._wall_index)
        self._wall_index = np.ascontiguousarray(self._wall_index[keep])
        self._wall_a = self._wall_a[keep]

    def _in_shell(self, cells: np.ndarray) -> np.ndarray:
        """Which of these cells (flat indices) are in the absorbing shell.

        Tested on the coordinates: a grid-sized shell mask is what this class avoids.
        """
        inside = np.zeros(cells.size, dtype=bool)
        boundary = self.absorbing_boundary
        if boundary is None or not cells.size:
            return inside
        shape = self.grid.shape
        for axis, along in enumerate(np.unravel_index(cells, shape)):
            low, high = boundary.has_axis(axis)
            if low:
                inside |= along < boundary.thickness
            if high:
                inside |= along >= shape[axis] - boundary.thickness
        return inside

    def _flat(self, cell: tuple[int, ...]) -> int:
        return (cell[0] * self.grid.ny + cell[1]) * self.grid.nz + cell[2]

    def add_volume_source(self, point: tuple[float, float, float], signal: np.ndarray) -> None:
        """A soft source on the simulation's clock: sample ``k`` belongs to global step ``k``."""
        cell = self.grid.cell_index(point)
        flat = self._flat(cell)
        in_shell = bool(self._in_shell(np.array([flat]))[0])
        increments = source_increments(
            signal_samples(signal, self.dtype), self.step_index, in_shell
        )
        self._sources.append((flat, increments))

    def add_membrane(self, faces: MembraneFaces, driver: MembraneDriver) -> int:
        """As :meth:`ac_fdtd.scalar.ScalarFDTD.add_membrane`, with the same refusals, above all
        this: **the driver must have been built with** ``dt=solver.dt``."""
        if faces.shape == self.grid.shape:  # another shape is refused below
            stride = math.prod(self.grid.shape[faces.axis + 1 :]) * faces.normal_sign
            plug = np.concatenate([faces.front - stride, faces.back + stride])
            if self._in_shell(np.concatenate([faces.front, faces.back, plug])).any():
                raise ValueError("a membrane bordering the absorbing shell is not supported")
            if np.intersect1d(plug, self._absorbing_solids).size:
                raise ValueError("the cells of a membrane must have a zero obstacle_admittance")
        cells = np.concatenate([faces.front, faces.back])
        number = self._attach_membrane(faces, driver, cells)

        divisor = np.ones(cells.size, dtype=self.dtype)
        for part in (slice(None, faces.front.size), slice(faces.front.size, None)):
            # In two parts: a cell between two leaves of a plug is in both.
            _, here, there = np.intersect1d(cells[part], self._wall_index, return_indices=True)
            divisor[part][here] += self._wall_a[there]
        divisor[faces.front.size :] *= -1.0
        self._membrane_divisor = np.append(self._membrane_divisor, divisor)
        self._membrane_velocity.append(self.dtype.type(0.0))
        for face in faces.faces:
            self._membrane_of_face[faces.axis, int(face)] = number
        return number

    def _kernel_value(self, membrane: int, velocity: float) -> np.floating:
        """``K (u^{n+1/2} - u^{n-1/2})``, rounded as the reference rounds it."""
        new = self.dtype.type(velocity)
        change = new - self._membrane_velocity[membrane]
        self._membrane_velocity[membrane] = new
        return self._membrane_coefficient * change

    def add_pressure_receiver(self, point: tuple[float, float, float]) -> int:
        self._receivers.append(self._flat(self.grid.cell_index(point)))
        return len(self._receivers) - 1

    def add_velocity_receiver(self, point: tuple[float, float, float], axis: int) -> int:
        """``v^{n-1/2}`` on the lower face of ``point`` along ``axis``, rebuilt from the two cells
        as :meth:`ac_fdtd.scalar.ScalarFDTD.add_velocity_receiver` does; zero on a lower
        wall and on a face of a solid cell, the membrane's own velocity on its faces, and the
        stored one on a face of the absorbing shell. Anywhere else, before the first step only."""
        if axis not in (0, 1, 2):
            raise ValueError(f"a velocity receiver needs axis in (0, 1, 2), got {axis!r}")
        cell = self.grid.cell_index(point)
        lower = -1  # the kernel records 0 for it
        if cell[axis] > 0:
            below = list(cell)
            below[axis] -= 1
            rigid = self._rigid_cells
            if rigid is None or not (rigid[cell] or rigid[tuple(below)]):
                lower = self._flat(tuple(below))
        face = int(np.ravel_multi_index(cell, self.grid.velocity_shape(axis)))
        stored = self._stored_velocity(cell, axis) if lower >= 0 else 0
        if not (stored or (axis, face) in self._membrane_of_face):
            refuse_after_start(self.step_index, "add a velocity receiver")
        self._velocity_probes.append((self._flat(cell), lower))
        self._velocity_stored = np.append(self._velocity_stored, np.uintp(stored))
        self._velocity_faces.append((axis, face))
        self._velocity_running = np.append(self._velocity_running, 0.0)
        return len(self._velocity_probes) - 1

    def _stored_velocity(self, cell: tuple[int, int, int], axis: int) -> int:
        """The address of the velocity of the face below ``cell``, if it is one of the shell, or 0.

        Two boxes may store the same face: they hold the same value.
        """
        for row in self._cpml_region.reshape(-1, _CPML_COLUMNS_3D):
            low, high = row[0:6:2], row[1:6:2] + (np.arange(3) == axis)
            if np.all(cell >= low) and np.all(cell < high):
                place = np.ravel_multi_index(tuple(cell - low), tuple(high - low))
                pool = self._cpml_fields[2 * axis]  # velocities and their memories alternate
                return pool.ctypes.data + int(row[7 + axis] + place) * pool.itemsize
        return 0

    @property
    def recorded_pressure(self) -> np.ndarray:
        """Everything the receivers have recorded, as ``(channel, sample)``.

        Raises:
            ValueError: If they were added at different steps: :meth:`pressure_recording` reads one.
        """
        if not len(self._receivers):
            return np.zeros((0, 0))
        return table_of_chunks(self._recordings, len(self._receivers), self.dtype, "pressure")

    def pressure_recording(self, channel: int) -> np.ndarray:
        """What one receiver has recorded since it was added."""
        return channel_of_chunks(self._recordings, len(self._receivers), channel, self.dtype)

    @property
    def recorded_velocity(self) -> np.ndarray:
        """Everything the velocity receivers have recorded, as ``(channel, sample)``.

        Raises:
            ValueError: If they were added at different steps: :meth:`velocity_recording` reads one.
        """
        if not len(self._velocity_probes):
            return np.zeros((0, 0))
        return table_of_chunks(
            self._velocity_recordings, len(self._velocity_probes), self.dtype, "velocity"
        )

    def velocity_recording(self, channel: int) -> np.ndarray:
        """What one receiver has recorded since it was added."""
        return channel_of_chunks(
            self._velocity_recordings, len(self._velocity_probes), channel, self.dtype
        )

    @property
    def previous(self) -> np.ndarray:
        """The level before it. Equal to :attr:`p` at rest, which is the state ``v = 0``."""
        return self._buffers[1 - self._newest]

    def set_threads(self, count: int) -> int:
        """Use ``count`` threads (``0``: the default for this machine); returns the count set."""
        return int(self._library.acfdtd_set_threads(int(count)))

    def set_initial_pressure(self, field: np.ndarray) -> None:
        """Start from a given pressure at rest — both levels equal, so the velocity is zero."""
        refuse_after_start(self.step_index, "set the initial pressure")
        for buffer in self._buffers:
            buffer[:] = field

    @property
    def threads(self) -> int:
        return int(self._library.acfdtd_thread_count())

    def run(self, n_steps: int) -> None:
        if n_steps <= 0:
            return
        real = ctypes.c_double if self.dtype == np.float64 else ctypes.c_float
        real_pointer = ctypes.POINTER(real)
        index_pointer = ctypes.POINTER(ctypes.c_int64)

        # Built once per chunk, never per step: the C loop does not call back into Python.
        # The signals go in whole, one after another; C indexes them by the global step.
        source_index = np.array([flat for flat, _ in self._sources], dtype=np.int64)
        source_length = np.array([signal.size for _, signal in self._sources], dtype=np.int64)
        source_offset = np.zeros(len(self._sources), dtype=np.int64)
        if self._sources:
            source_offset[1:] = np.cumsum(source_length)[:-1]
        # One spare element, so the pool has an address even when every signal is empty.
        source_pool = np.ascontiguousarray(
            np.concatenate([signal for _, signal in self._sources] + [np.zeros(1, self.dtype)]),
            dtype=self.dtype,
        )
        receiver_index = np.array(self._receivers, dtype=np.int64)
        recording = np.zeros((len(self._receivers), n_steps), dtype=self.dtype)
        velocity_cell = np.array([cell for cell, _ in self._velocity_probes], dtype=np.int64)
        velocity_lower = np.array([lower for _, lower in self._velocity_probes], dtype=np.int64)
        velocity_difference = np.zeros((len(self._velocity_probes), n_steps), dtype=self.dtype)

        state = self._state_type(
            nx=self.grid.nx,
            ny=self.grid.ny,
            nz=self.grid.nz,
            n_steps=n_steps,
            lambda_squared=self._lambda_squared,
            current=self.p.ctypes.data_as(ctypes.POINTER(real)),
            previous=self.previous.ctypes.data_as(ctypes.POINTER(real)),
            n_wall=self._wall_index.size,
            wall_index=self._wall_index.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            wall_a=self._wall_a.ctypes.data_as(ctypes.POINTER(real)),
            wall_scratch=self._wall_scratch.ctypes.data_as(ctypes.POINTER(real)),
            step_offset=self.step_index,
            src_coef=self._src_coef,
            n_sources=len(self._sources),
            source_index=source_index.ctypes.data_as(index_pointer),
            source_offset=source_offset.ctypes.data_as(index_pointer),
            source_length=source_length.ctypes.data_as(index_pointer),
            source_pool=source_pool.ctypes.data_as(real_pointer),
            n_receivers=len(self._receivers),
            receiver_index=receiver_index.ctypes.data_as(index_pointer),
            recording=recording.ctypes.data_as(real_pointer),
            n_velocity=len(self._velocity_probes),
            velocity_cell=velocity_cell.ctypes.data_as(index_pointer),
            velocity_lower=velocity_lower.ctypes.data_as(index_pointer),
            velocity_stored=self._velocity_stored.ctypes.data,
            velocity_difference=velocity_difference.ctypes.data_as(real_pointer),
            x_open=self._open[0].ctypes.data_as(_MASK_POINTER),
            y_open=self._open[1].ctypes.data_as(_MASK_POINTER),
            z_open=self._open[2].ctypes.data_as(_MASK_POINTER),
            p_keep=self._p_keep.ctypes.data_as(_MASK_POINTER),
            has_rigid=int(self._has_rigid),
            solid_span=self._solid_span.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            n_membranes=len(self._membranes),
            membrane_offset=self._membrane_offset.ctypes.data_as(index_pointer),
            membrane_index=self._membrane_index.ctypes.data_as(index_pointer),
            membrane_divisor=self._membrane_divisor.ctypes.data_as(real_pointer),
            membrane_value=self._membrane_value.ctypes.data_as(real_pointer),
            n_cpml_regions=self._cpml_region.size // _CPML_COLUMNS_3D,
            cpml_region=self._cpml_region.ctypes.data_as(index_pointer),
            inner=tuple(bound for bounds in self._inner for bound in bounds),
            z_plain_p=self._z_plain[0],
            z_plain_v=self._z_plain[1],
            inverse_dx=self._cpml_constants[0],
            cpml_cv=self._cpml_constants[1],
            cpml_cp=self._cpml_constants[2],
        )
        # The shell arrays, set by name; left NULL without a shell (n_cpml_regions is then 0). The
        # field pools are written in place, so the shell state carries into the next run.
        for name, array in zip(_CPML_PROFILE_NAMES_3D, self._cpml_profiles, strict=False):
            setattr(state, name, array.ctypes.data_as(real_pointer))
        for name, array in zip(_CPML_FIELD_NAMES_3D, self._cpml_fields, strict=False):
            setattr(state, name, array.ctypes.data_as(real_pointer))
        start = self.step_index

        def kernel(first: int, last: int) -> None:
            self._library.acfdtd_scalar_run(ctypes.byref(state), first, last)
            self.step_index = start + last
            self._newest ^= (last - first) & 1

        try:
            self._advance(kernel, n_steps)
        finally:
            # A driver may raise: what was recorded up to there is kept, and only that.
            done = self.step_index - start
            if self._receivers:
                self._recordings.append(recording[:, :done])
            if self._velocity_probes and done:
                self._integrate_velocity(velocity_difference[:, :done], start)

    def _integrate_velocity(self, difference: np.ndarray, start: int) -> None:
        """The reference's running sum ``v <- v - (dt / (rho dx)) d``, a chunk at a time.

        Each sample is ``v`` before the step's increment, so the row is the cumulative sum of
        ``[v, -c d_0, -c d_1, ...]`` without its last element, which is the new running value.
        ``cumsum`` adds strictly left to right in fp64, and ``v - x`` equals ``v + (-x)`` exactly,
        so this is the reference's sequence of roundings. A probe on a lower wall has ``d = 0``
        and stays at zero, and so does one on a membrane, whose row is then its ``u^{n-1/2}``. On a
        face of the shell the kernel has recorded the velocity itself.
        """
        n_steps = difference.shape[1]
        terms = np.empty((difference.shape[0], n_steps + 1))
        terms[:, 0] = self._velocity_running
        terms[:, 1:] = -(self._vel_coef * difference.astype(np.float64))
        sums = np.cumsum(terms, axis=1)
        for row, face in enumerate(self._velocity_faces):
            if self._velocity_stored[row]:
                sums[row, :n_steps] = difference[row]
                continue
            number = self._membrane_of_face.get(face)
            if number is not None:
                faces, _, samples = self._membranes[number]
                # Its record holds u^{n+1/2} at index n, from step 0; at rest before that.
                past = samples[max(start - 1, 0) : start + n_steps - 1]
                history = [0.0] * (start == 0) + [velocity for _, velocity, _ in past]
                sums[row, :n_steps] = faces.normal_sign * np.array(history, dtype=self.dtype)
        self._velocity_recordings.append(sums[:, :n_steps])
        self._velocity_running = sums[:, n_steps].copy()


class CScalarFDTD2D:
    """The pressure-only 2D scheme with its time loop compiled (``ac_fdtd.scalar2d`` in C).

    Two cell arrays instead of three: the fast, low-memory path in 2D. It is the same scheme as
    :class:`~ac_fdtd.scheme2d.AcousticFDTD2D`, not an approximation — bit-identical to
    :class:`~ac_fdtd.scalar2d.ScalarFDTD2D` — with rigid and
    locally-reacting walls, rigid obstacles, absorbing obstacles (``obstacle_admittance``: the
    normalised admittance of each solid cell, folded into the wall table so it combines with the
    walls, the rigid cells and the CPML shell), soft volume sources, prescribed pressure and
    velocity sources, pressure receivers, and the CFS-CPML open boundary (``absorbing_boundary``,
    the shell of :mod:`ac_fdtd.cpml2d`). The matched layer, air absorption and velocity receivers
    are not compiled here; the NumPy reference carries those.

    With an absorbing boundary the interior still holds two arrays: the shell's velocity and memory
    fields are stored per lined wall, as slabs of the shell's own depth, never as grid-sized fields.

    As with the other compiled kernels :meth:`run` is the unit of work, and the two pressure levels
    are ordinary NumPy arrays C writes into.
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
        obstacle_admittance: np.ndarray | None = None,
    ) -> None:
        if not 0.0 < courant <= 1.0:
            raise ValueError(f"courant must be in (0, 1], got {courant}")

        self.grid = grid
        self.medium = medium
        self.courant = courant
        self.dtype = np.dtype(dtype)
        self.walls = walls or WallAdmittances2D()
        self.dt = courant * max_stable_time_step_2d(grid.dx, medium.sound_speed)
        self.step_index = 0
        self.absorbing_boundary = absorbing_boundary

        self._library = _library(self.dtype)
        self._state_type = _scalar_structure_2d(self.dtype)
        if ctypes.sizeof(self._state_type) != self._library.acfdtd2d_scalar_struct_size():
            raise RuntimeError(
                "the ctypes mirror of the 2D scalar C struct no longer matches the C definition: "
                f"{ctypes.sizeof(self._state_type)} bytes here, "
                f"{self._library.acfdtd2d_scalar_struct_size()} bytes there"
            )

        self._lambda_squared = (medium.sound_speed * self.dt / grid.dx) ** 2
        self._src_coef = medium.density * medium.sound_speed**2 * self.dt
        # The two face constants, computed as ac_fdtd.scalar2d.ScalarFDTD2D computes them so the
        # kernel multiplies the same rounded numbers.
        self._pres_coef = medium.density * medium.sound_speed**2 * self.dt / grid.dx
        self._vel_coef = self.dt / (medium.density * grid.dx)

        self._buffers = _two_levels(grid.shape, self.dtype)
        self._newest = 0

        indices, coefficient = wall_update_coefficients_2d(grid, medium, self.dt, self.walls)
        self._wall_index = np.ascontiguousarray(indices, dtype=np.int64)
        self._wall_a = coefficient.astype(self.dtype)

        # The kernel takes the plane as a slab one cell thick, its y being the slab's z: the masks
        # and the spans are those of the 3D class.
        self._rigid: np.ndarray | None = None
        self._has_rigid = False
        self._open = [np.ones(1, dtype=np.uint8)] * 3
        self._p_keep = np.ones(1, dtype=np.uint8)
        self._solid_span = np.zeros(2, dtype=np.int32)
        if rigid_cells is not None:
            rigid = solid_mask(rigid_cells, grid.shape)
            self._rigid = rigid
            self._has_rigid = bool(rigid.any())
            if self._has_rigid:
                self._open, self._p_keep = _solid_masks(rigid[:, None, :])
                self._solid_span = _solid_spans(rigid[:, None, :])

        if obstacle_admittance is not None:
            if rigid_cells is None:
                raise ValueError(
                    "obstacle_admittance needs rigid_cells: it is read only at solid cells"
                )
            self._merge_obstacle_admittance(obstacle_admittance)

        # Without a shell, all the cells are inside it.
        self._inner = [(0, grid.nx), (0, 1), (0, grid.ny)]
        self._z_plain = ((0, 0), (0, 0))
        self._cpml_region = np.zeros(0, dtype=np.int64)
        self._cpml_constants = (0.0, 0.0, 0.0)
        self._cpml_profiles: list[np.ndarray] = []
        self._cpml_fields: list[np.ndarray] = []
        if absorbing_boundary is not None:
            self._setup_cpml(absorbing_boundary)
        self._wall_scratch = np.zeros(self._wall_index.size, dtype=self.dtype)

        self._sources: list[tuple[tuple[int, int], np.ndarray]] = []
        self._receivers: list[tuple[int, int]] = []
        self._recordings: list[np.ndarray] = []

        # Prescribed sources, in insertion order: (kind, target, start, samples). kind 0 drives a
        # face (target = face index), kind 1 holds a pressure node (target = flat cell index), kind
        # 2 one of the shell.
        self._windows: list[tuple[int, int, int, np.ndarray]] = []
        # What holding each node has added to its last value: see ac_fdtd.three_level.
        self._window_added = np.zeros(0, dtype=self.dtype)
        # Driven faces, one entry per (axis, cell), in creation order. The stored velocity values
        # persist across run calls; the rest is fixed geometry, fixed when the face is created.
        self._face_index: dict[tuple[int, tuple[int, int]], int] = {}
        self._face_cells: list[int] = []
        self._face_lowers: list[int] = []
        self._face_a_cells: list[float] = []
        self._face_a_lowers: list[float] = []
        self._face_closed: list[int] = []
        self._face_value = np.zeros(0, dtype=self.dtype)

    def _merge_obstacle_admittance(self, obstacle_admittance: np.ndarray) -> None:
        """Fold the absorbing obstacle faces into the wall table, as ``ScalarFDTD2D`` does.

        Each fluid cell next to solid cells gets ``a = (c dt / 2 dx) * sum(xi)`` in float64, added
        to its outer-wall coefficient if it has one; the table is cast to ``dtype`` only at the
        end. Runs before ``_setup_cpml`` so the shell filter sees the merged table.
        """
        grid = self.grid
        rigid = self._rigid
        assert rigid is not None
        xi = np.asarray(obstacle_admittance, dtype=np.float64)
        if xi.shape != grid.shape:
            raise ValueError(
                f"obstacle_admittance shape {xi.shape} does not match the grid {grid.shape}"
            )
        solid_xi = xi[rigid]
        if not np.all(np.isfinite(solid_xi)) or np.any(solid_xi < 0.0):
            raise ValueError("obstacle_admittance must be finite and >= 0 at every solid cell")

        # Fluid-cell values are masked out first and solid-solid faces land on solid cells, which
        # are zeroed, so neither ever counts.
        weight = np.where(rigid, xi, 0.0)
        total = np.zeros(grid.shape)
        total[:-1, :] += weight[1:, :]
        total[1:, :] += weight[:-1, :]
        total[:, :-1] += weight[:, 1:]
        total[:, 1:] += weight[:, :-1]
        total[rigid] = 0.0
        flat = np.flatnonzero(total.reshape(-1) > 0.0)
        if not flat.size:
            return  # nothing absorbs: leave the wall arrays untouched

        scale = self.medium.sound_speed * self.dt / (2.0 * grid.dx)
        dense = np.zeros(total.size)
        indices, wall_a = wall_update_coefficients_2d(grid, self.medium, self.dt, self.walls)
        dense[indices] = wall_a
        dense[flat] += scale * total.reshape(-1)[flat]
        merged = np.union1d(indices, flat)
        self._wall_index = np.ascontiguousarray(merged, dtype=np.int64)
        self._wall_a = dense[merged].astype(self.dtype)

    @property
    def p(self) -> np.ndarray:
        """The newest pressure level."""
        return self._buffers[self._newest]

    @property
    def previous(self) -> np.ndarray:
        return self._buffers[1 - self._newest]

    @property
    def sample_rate(self) -> float:
        return 1.0 / self.dt

    @property
    def time(self) -> float:
        return self.step_index * self.dt

    @property
    def threads(self) -> int:
        return int(self._library.acfdtd_thread_count())

    def set_threads(self, count: int) -> int:
        return int(self._library.acfdtd_set_threads(int(count)))

    def set_initial_pressure(self, field: np.ndarray) -> None:
        """Start from a given pressure at rest — both levels equal, so the velocity is zero."""
        refuse_after_start(self.step_index, "set the initial pressure")
        for buffer in self._buffers:
            buffer[:] = field

    def add_volume_source(self, point: tuple[float, float], signal: np.ndarray) -> None:
        cell = self.grid.cell_index(point)
        samples = signal_samples(signal, self.dtype)
        increments = source_increments(samples, self.step_index, self._in_shell(cell))
        self._sources.append((cell, increments))

    def add_prescribed_source(
        self,
        point: tuple[float, float],
        signal: np.ndarray,
        start: int = 0,
        kind: str = "pressure",
        axis: int | None = None,
    ) -> None:
        """The contract of :meth:`ac_fdtd.scalar2d.ScalarFDTD2D.add_prescribed_source`, compiled.

        A pressure source holds the cell at ``signal``; a velocity source drives the lower face of
        the cell containing ``point`` along ``axis``. The stored face values and the windows are
        carried across :meth:`run` calls, so a run can be split anywhere.
        """
        start = first_step(start)
        samples = signal_samples(signal, self.dtype)
        cell = self.grid.cell_index(point)
        if kind == "pressure":
            if axis is not None:
                raise ValueError("axis is meaningless for a pressure source; leave it None")
            self._add_window(
                2 if self._in_shell(cell) else 1, cell[0] * self.grid.ny + cell[1], start, samples
            )
        elif kind == "velocity":
            if axis not in (0, 1):
                raise ValueError(f"velocity source needs axis in (0, 1), got {axis!r}")
            face = self.grid.face_index(point, axis)
            if self.absorbing_boundary is not None:
                if any(self._in_shell(side) for side in self._cells_beside(face, axis)):
                    raise ValueError(
                        "a velocity source on a face bordering the absorbing shell is not "
                        "supported (no reference has a CPML plus a driven face)"
                    )
            self._add_window(0, self._face(axis, face), start, samples)
        else:
            raise ValueError(f"kind must be 'pressure' or 'velocity', got {kind!r}")

    def _add_window(self, kind: int, target: int, start: int, samples: np.ndarray) -> None:
        self._windows.append((kind, target, start, samples))
        self._window_added = np.append(self._window_added, self.dtype.type(0.0))

    def _cells_beside(self, face: tuple[int, int], axis: int) -> list[tuple[int, int]]:
        return ScalarFDTD2D._cells_beside(self, face, axis)

    def _face(self, axis: int, place: tuple[int, int]) -> int:
        """The number of the driven face at ``place`` in the velocity grid of ``axis``, created at
        rest on first use.

        The geometry is decided here, once: the flat indices of the two cells it separates, -1 for
        the one beyond a wall, their wall coefficients (zero off the wall ring, read from the same
        table the walls use), and whether a rigid obstacle closes the face. Mirrors
        ``ScalarFDTD2D._velocity_face``.
        """
        key = (axis, place)
        existing = self._face_index.get(key)
        if existing is not None:
            return existing
        if self.step_index > 0:
            # As in ScalarFDTD2D: a new face starts at v = 0, which is only true from rest.
            raise ValueError("a velocity source on a new face must be added before the first step")

        beside = self._cells_beside(place, axis)
        flats = [cell[0] * self.grid.ny + cell[1] for cell in beside]
        flat = flats[0] if beside[0] == place else -1
        lower = flats[-1] if beside[-1] != place else -1
        a_cell, a_lower = (self._wall_coefficient(f) if f >= 0 else 0.0 for f in (flat, lower))
        closed = self._rigid is not None and lower >= 0
        closed = closed and any(bool(self._rigid[cell]) for cell in beside)

        index = len(self._face_cells)
        self._face_index[key] = index
        self._face_cells.append(flat)
        self._face_lowers.append(lower)
        self._face_a_cells.append(float(a_cell))
        self._face_a_lowers.append(float(a_lower))
        self._face_closed.append(int(closed))
        self._face_value = np.append(self._face_value, self.dtype.type(0.0))
        return index

    def _setup_cpml(self, boundary: AbsorbingBoundary2D) -> None:
        """The shell of ``ScalarFDTD2D._setup_cpml``, as that of a slab one cell thick.

        The reference keeps the shell state on full-grid arrays and masks its updates; here each
        lined wall gets a box of the shell with its own cells and faces (:func:`_shell_boxes`).
        Profiles and constants are cast as the reference casts them, so the kernel multiplies the
        same rounded numbers.
        """
        grid = self.grid
        nx, ny = grid.shape
        thickness = boundary.thickness
        refuse_oversized_layer(boundary, grid.shape)

        profiles = cpml_axis_profiles(grid, self.medium, self.dt, boundary)
        none = [np.array([value, value]) for value in (1.0, 1.0, 0.0)]  # kappa, b, a of no layer
        self._cpml_profiles = [
            np.ascontiguousarray(c, dtype=self.dtype)
            for kind in ("p", "v")
            for axis_profiles in (profiles[(kind, 0)], none, profiles[(kind, 1)])
            for c in axis_profiles
        ]
        cast = self.dtype.type
        self._cpml_constants = (
            cast(1.0 / grid.dx),
            cast(self.dt / self.medium.density),
            cast(self.medium.density * self.medium.sound_speed**2 * self.dt),
        )

        lined = [boundary.has_axis(0), (False, False), boundary.has_axis(1)]
        self._inner, self._cpml_region, sizes = _shell_boxes((nx, 1, ny), lined, thickness)
        self._z_plain = (
            _plain_range(*self._cpml_profiles[6:9]),
            _plain_range(*self._cpml_profiles[15:18]),
        )
        # The state of the shell, which persists across run calls.
        self._cpml_fields = [np.zeros(size, dtype=self.dtype) for size in sizes]

        # As in the reference: an impedance wall correction only applies to interior wall cells,
        # and the driven-face wall coefficients are then read from the filtered table too.
        i, j = np.divmod(self._wall_index, ny)
        (i0, i1), _, (j0, j1) = self._inner
        keep = (i >= i0) & (i < i1) & (j >= j0) & (j < j1)
        self._wall_index = np.ascontiguousarray(self._wall_index[keep])
        self._wall_a = self._wall_a[keep]

    def _in_shell(self, cell: tuple[int, int]) -> bool:
        (i0, i1), _, (j0, j1) = self._inner
        return not (i0 <= cell[0] < i1 and j0 <= cell[1] < j1)

    def _wall_coefficient(self, flat: int) -> float:
        hits = np.flatnonzero(self._wall_index == flat)
        return float(self._wall_a[hits[0]]) if hits.size else 0.0

    def add_pressure_receiver(self, point: tuple[float, float]) -> int:
        index = self.grid.cell_index(point)
        flat = index[0] * self.grid.ny + index[1]
        self._receivers.append((len(self._receivers), flat))
        return len(self._receivers) - 1

    @property
    def recorded_pressure(self) -> np.ndarray:
        """Everything the receivers have recorded, as ``(channel, sample)``.

        Raises:
            ValueError: If they were added at different steps: :meth:`pressure_recording` reads one.
        """
        return table_of_chunks(self._recordings, len(self._receivers), self.dtype, "pressure")

    def pressure_recording(self, channel: int) -> np.ndarray:
        """What one receiver has recorded since it was added."""
        return channel_of_chunks(self._recordings, len(self._receivers), channel, self.dtype)

    def run(self, n_steps: int) -> None:
        if n_steps <= 0:
            return
        real = ctypes.c_double if self.dtype == np.float64 else ctypes.c_float

        # The signals one after another; the kernel indexes them by the global step. One spare
        # element, so the pool has an address even when every signal is empty.
        source_index = np.array(
            [index[0] * self.grid.ny + index[1] for index, _ in self._sources], dtype=np.int64
        )
        source_length = np.array([signal.size for _, signal in self._sources], dtype=np.int64)
        source_offset = np.cumsum(source_length) - source_length
        source_pool = np.concatenate(
            [signal for _, signal in self._sources] + [np.zeros(1, self.dtype)]
        )

        receiver_index = np.array([flat for _, flat in self._receivers], dtype=np.int64)
        recording = np.zeros((len(self._receivers), n_steps), dtype=self.dtype)

        # Prescribed windows, flattened: their samples are concatenated into one pool, and each
        # window records where its own run starts in that pool.
        n_windows = len(self._windows)
        window_kind = np.array([w[0] for w in self._windows], dtype=np.int32)
        window_target = np.array([w[1] for w in self._windows], dtype=np.int64)
        window_start = np.array([w[2] for w in self._windows], dtype=np.int64)
        window_length = np.array([w[3].size for w in self._windows], dtype=np.int64)
        window_offset = np.zeros(n_windows, dtype=np.int64)
        if n_windows:
            window_offset[1:] = np.cumsum(window_length)[:-1]
        window_pool = np.ascontiguousarray(
            np.concatenate([w[3] for w in self._windows] or [np.zeros(0, dtype=self.dtype)]),
            dtype=self.dtype,
        )

        n_faces = len(self._face_cells)
        face_cell = np.array(self._face_cells, dtype=np.int64)
        face_lower = np.array(self._face_lowers, dtype=np.int64)
        face_a_cell = np.array(self._face_a_cells, dtype=self.dtype)
        face_a_lower = np.array(self._face_a_lowers, dtype=self.dtype)
        face_closed = np.array(self._face_closed, dtype=np.int32)
        face_value = np.ascontiguousarray(self._face_value, dtype=self.dtype)
        face_drive = np.zeros(n_faces, dtype=self.dtype)
        face_driven = np.zeros(n_faces, dtype=np.int32)

        real_pointer = ctypes.POINTER(real)
        index_pointer = ctypes.POINTER(ctypes.c_int64)
        wave = _scalar_structure(self.dtype)(
            nx=self.grid.nx,
            ny=1,
            nz=self.grid.ny,
            n_steps=n_steps,
            lambda_squared=self._lambda_squared,
            current=self.p.ctypes.data_as(real_pointer),
            previous=self.previous.ctypes.data_as(real_pointer),
            n_wall=self._wall_index.size,
            wall_index=self._wall_index.ctypes.data_as(index_pointer),
            wall_a=self._wall_a.ctypes.data_as(real_pointer),
            wall_scratch=self._wall_scratch.ctypes.data_as(real_pointer),
            step_offset=self.step_index,
            src_coef=self._src_coef,
            n_sources=len(self._sources),
            source_index=source_index.ctypes.data_as(index_pointer),
            source_offset=source_offset.ctypes.data_as(index_pointer),
            source_length=source_length.ctypes.data_as(index_pointer),
            source_pool=source_pool.ctypes.data_as(real_pointer),
            n_receivers=len(self._receivers),
            receiver_index=receiver_index.ctypes.data_as(index_pointer),
            recording=recording.ctypes.data_as(real_pointer),
            x_open=self._open[0].ctypes.data_as(_MASK_POINTER),
            y_open=self._open[1].ctypes.data_as(_MASK_POINTER),
            z_open=self._open[2].ctypes.data_as(_MASK_POINTER),
            p_keep=self._p_keep.ctypes.data_as(_MASK_POINTER),
            has_rigid=int(self._has_rigid),
            solid_span=self._solid_span.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            n_cpml_regions=self._cpml_region.size // _CPML_COLUMNS_3D,
            cpml_region=self._cpml_region.ctypes.data_as(index_pointer),
            inner=tuple(bound for bounds in self._inner for bound in bounds),
            z_plain_p=self._z_plain[0],
            z_plain_v=self._z_plain[1],
            inverse_dx=self._cpml_constants[0],
            cpml_cv=self._cpml_constants[1],
            cpml_cp=self._cpml_constants[2],
        )
        # The shell arrays, set by name; left NULL without a shell (n_cpml_regions is then 0). The
        # field pools are written in place, so the shell state carries into the next run.
        for name, array in zip(_CPML_PROFILE_NAMES_3D, self._cpml_profiles, strict=False):
            setattr(wave, name, array.ctypes.data_as(real_pointer))
        for name, array in zip(_CPML_FIELD_NAMES_3D, self._cpml_fields, strict=False):
            setattr(wave, name, array.ctypes.data_as(real_pointer))
        state = self._state_type(
            wave=wave,
            vel_coef=self._vel_coef,
            pres_coef=self._pres_coef,
            n_faces=n_faces,
            face_cell=face_cell.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            face_lower=face_lower.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            face_a_cell=face_a_cell.ctypes.data_as(ctypes.POINTER(real)),
            face_a_lower=face_a_lower.ctypes.data_as(ctypes.POINTER(real)),
            face_closed=face_closed.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            face_value=face_value.ctypes.data_as(ctypes.POINTER(real)),
            face_drive=face_drive.ctypes.data_as(ctypes.POINTER(real)),
            face_driven=face_driven.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            n_windows=n_windows,
            window_kind=window_kind.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            window_target=window_target.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            window_start=window_start.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            window_length=window_length.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            window_offset=window_offset.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            window_pool=window_pool.ctypes.data_as(ctypes.POINTER(real)),
            window_added=self._window_added.ctypes.data_as(ctypes.POINTER(real)),
        )
        self._library.acfdtd2d_scalar_run(ctypes.byref(state))
        self._face_value = face_value
        self.step_index += n_steps
        self._newest ^= n_steps & 1
        if self._receivers:
            self._recordings.append(recording)
