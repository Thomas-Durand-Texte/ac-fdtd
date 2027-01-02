"""Compile the kernels to WebAssembly, for this package in a browser under Pyodide.

Nothing can be compiled there, so :mod:`ac_fdtd.c_backend` loads a library made beforehand by::

    python -m ac_fdtd.wasm_build FOLDER

and put next to the C source, in the package given to the browser. It is refused if the source has
changed since: its name says what it was made from.

Emscripten is not needed. The kernels call nothing but ``memcpy`` and the like, which Pyodide has,
so a clang that knows ``wasm32`` and the linker ``wasm-ld`` are enough. Apple's clang is one. The
linker comes with LLVM, and with Rust; ``WASM_LD`` in the environment names another.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from .c_backend import SOURCE, WASM_FLAGS, wasm_library_name

__all__ = ["build_wasm", "find_linker"]

#: A library that Pyodide can load next to the others: its place in memory is decided then. The
#: functions it does not have itself are looked for in Python's own module.
_LINK_FLAGS = [
    "--experimental-pic",
    "-shared",
    "--no-entry",
    "--export-dynamic",
    "--allow-undefined",
    "--strip-all",
]


def find_linker() -> str | None:
    """``wasm-ld``: the one of ``WASM_LD``, of the path, or of Rust."""
    found = os.environ.get("WASM_LD") or shutil.which("wasm-ld")
    if found or not shutil.which("rustc"):
        return found
    asked = subprocess.run(["rustc", "--print", "sysroot"], capture_output=True, text=True)
    linkers = Path(asked.stdout.strip()).glob("lib/rustlib/*/bin/gcc-ld/wasm-ld")
    return str(next(linkers, "")) or None


def _run(command: list[str]) -> None:
    try:
        subprocess.run(command, check=True, capture_output=True, text=True)
    except FileNotFoundError as error:
        raise RuntimeError(f"{command[0]} was not found") from error
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f"{command[0]} failed:\n{error.stderr}") from error


def build_wasm(folder: Path, dtype: np.dtype = np.float32) -> Path:
    """Make the library of one precision in ``folder``. Raises ``RuntimeError`` if it cannot."""
    linker = find_linker()
    if linker is None:
        raise RuntimeError("no wasm-ld: install LLVM's or Rust, or name one in WASM_LD")
    real = "double" if np.dtype(dtype) == np.float64 else "float"
    target = folder / wasm_library_name(dtype)
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as scratch:
        compiled = str(Path(scratch) / "acfdtd.o")
        _run(["clang", *WASM_FLAGS, f"-DREAL={real}", "-c", str(SOURCE), "-o", compiled])
        _run([linker, *_LINK_FLAGS, compiled, "-o", str(target)])
    return target


if __name__ == "__main__":
    for precision in (np.float32, np.float64):
        print(build_wasm(Path(sys.argv[1]), precision))
