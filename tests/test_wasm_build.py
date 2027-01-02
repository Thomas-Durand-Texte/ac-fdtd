"""The package in a browser: what it must not need there, and the kernels compiled for it.

What they compute there is checked by the web demo of the front end, with a Python for browsers.
"""

import shutil
import subprocess
import sys

import numpy as np
import pytest

from ac_fdtd import c_backend
from ac_fdtd.wasm_build import build_wasm, find_linker

EXPORTED = (b"acfdtd_run", b"acfdtd_scalar_run", b"acfdtd2d_run", b"acfdtd2d_scalar_run")


def test_the_package_needs_neither_scipy_nor_the_modules_a_browser_lacks():
    """``None`` in ``sys.modules`` makes an import fail."""
    code = (
        "import sys; sys.modules.update(dict.fromkeys(('scipy', 'matplotlib', 'resource')))\n"
        "import ac_fdtd, ac_fdtd.scene, ac_fdtd.metrics, ac_fdtd.geometry, ac_fdtd.c_backend"
    )
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60)


def test_a_browser_uses_the_library_made_beforehand(monkeypatch, tmp_path):
    source = tmp_path / "acfdtd.c"
    shutil.copy(c_backend.SOURCE, source)
    monkeypatch.setattr(c_backend, "SOURCE", source)
    monkeypatch.setattr(sys, "platform", "emscripten")
    with pytest.raises(RuntimeError, match="wasm_build"):
        c_backend.build(np.float32)
    made = tmp_path / c_backend.wasm_library_name(np.float32)
    made.touch()
    assert c_backend.build(np.float32) == made
    source.write_text(source.read_text() + "\n/* changed */\n")
    with pytest.raises(RuntimeError, match="wasm_build"):  # that library is of the old source
        c_backend.build(np.float32)


def _compiles_for_wasm() -> bool:
    if find_linker() is None or not shutil.which("clang"):
        return False
    targets = subprocess.run(["clang", "--print-targets"], capture_output=True, text=True).stdout
    return "wasm32" in targets


@pytest.mark.skipif(not _compiles_for_wasm(), reason="no clang and wasm-ld for WebAssembly")
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_the_kernels_compile_for_a_browser(tmp_path, dtype):
    made = build_wasm(tmp_path, dtype)
    content = made.read_bytes()
    assert content.startswith(b"\0asm")
    assert b"dylink.0" in content  # what makes it loadable next to another module
    assert all(name in content for name in EXPORTED)
    assert b"pthread" not in content
