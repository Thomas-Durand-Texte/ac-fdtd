"""The compiled library as a guest of its process: its threads, its file, and what it is given."""

import ctypes
import multiprocessing
import os
import subprocess
import sys
import threading

import numpy as np
import pytest

from ac_fdtd.grid import Grid
from ac_fdtd.grid2d import Grid2D

c_backend = pytest.importorskip("ac_fdtd.c_backend")

pytestmark = pytest.mark.skipif(not c_backend.is_available(), reason="no C compiler available")

DX = 0.03
SOLVERS = {
    "pv": lambda **k: c_backend.CAcousticFDTD(Grid(DX, 20, 21, 22), **k),
    "scalar": lambda **k: c_backend.CScalarFDTD(Grid(DX, 20, 21, 22), **k),
    "pv2d": lambda **k: c_backend.CAcousticFDTD2D(Grid2D(DX, 200, 210), **k),
    "scalar2d": lambda **k: c_backend.CScalarFDTD2D(Grid2D(DX, 200, 210), **k),
}


def _started(name, seed):
    solver = SOLVERS[name]()
    field = np.random.default_rng(seed).standard_normal(solver.p.shape)
    if hasattr(solver, "set_initial_pressure"):
        solver.set_initial_pressure(field)
    else:
        solver.p[:] = field
    return solver


def _in_threads(*jobs):
    """Run the jobs at the same time. Threads that hang are left behind, and fail the test."""
    threads = [threading.Thread(target=job, daemon=True) for job in jobs]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert not any(thread.is_alive() for thread in threads), "a run hangs"


@pytest.mark.parametrize("name", SOLVERS)
def test_two_solvers_run_at_the_same_time(name):
    alone = [_started(name, seed) for seed in (1, 2)]
    together = [_started(name, seed) for seed in (1, 2)]
    for solver in alone:
        solver.run(200)

    def in_pieces(solver):
        for _ in range(20):
            solver.run(10)

    _in_threads(*(lambda s=solver: in_pieces(s) for solver in together))
    for one, other in zip(alone, together, strict=True):
        np.testing.assert_array_equal(other.p, one.p)


def test_the_number_of_threads_changes_during_a_run():
    alone, watched = _started("scalar", 1), _started("scalar", 1)
    alone.run(400)

    def change():
        for count in (3, 5) * 10:
            assert watched.set_threads(count) == count
            assert watched.threads >= 1

    _in_threads(lambda: [watched.run(20) for _ in range(20)], change)
    watched.set_threads(0)
    np.testing.assert_array_equal(watched.p, alone.p)


def _run_in_child(solver, answer):
    solver.run(5)
    answer.put(solver.p.copy())


@pytest.mark.skipif("fork" not in multiprocessing.get_all_start_methods(), reason="no fork here")
@pytest.mark.filterwarnings("ignore:.*fork.*:DeprecationWarning")
def test_a_forked_child_runs_too():
    """It has the memory of its parent, where the threads seem to be there, and not the threads."""
    solver = _started("scalar", 1)
    solver.run(5)
    context = multiprocessing.get_context("fork")
    answer = context.Queue()
    child = context.Process(target=_run_in_child, args=(solver, answer), daemon=True)
    child.start()
    try:
        there = answer.get(timeout=20)
    finally:
        child.kill()
    solver.run(5)
    np.testing.assert_array_equal(there, solver.p)


@pytest.mark.parametrize("name", SOLVERS)
@pytest.mark.parametrize("dtype", [np.float16, np.int32, np.dtype(np.float64).newbyteorder()])
def test_other_types_are_refused(name, dtype):
    with pytest.raises(ValueError, match="take float32 or float64"):
        SOLVERS[name](dtype=dtype)


@pytest.mark.parametrize("name", ["pv", "pv2d"])
def test_a_field_replaced_by_one_that_does_not_fit_is_refused(name):
    solver = SOLVERS[name]()
    good = solver.p
    for bad in (good.astype(np.float32), np.asfortranarray(good), good[1:], good.tolist()):
        solver.p = bad
        with pytest.raises(ValueError, match="p must stay"):
            solver.run(1)
    solver.p = np.ones(good.shape)
    solver.velocity[1] = solver.velocity[1][:-1]
    with pytest.raises(ValueError, match=r"velocity\[1\] must stay"):
        solver.run(1)


@pytest.mark.parametrize("name", SOLVERS)
def test_a_signal_is_copied_and_has_one_dimension(name):
    pair = [SOLVERS[name](), SOLVERS[name]()]
    point = (0.3,) * pair[0].p.ndim
    signal = np.ones(4)
    for solver in pair:
        solver.add_volume_source(point, signal)
    signal[:] = 0.0
    pair[0].run(6)
    assert np.abs(pair[0].p).max() > 0.0
    for shape in ((4, 1), (1, 4), ()):
        with pytest.raises(ValueError, match="one dimension"):
            pair[1].add_volume_source(point, np.ones(shape))


@pytest.mark.parametrize("name", ["pv2d", "scalar2d"])
def test_a_start_is_a_whole_number(name):
    with pytest.raises(TypeError):
        SOLVERS[name]().add_prescribed_source((0.3, 0.3), np.ones(4), start=1.5)


@pytest.fixture
def elsewhere(tmp_path, monkeypatch):
    """A copy of the source in a folder of its own, a cache of its own, nothing loaded yet."""
    package = tmp_path / "c"
    package.mkdir()
    source = package / "acfdtd.c"
    source.write_bytes(c_backend._SOURCE.read_bytes())
    monkeypatch.setattr(c_backend, "_SOURCE", source)
    monkeypatch.setattr(c_backend, "_CACHE", tmp_path / "cache")
    monkeypatch.setattr(c_backend, "_libraries", {})
    return package


def test_a_damaged_library_is_made_again(elsewhere):
    c_backend.build().write_bytes(b"")
    assert c_backend.is_available()


def test_a_new_source_with_an_old_date_is_compiled(elsewhere):
    old = c_backend.build()
    source = elsewhere / "acfdtd.c"
    source.write_text(source.read_text() + "\nint acfdtd_new(void) { return 7; }\n")
    os.utime(source, (1, 1))
    new = c_backend.build()
    assert ctypes.CDLL(str(new)).acfdtd_new() == 7
    assert not old.exists() and [path for path in elsewhere.glob("*") if path != source] == [new]


def test_a_read_only_install_builds_in_the_cache(elsewhere, tmp_path):
    elsewhere.chmod(0o555)
    try:
        if os.access(elsewhere, os.W_OK):
            pytest.skip("this user writes anywhere")
        assert c_backend.build().parent == tmp_path / "cache"
        assert c_backend.is_available()
    finally:
        elsewhere.chmod(0o755)


def test_the_message_of_the_compiler_is_shown(elsewhere):
    (elsewhere / "acfdtd.c").write_text("this is not C\n")
    with pytest.raises(RuntimeError, match="error"):
        c_backend.build()
    assert not c_backend.is_available()
    assert [path.name for path in elsewhere.glob("*")] == ["acfdtd.c"]


def test_processes_that_build_at_the_same_time(elsewhere):
    code = (
        "import pathlib, sys; from ac_fdtd import c_backend as c\n"
        "c._SOURCE = pathlib.Path(sys.argv[1]); print(c.build_report()['threads'])"
    )
    command = [sys.executable, "-c", code, str(elsewhere / "acfdtd.c")]
    running = [subprocess.Popen(command, stdout=subprocess.PIPE) for _ in range(6)]
    assert all(int(process.communicate(timeout=60)[0]) >= 1 for process in running)
