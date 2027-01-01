"""The run of a scene: the same numbers as the solver by hand, and every way it can end."""

import hashlib
import json
import os
import signal
import subprocess
import sys
import textwrap
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from ac_fdtd import c_backend
from ac_fdtd.geometry import Membrane, SolidBox, build_geometry
from ac_fdtd.membrane import MassSpringDamper
from ac_fdtd.scalar import ScalarFDTD
from ac_fdtd.scene import (
    CheckStatus,
    Code,
    MachineLimits,
    MachineState,
    Quantity,
    RunRefused,
    RunState,
    drivers,
    load_results,
    load_scene,
    machine,
    read_status,
    registry,
    run,
    running,
    signals,
)
from ac_fdtd.scene.machine import GB

LIMITS = MachineLimits()
needs_c = pytest.mark.skipif(not c_backend.is_available(), reason="no C compiler")

PULSE = {"waveform": "gaussian_pulse", "f_max_hz": 800}
SCENE = {
    "schema": "ac-fdtd-scene/1",
    "name": "small",
    "domain": {"size_m": [1, 0.9, 0.8], "boundary": "room", "wall_absorption": 0.1},
    "grid": {"f_max_hz": 800, "dx_m": 0.05},
    "backend": "numpy",
    "run": {"duration_s": 0.01},
    "objects": [
        {"id": "box", "type": "solid_box", "min_m": [0.3, 0.3, 0.3], "max_m": [0.6, 0.6, 0.6]}
    ],
    "sources": [
        {"id": "s", "position_m": [0.125, 0.125, 0.125],
         "input": {**PULSE, "amplitude_m3_s": 1e-3}}
    ],
    "speakers": [
        {"id": "woofer",
         "membrane": {"host": "box", "face": "+x", "centre_m": [0.45, 0.45],
                      "rect_m": [0.2, 0.2]},
         "drive": {"kind": "driver", "driver": "ac-fdtd/mass-spring-damper",
                   "params": {"mass_kg": 0.02, "stiffness_n_m": 1000, "resistance_n_s_m": 1}}}
    ],
    "mics": [
        {"id": "flow", "position_m": [0.725, 0.425, 0.425], "quantity": "velocity", "axis": "x"},
        {"id": "near", "position_m": [0.725, 0.425, 0.425]},
        {"id": "far", "position_m": [0.925, 0.825, 0.725]},
    ],
}  # fmt: skip


@pytest.fixture(autouse=True)
def quiet_machine(tmp_path, monkeypatch):
    """A registry of its own, and a machine with memory to spare whatever else runs on it."""
    monkeypatch.setattr(registry, "RUNS_DIR", tmp_path / "active")
    monkeypatch.setattr(
        running, "read_machine", lambda in_flight=0: MachineState(64 * GB, 50 * GB, in_flight)
    )


def _run(tmp_path, scene=SCENE, limits=LIMITS, **options):
    return run(scene, tmp_path / "out", limits, **options)


def _refused(tmp_path, scene=SCENE, limits=LIMITS):
    with pytest.raises(RunRefused) as caught:
        _run(tmp_path, scene, limits)
    assert not (tmp_path / "out").exists(), "a refused run writes nothing"
    assert registry.active_runs() == ()
    return caught.value


# -- a run that ends -------------------------------------------------------------------------------


def _by_hand():
    """SCENE written with the solver's own functions."""
    box = SolidBox("box", (0.3, 0.3, 0.3), (0.6, 0.6, 0.6))
    cone = load_scene(SCENE).speakers[0].membrane
    assert isinstance(cone, Membrane)
    built = build_geometry((1, 0.9, 0.8), 0.05, [box], [cone])
    scene = load_scene(SCENE)
    solver = ScalarFDTD(
        built.grid, scene.medium, walls=scene.domain.walls, rigid_cells=built.rigid_cells
    )
    steps = int(np.ceil(0.01 / solver.dt))
    # The waveforms have their own tests in test_scene_check.py; the instants matter here.
    flow = signals.sample_input(scene.sources[0].input, (np.arange(steps) + 0.5) * solver.dt)
    solver.add_volume_source((0.125, 0.125, 0.125), flow / 0.05**3)
    solver.add_velocity_receiver((0.725, 0.425, 0.425), 0)
    solver.add_pressure_receiver((0.725, 0.425, 0.425))
    solver.add_pressure_receiver((0.925, 0.825, 0.725))
    solver.add_membrane(built.membranes["woofer"], MassSpringDamper(0.02, 1000, 1, solver.dt))
    solver.run(steps)
    return solver, steps


@pytest.mark.parametrize("backend", ["numpy", pytest.param("c", marks=needs_c)])
def test_the_results_are_those_of_the_solver_by_hand(tmp_path, backend):
    solver, steps = _by_hand()
    lines = []
    result = _run(tmp_path, {**SCENE, "backend": backend}, echo=lines.append)
    assert result.status.state is RunState.DONE and result.status.step == steps
    got = load_results(result.run_dir)

    # Bit for bit, whatever the chunks: they depend on the clock.
    pressures, record = solver.recorded_pressure, solver.recorded_membrane(0)
    same = np.testing.assert_array_equal
    same(got.mics["near"].values, pressures[0])
    same(got.mics["far"].values, pressures[1])
    same(got.mics["flow"].values, solver.recorded_velocity[0])
    same(got.membranes["woofer"].velocity, record.velocity)
    same(got.membranes["woofer"].force, record.force)
    assert np.abs(record.velocity).max() > 0
    assert np.abs(pressures).max(axis=1).min() > 0

    n, dt = np.arange(steps), solver.dt
    assert got.mics["flow"].quantity is Quantity.VELOCITY
    np.testing.assert_allclose(got.mics["near"].t, (n + 1) * dt)
    np.testing.assert_allclose(got.mics["flow"].t, (n - 0.5) * dt, atol=1e-18)
    np.testing.assert_allclose(got.membranes["woofer"].t_velocity, (n + 0.5) * dt)
    np.testing.assert_allclose(got.membranes["woofer"].t_force, n * dt)

    files = {path.name for path in result.run_dir.iterdir()}
    assert files == {
        "scene.json", "check.json", "status.json", "meta.json", "mics.npz", "membranes.npz",
        "log.txt",
    }  # fmt: skip
    assert load_scene(result.run_dir / "scene.json").scene_hash == load_scene(SCENE | {
        "backend": backend}).scene_hash  # fmt: skip
    assert got.meta["backend"] == backend and got.meta["steps_done"] == steps
    assert lines[0].startswith("memory: ") and lines[-1].startswith("done")
    assert registry.active_runs() == ()


def test_the_summary(tmp_path):
    results = load_results(_run(tmp_path).run_dir)
    summary = results.summary()
    json.dumps(summary, allow_nan=False)
    near = results.mics["near"]
    peak = np.abs(near.values).max()
    assert summary["mics"]["near"]["peak"] == peak
    assert summary["mics"]["near"]["peak_spl_db"] == pytest.approx(20 * np.log10(peak / 20e-6))
    # The far microphone hears it later.
    assert 0 < summary["mics"]["near"]["arrival_s"] < summary["mics"]["far"]["arrival_s"]
    woofer = results.membranes["woofer"]
    assert summary["speakers"]["woofer"]["peak_excursion_m"] == np.abs(woofer.excursion).max() > 0


def test_a_silent_scene_has_a_summary_too(tmp_path):
    silent = {**SCENE, "sources": [], "speakers": []}
    summary = load_results(_run(tmp_path, silent).run_dir).summary()
    json.dumps(summary, allow_nan=False)
    assert summary["mics"]["near"]["arrival_s"] is None is summary["mics"]["near"]["peak_spl_db"]


def _with_files(tmp_path):
    """Two files of one name, one of them played twice."""
    for folder, value in (("a", 1.0), ("b", 2.0)):
        (tmp_path / folder).mkdir()
        np.save(tmp_path / folder / "clap.npy", value * np.hanning(20))

    def source(name, file):
        signal = {"waveform": "samples", "amplitude_m3_s": 1e-3, "sample_rate_hz": 4000}
        place = [0.125, 0.125, 0.125]
        return {"id": name, "position_m": place, "input": {**signal, "samples_file": file}}

    sources = [source("one", "a/clap.npy"), source("two", "b/clap.npy"), source("3", "a/clap.npy")]
    speaker = json.loads(json.dumps(SCENE["speakers"][0]))
    speaker["drive"] = {"kind": "velocity", "input": {
        "waveform": "samples", "amplitude_m_s": 1, "sample_rate_hz": 4000,
        "samples_file": str(tmp_path / "b" / "clap.npy")}}  # fmt: skip
    path = tmp_path / "scene.json"
    path.write_text(json.dumps({**SCENE, "sources": sources, "speakers": [speaker]}))
    return path


def test_the_files_of_samples_are_kept_and_the_folder_runs_again(tmp_path, monkeypatch):
    scene = _with_files(tmp_path)
    make = running.make_solver

    def overwrite_first(*arguments):  # someone exports another signal at the worst moment
        np.save(tmp_path / "a" / "clap.npy", np.zeros(20))
        return make(*arguments)

    monkeypatch.setattr(running, "make_solver", overwrite_first)
    first = _run(tmp_path, scene, allow_files=True)
    assert first.status.state is RunState.DONE
    results = load_results(first.run_dir)
    kept = results.meta["samples_sha256"]
    assert list(kept) == ["samples/1-clap.npy", "samples/2-clap.npy"]
    for name, value in kept.items():
        assert hashlib.sha256((first.run_dir / name).read_bytes()).hexdigest() == value
    np.testing.assert_array_equal(np.load(first.run_dir / "samples/1-clap.npy"), np.hanning(20))

    for folder in "ab":
        (tmp_path / folder / "clap.npy").unlink()
    again = load_results(_run(tmp_path, first.run_dir / "scene.json", allow_files=True).run_dir)
    for name, mic in results.mics.items():
        assert mic.values.any()
        np.testing.assert_array_equal(again.mics[name].values, mic.values)


def test_a_file_that_goes_away_is_a_failed_run(tmp_path, monkeypatch):
    scene = _with_files(tmp_path)
    keep = running._keep_samples

    def too_late(*arguments):
        (tmp_path / "b" / "clap.npy").unlink()
        return keep(*arguments)

    monkeypatch.setattr(running, "_keep_samples", too_late)
    result = _run(tmp_path, scene, allow_files=True)
    assert result.status.state is RunState.FAILED and "clap.npy" in result.status.message


def test_microphones_named_as_files(tmp_path):
    near, far = SCENE["mics"][1:]
    mics = [{**near, "id": "a"}, {**far, "id": "a.npy"}]
    got = load_results(_run(tmp_path, {**SCENE, "mics": mics}).run_dir)
    usual = load_results(_run(tmp_path).run_dir)
    assert list(got.mics) == ["a", "a.npy"]
    np.testing.assert_array_equal(got.mics["a"].values, usual.mics["near"].values)
    np.testing.assert_array_equal(got.mics["a.npy"].values, usual.mics["far"].values)


def test_the_same_scene_twice_has_two_folders(tmp_path):
    assert _run(tmp_path).run_dir != _run(tmp_path).run_dir


# -- a run that does not start ---------------------------------------------------------------------


def test_it_checks_again(tmp_path):
    error = _refused(tmp_path, {**SCENE, "speed": 1})
    assert error.errors[0].code is Code.SCENE and error.report.status is CheckStatus.INVALID
    error = _refused(tmp_path, limits=MachineLimits(max_memory_gb=0.01))
    assert error.report.status is CheckStatus.REFUSED


def test_the_memory_free_now_may_be_too_small(tmp_path, monkeypatch):
    # 8 GB are kept for the system: 8.1 free leave less than this scene's 0.17.
    monkeypatch.setattr(running, "read_machine", lambda _: MachineState(64 * GB, int(8.1 * GB)))
    assert _refused(tmp_path).errors[0].code is Code.NO_ROOM


def test_the_memory_promised_to_the_other_runs_counts(tmp_path, monkeypatch):
    seen = []

    def state(in_flight):
        seen.append(in_flight)
        return MachineState(64 * GB, 50 * GB, in_flight)

    monkeypatch.setattr(running, "read_machine", state)
    limits = MachineLimits(max_runs=2)
    with registry.claim(2) as (place, others):
        assert others == ()
        place.write(38 * GB, "/another")
        assert registry.active_runs() == (registry.ActiveRun(os.getpid(), 38 * GB, "/another"),)
        assert _run(tmp_path, limits=limits).status.state is RunState.DONE
        place.write(39 * GB, "/another")  # over the 38.4 of the machine
        with pytest.raises(RunRefused) as caught:
            _run(tmp_path, limits=limits)
        assert caught.value.report.status is CheckStatus.REFUSED
        with pytest.raises(RunRefused) as caught:
            _run(tmp_path, limits=MachineLimits(max_runs=1))
        assert caught.value.errors[0].code is Code.BUSY and "/another" in str(caught.value)
    assert seen == [38 * GB, 39 * GB]


def test_a_dead_run_leaves_its_place(tmp_path):
    """Killed with no chance to clean up: its lock is gone, its file is not."""
    code = f"""
        import os, pathlib
        from ac_fdtd.scene import registry
        registry.RUNS_DIR = pathlib.Path({str(registry.RUNS_DIR)!r})
        with registry.claim(1) as (place, _):
            place.write(1, "dead")
            os._exit(1)
    """
    subprocess.run([sys.executable, "-c", textwrap.dedent(code)], timeout=60)
    assert len(list(registry.RUNS_DIR.glob("*.json"))) == 1
    assert registry.active_runs() == ()
    assert list(registry.RUNS_DIR.glob("*.json")) == []


# -- a run that is stopped -------------------------------------------------------------------------


def _stopped(result, state, monkeypatch):
    """The results are those of a complete run, up to the step where it stopped."""
    assert read_status(result.run_dir) == result.status
    assert registry.active_runs() == ()
    results = load_results(result.run_dir)
    # The solver by hand below must not be stopped too. From here on the list of active runs is the
    # user's own again, so nothing may read it.
    monkeypatch.undo()
    assert result.status.state is state
    step = result.status.step
    assert 0 < step < result.status.steps
    solver, _ = _by_hand()
    near = results.mics["near"]
    assert near.values.size == near.t.size == step
    np.testing.assert_array_equal(near.values, solver.recorded_pressure[0, :step])
    assert results.membranes["woofer"].velocity.size == step
    json.dumps(results.summary(), allow_nan=False)


def _after(monkeypatch, steps, action):
    """Do something once the solver has made that many steps."""
    advance = ScalarFDTD.run

    def spy(self, count):
        advance(self, count)
        if self.step_index >= steps:
            action()

    monkeypatch.setattr(ScalarFDTD, "run", spy)


def test_cancelled_from_a_thread(tmp_path, monkeypatch):
    cancel = threading.Event()
    _after(monkeypatch, 5, cancel.set)
    _stopped(_run(tmp_path, cancel=cancel), RunState.CANCELLED, monkeypatch)


@pytest.mark.parametrize("number", [signal.SIGINT, signal.SIGTERM])
def test_cancelled_by_a_signal(tmp_path, monkeypatch, number):
    before = signal.getsignal(number)
    _after(monkeypatch, 5, lambda: signal.raise_signal(number))
    _stopped(_run(tmp_path), RunState.CANCELLED, monkeypatch)
    assert signal.getsignal(number) is before


def test_a_run_in_another_thread_leaves_the_signals_alone(tmp_path):
    results = []
    thread = threading.Thread(target=lambda: results.append(_run(tmp_path)))
    thread.start()
    thread.join()
    assert results[0].status.state is RunState.DONE


def test_too_much_memory(tmp_path, monkeypatch):
    """The limit is on what the run adds to the process."""
    memory = [10 * GB]
    monkeypatch.setattr(running, "process_bytes", lambda: memory[0])
    needed = _run(tmp_path).status  # 10 GB held before do not count
    assert needed.state is RunState.DONE

    def grow():
        memory[0] = 11 * GB

    _after(monkeypatch, 5, grow)
    result = _run(tmp_path)
    _stopped(result, RunState.KILLED_MEMORY, monkeypatch)
    assert "11.00 GB" in result.status.message


def test_too_long(tmp_path, monkeypatch):
    now = [0.0]
    monkeypatch.setattr(running, "time", SimpleNamespace(monotonic=lambda: now[0]))

    def wait():
        now[0] += 400.0

    _after(monkeypatch, 5, wait)
    # The first step after the 5th brings 400 s, the next one 800, over the 600 allowed.
    _stopped(
        _run(tmp_path, limits=MachineLimits(max_wall_time_s=600)), RunState.KILLED_TIME, monkeypatch
    )


class Broken:
    moving_mass = 1.0

    def __init__(self, value):
        self.value, self.calls = value, 0

    def step(self, force):
        self.calls += 1
        if self.calls > 5:
            if self.value is None:
                raise RuntimeError("the coil burnt")
            return self.value
        return 0.0

    def record(self):
        return {"x": 0.0}


def _broken(monkeypatch, value):
    monkeypatch.setattr(drivers, "find_driver", lambda name: lambda *_: Broken(value))
    monkeypatch.setattr("ac_fdtd.scene.checks.find_driver", lambda name: lambda *_: Broken(value))


def test_a_driver_that_fails_on_the_way(tmp_path, monkeypatch):
    _broken(monkeypatch, None)
    result = _run(tmp_path)
    assert result.status.state is RunState.FAILED and "the coil burnt" in result.status.message
    assert "Traceback" in (result.run_dir / "log.txt").read_text()
    results = load_results(result.run_dir)
    assert result.status.step == results.mics["near"].values.size == 5
    assert results.membranes["woofer"].velocity.size == 5


def test_an_unstable_run_is_not_done(tmp_path, monkeypatch):
    _broken(monkeypatch, 1e308)
    with np.errstate(all="ignore"):
        result = _run(tmp_path)
        summary = load_results(result.run_dir).summary()
    assert result.status.state is RunState.FAILED
    json.dumps(summary, allow_nan=False)
    assert "unstable" in summary["message"]
    near = summary["mics"]["near"]
    assert near["peak"] is near["rms"] is near["arrival_s"] is near["peak_spl_db"] is None


# -- followed from outside -------------------------------------------------------------------------


def test_the_status_while_it_runs_and_once_its_process_died(tmp_path, monkeypatch):
    now, seen = [0.0], []
    monkeypatch.setattr(running, "time", SimpleNamespace(monotonic=lambda: now[0]))

    def look():
        now[0] += 2.0
        (folder,) = (tmp_path / "out" / "small").iterdir()
        seen.append((read_status(folder), folder))

    _after(monkeypatch, 1, look)
    _run(tmp_path)
    assert all(status.state is RunState.RUNNING for status, _ in seen)
    assert [status.step for status, _ in seen] == list(range(len(seen)))
    assert seen[3][0].eta_s == pytest.approx(2.0 * (seen[3][0].steps - 3))

    # The same file, with nobody behind it.
    status, folder = seen[3]
    running.write_status(folder, status)
    dead = read_status(folder)
    assert dead.state is RunState.FAILED and dead.eta_s is None and "ended" in dead.message


def test_the_memory_of_this_process():
    before = machine.process_bytes()
    block = np.ones(64 * 2**20 // 8)
    assert 50 * 2**20 < machine.process_bytes() - before < 100 * 2**20
    assert block.size
