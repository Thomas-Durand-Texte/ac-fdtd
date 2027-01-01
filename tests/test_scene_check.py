"""The check of a scene: what it refuses, what it warns of, and whether its estimate is true."""

import copy
import dataclasses
import json
import math
import time
import tracemalloc
from importlib import metadata

import numpy as np
import pytest

from ac_fdtd import c_backend
from ac_fdtd.air import AirAbsorption
from ac_fdtd.boundaries import FACES
from ac_fdtd.c_backend import CAcousticFDTD, CScalarFDTD
from ac_fdtd.cpml import AbsorbingBoundary
from ac_fdtd.geometry import Baffle, SolidBox, build_geometry, build_size
from ac_fdtd.membrane import MassSpringDamper
from ac_fdtd.scalar import ScalarFDTD
from ac_fdtd.scene import (
    Backend,
    CheckStatus,
    Code,
    Dtype,
    MachineLimits,
    MachineState,
    ReserveMode,
    SceneError,
    Scheme,
    check,
    checks,
    cost,
    drivers,
    example_scene,
    installed_drivers,
    load_limits,
    load_scene,
    machine,
    read_machine,
    signals,
)
from ac_fdtd.scene.machine import GB
from ac_fdtd.scene.running import make_solver
from ac_fdtd.scheme import AcousticFDTD
from ac_fdtd.sources import gaussian_pulse

LIMITS = MachineLimits()
MACHINE = MachineState(total=64 * GB, available=50 * GB)

ROOM = {
    "schema": "ac-fdtd-scene/1",
    "domain": {"size_m": [1, 1, 1], "boundary": "room", "wall_absorption": 0.1},
    "grid": {"f_max_hz": 800, "dx_m": 0.05},
    "run": {"duration_s": 0.01},
}


def _with(base: dict, **changes) -> dict:
    """``a__0__b=value`` changes ``base["a"][0]["b"]``; ``...`` removes it."""
    scene = copy.deepcopy(base)
    for path, value in changes.items():
        *parents, last = [int(key) if key.isdigit() else key for key in path.split("__")]
        node = scene
        for key in parents:
            node = node[key]
        if value is ...:
            del node[last]
        else:
            node[last] = value
    return scene


def _check(scene, limits=LIMITS, state=MACHINE, **options):
    report = check(scene, limits, state, **options)
    assert report.ok == (not report.errors)
    assert all(f.code.value.startswith("E") and f.hint for f in report.errors)
    assert all(f.code.value.startswith("W") and f.hint for f in report.warnings)
    json.dumps(report.to_dict(), allow_nan=False)  # for --json and MCP
    return report


def _error(scene, *args, **options):
    report = _check(scene, *args, **options)
    (error,) = report.errors
    return report, error


# -- a good scene ----------------------------------------------------------------------------------


def test_the_example_passes_and_says_what_it_will_cost():
    report = _check(example_scene())
    assert report.ok and report.warnings == ()
    estimate = report.estimate
    assert estimate.dx == pytest.approx(0.02) and estimate.shape == (70, 60, 50)
    assert estimate.cells == 70 * 60 * 50 and estimate.time_calibrated is False
    # The very numbers of a solver on that grid.
    grid = build_geometry((1.0, 0.8, 0.8), 0.02).grid
    solver = ScalarFDTD(grid, load_scene(example_scene()).medium)
    assert estimate.dt == solver.dt and estimate.steps == math.ceil(0.02 / solver.dt)
    assert report.limits == {"max_memory_gb": 4.0, "max_wall_time_s": 600.0}
    assert report.scene_hash == load_scene(example_scene()).scene_hash


def test_a_loaded_scene_and_its_text_give_the_same_report():
    scene = example_scene()
    assert _check(load_scene(scene)) == _check(scene) == _check(json.dumps(scene))


def test_an_invalid_scene_is_a_report_with_its_places():
    report, error = _error(_with(example_scene(), speakers__0__membrane__face="x+"))
    assert report.status is CheckStatus.INVALID and report.estimate is None
    assert (error.code, error.path) == (Code.SCENE, "speakers[0].membrane.face")


# -- the memory: how it is estimated ---------------------------------------------------------------

SOLIDS = {
    "id": "block", "type": "solid_box", "min_m": [0.2, 0.2, 0.2], "max_m": [0.8, 0.8, 0.8],
}  # fmt: skip
OPEN = {"size_m": [1, 1, 1], "cpml_cells": 10}
KINDS = {
    "room": ROOM,
    "solids": _with(ROOM, objects=[SOLIDS]),
    "absorbing solids": _with(ROOM, objects=[{**SOLIDS, "absorption": 0.2}]),
    "open": _with(ROOM, domain=OPEN),
    "open with a floor": _with(
        ROOM, domain={**OPEN, "open_faces": ["-x", "+x", "+z"], "wall_absorption": 0.1}
    ),
    "all": _with(example_scene(), domain__size_m=[1, 1, 1], objects__0__absorption=0.1),
    "air": _with(ROOM, medium={"air_absorption": True}, objects=[SOLIDS]),
}
SOLVERS = {
    (Scheme.PRESSURE_ONLY, Backend.NUMPY): ScalarFDTD,
    (Scheme.PRESSURE_ONLY, Backend.C): CScalarFDTD,
    (Scheme.PRESSURE_VELOCITY, Backend.NUMPY): AcousticFDTD,
    (Scheme.PRESSURE_VELOCITY, Backend.C): CAcousticFDTD,
}


def _peak_of_a_run(scene, dx: float, solver_class) -> int:
    """Bytes at the peak, all arrays counted: NumPy reports its own to tracemalloc."""
    c_backend.build(np.float64), c_backend.build(np.float32)
    tracemalloc.start()
    try:
        built = build_geometry(
            scene.domain.size_m,
            dx,
            [item.shape for item in scene.objects],
            [speaker.membrane for speaker in scene.speakers],
            scene.domain.cpml_cells,
            cost.absorbing_sides(scene),
            {item.shape.id: item.absorption for item in scene.objects},
        )
        options = {"walls": scene.domain.walls, "dtype": np.dtype(scene.dtype.value)}
        if scene.objects:
            options["rigid_cells"] = built.rigid_cells
        if built.obstacle_admittance is not None:
            options["obstacle_admittance"] = built.obstacle_admittance
        if built.absorbing:
            options["absorbing_boundary"] = AbsorbingBoundary.open_field(
                built.cpml_cells, faces=built.absorbing
            )
        if scene.air_absorption:
            options["air_absorption"] = AirAbsorption()
        solver = solver_class(built.grid, scene.medium, **options)
        solver.run(3)
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


@pytest.mark.parametrize("dtype", Dtype)
@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("kind", KINDS)
def test_the_estimate_is_above_a_real_run_and_not_far(kind, solver, dtype):
    scheme, backend = solver
    given = _with(KINDS[kind], scheme=scheme.value, backend=backend.value)
    given["grid"] = {"f_max_hz": 1000, "dx_m": 0.02}
    given["run"] = {"duration_s": 1e-4, "dtype": dtype.value}
    scene = load_scene(given)
    if not _supported(given):
        pytest.skip("this solver cannot run it, and the check says so")
    plan = cost.plan_run(scene, 0.02, backend)
    # The arrays only: the margins would hide an error.
    ratio = cost.arrays_bytes(scene, plan) / _peak_of_a_run(scene, 0.02, SOLVERS[solver])
    # The surfaces weigh much in 50 cells across; the margin on them vanishes on a large grid.
    assert 1.0 <= ratio < 1.5, ratio


def _supported(scene) -> bool:
    return all(error.code is not Code.UNSUPPORTED for error in _check(scene).errors)


def test_the_size_of_a_build_covers_the_worst_objects():
    """Many large objects: the masks kept for each of them are more than the grid itself."""
    objects = [Baffle(f"b{i}", 0, (0.1 * i, 0.1 * i + 0.1)) for i in range(5)]
    objects += [SolidBox(f"s{i}", (0, 0, 0), (1, 1, 1)) for i in range(20)]
    grid, needed = build_size((1, 1, 1), 0.02, objects, cpml_cells=4)
    tracemalloc.start()
    built = build_geometry((1, 1, 1), 0.02, objects, cpml_cells=4)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert built.grid == grid and 0.5 * needed < peak <= needed


# -- the memory: what is allowed -------------------------------------------------------------------


def test_a_huge_scene_is_refused_at_once_with_nothing_allocated():
    tiny_walls = [
        {**SOLIDS, "id": f"b{i}", "type": "box", "wall_m": 0.01 + i * 1e-7} for i in range(3)
    ]
    scenes = [
        _with(ROOM, grid={"f_max_hz": 1e5}),  # 1.3e10 cells
        _with(ROOM, domain__size_m=[1e12, 1e-12, 1]),
        _with(ROOM, grid={"f_max_hz": 1e12}, objects=tiny_walls),
        _with(ROOM, grid={"f_max_hz": 1, "dx_m": 1e-12}),
        _with(ROOM, run__duration_s=1e12, mics=[{"id": "m", "position_m": [0, 0, 0]}]),
    ]
    c_backend.is_available()  # the first call may compile
    for scene in scenes:
        tracemalloc.start()
        start = time.perf_counter()
        report, error = _error(scene)
        elapsed, peak = time.perf_counter() - start, tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        assert report.status is CheckStatus.REFUSED and error.code is Code.MEMORY
        assert elapsed < 0.05 and peak < 2**20


def _large(needed_gb: float) -> dict:
    """A room of about that size in memory, a little more: two arrays in fp64, in C."""
    side = round((needed_gb * GB / 18) ** (1 / 3))
    return _with(ROOM, domain__size_m=[side] * 3, grid={"f_max_hz": 10, "dx_m": 1.0}, backend="c")


def test_the_caps():
    """On 64 GB: 38.4 by the fraction, and 64 - 8 - 26 = 30 without the reserve."""

    def caps(limits=LIMITS, state=MACHINE, **scene_limits):
        scene = load_scene(_with(ROOM, limits=scene_limits))
        return pytest.approx([c / GB for c in checks.memory_caps(scene, limits, state)])

    assert [38.4, 30.0] == caps()
    assert [38.4 - 5, 30.0 - 5] == caps(state=dataclasses.replace(MACHINE, in_flight=5 * GB))
    assert [20.0, 20.0] == caps(max_memory_gb=20)
    assert [38.4, 30.0] == caps(max_memory_gb=1000)  # a scene only lowers
    assert [25.0, 25.0] == caps(dataclasses.replace(LIMITS, max_memory_gb=25.0))
    assert [8.0, -18.0] == caps(state=MachineState(16 * GB, None))


def test_the_reserve_warns_or_refuses(monkeypatch):
    """Without building 33 GB of masks: the check stops being about memory after the caps."""
    built = build_geometry((1, 1, 1), 0.5)
    monkeypatch.setattr(checks, "build_geometry", lambda *args: built)
    assert _check(_large(20)).warnings == ()
    report = _check(_large(33))
    assert report.ok and [w.code for w in report.warnings] == [Code.RESERVE]
    forecast = report.memory_forecast
    assert 30.0 < forecast.run_gb < 38.4
    assert forecast.free_during_run_gb == pytest.approx(50 - forecast.run_gb)
    assert forecast.free_if_reserve_used_gb == pytest.approx(24 - forecast.run_gb)
    assert "free now 50.0 GB" in str(forecast) and "is used too: -1" in str(forecast)

    enforce = dataclasses.replace(LIMITS, reserve_mode=ReserveMode.ENFORCE)
    report, error = _error(_large(33), enforce)
    assert report.status is CheckStatus.REFUSED and error.code is Code.MEMORY
    assert "local AI model" in error.message
    assert _error(_large(45))[1].code is Code.MEMORY


def test_a_machine_short_of_memory_now():
    busy = MachineState(64 * GB, 6 * GB)
    assert [w.code for w in _check(ROOM, state=busy).warnings] == [Code.AVAILABLE]
    unknown = _check(ROOM, state=MachineState(64 * GB, None))
    assert unknown.ok and "unknown" in str(unknown.memory_forecast)


def test_a_long_run_only_warns():
    scene = _with(ROOM, run__duration_s=1.0, limits={"max_wall_time_s": 0.01})
    report = _check(scene)
    assert report.ok and [w.code for w in report.warnings] == [Code.TIME]


# -- the limits file and the machine ---------------------------------------------------------------


def test_the_limits_file(tmp_path):
    file = tmp_path / "limits.toml"
    assert load_limits(file) == MachineLimits()
    file.write_text('fraction = 0.5\nreserve_gb = 0\nreserve_mode = "enforce"\nmax_runs = 2\n')
    expected = MachineLimits(
        fraction=0.5, reserve_gb=0.0, reserve_mode=ReserveMode.ENFORCE, max_runs=2
    )
    assert load_limits(file) == expected
    for text, place in (
        ("fractoin = 0.5", 'did you mean "fraction"'),
        ("max_runs = 0", "limits.toml.max_runs"),
        ('reserve_mode = "no"', "not one of warn, enforce"),
        ("fraction = ", str(file)),
    ):
        file.write_text(text)
        with pytest.raises(SceneError, match=None) as caught:
            load_limits(file)
        assert place in str(caught.value)


def test_reading_the_memory_of_the_system():
    state = read_machine(in_flight=3)
    assert state.total > GB and state.in_flight == 3
    assert state.available is None or 0 < state.available <= state.total
    text = (
        "Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free:   100.\n"
        "Pages active:  900.\nPages inactive:  20.\nPages speculative:   3.\n"
    )
    assert machine.parse_vm_stat(text) == 123 * 16384
    assert machine.parse_vm_stat("something else") is None
    assert machine.parse_meminfo("MemTotal: 9 kB\nMemAvailable:   7 kB\n") == 7 * 1024


# -- what the solvers can do -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("changes", "path"),
    [
        ({"backend": "torch"}, "backend"),
        ({"scheme": "pressure-velocity", "domain": OPEN}, "domain.boundary"),
        (
            {"scheme": "pressure-velocity", "objects": [{**SOLIDS, "absorption": 0.1}]},
            "objects[0].absorption",
        ),
        (
            {
                "scheme": "pressure-velocity",
                "mics": [{"id": "m", "position_m": [0, 0, 0], "quantity": "velocity", "axis": "x"}],
            },
            "mics[0].quantity",
        ),
        ({"medium": {"air_absorption": True}, "backend": "c"}, "backend"),
        ({"medium": {"air_absorption": True}, "domain": OPEN}, "medium.air_absorption"),
    ],
)
def test_what_no_solver_does_is_refused(changes, path):
    report, error = _error(_with(ROOM, **changes))
    assert report.status is CheckStatus.INVALID
    assert (error.code, error.path) == (Code.UNSUPPORTED, path)


def test_the_backend_chosen(monkeypatch):
    air = {"medium": {"air_absorption": True}}
    assert _check(ROOM).estimate.backend is Backend.C
    assert _check(_with(ROOM, backend="numpy")).estimate.backend is Backend.NUMPY
    assert _check(_with(ROOM, **air)).estimate.backend is Backend.NUMPY
    in_c = _with(ROOM, scheme="pressure-velocity", **air)
    assert _check(in_c).estimate.backend is Backend.C
    monkeypatch.setattr(c_backend, "is_available", lambda: False)
    assert _check(ROOM).estimate.backend is Backend.NUMPY
    assert "no C compiler" in _error(_with(ROOM, backend="c"))[1].message


# -- the grid and the geometry ---------------------------------------------------------------------


def test_dx_suits_the_walls():
    box = {**SOLIDS, "type": "box", "wall_m": 0.03}
    baffle = {"id": "p", "type": "baffle", "axis": "x", "range_m": [0.0, 0.045]}
    for objects, dx in (([], 343.2 / 8000), ([box], 0.03), ([box, baffle], 0.015)):
        scene = load_scene(_with(ROOM, objects=objects, grid={"f_max_hz": 1000}))
        assert cost.choose_dx(scene) == pytest.approx(dx, rel=1e-3)
    report, error = _error(_with(ROOM, objects=[{**box, "wall_m": 0.001}], grid={"f_max_hz": 1000}))
    assert (error.code, error.path) == (Code.GRID, "grid") and "dx_m" in error.hint


def test_an_open_duct_narrower_than_its_layers():
    """The layers are outside the size asked, and only on the open sides: they always fit."""
    duct = {"size_m": [1, 0.2, 0.2], "open_faces": ["-x", "+x"], "wall_absorption": 0}
    report = _check(_with(ROOM, domain=duct))
    assert report.ok
    scene = load_scene(_with(ROOM, domain=duct))
    solver, built = make_solver(scene, report.estimate)
    assert built.grid.ny < 2 * built.cpml_cells
    solver.run(5)


def test_problems_of_the_geometry_have_their_place():
    scene = _with(example_scene(), objects__1__max_m=[2.0, 0.1, 0.1])
    _, error = _error(scene)
    assert (error.code, error.path) == (Code.GEOMETRY, "objects[1]")
    assert error.message.startswith("2 m along x is outside the domain")
    scene = _with(example_scene(), speakers__0__membrane__disc_radius_m=0.5)
    assert _error(scene)[1].path == "speakers[0].membrane"
    scene = _with(example_scene(), domain__size_m=[1.007, 0.8, 0.8])
    assert [w.path for w in _check(scene).warnings] == ["domain"]


def test_a_wall_between_two_centres_says_how_to_mend_it():
    box = {**SOLIDS, "type": "box", "wall_m": 0.02, "min_m": [0.21, 0.2, 0.2]}
    report = _check(_with(ROOM, objects=[box], grid={"f_max_hz": 1000, "dx_m": 0.02}))
    assert "a shift of half a cell" in report.errors[0].message


# -- sources, microphones, signals -----------------------------------------------------------------


def test_positions_in_a_solid_or_out_of_the_domain():
    scene = _with(example_scene(), mics__0__position_m=[0.21, 0.4, 0.4])
    _, error = _error(scene)
    assert (error.code, error.path) == (Code.POSITION, "mics[0].position_m")
    assert "solid cell" in error.message
    _, error = _error(_with(example_scene(), sources__0__position_m=[0, 0, 1]))
    assert error.path == "sources[0].position_m" and "outside the domain" in error.message


def test_warnings_about_physics():
    def codes(scene):
        return [(w.code, w.path) for w in _check(scene).warnings]

    silent = _with(ROOM, domain__wall_absorption=0)
    assert codes(silent) == [(Code.NO_LOSS, "domain.wall_absorption")]
    assert codes(_with(silent, objects=[{**SOLIDS, "absorption": 0.1}])) == []
    assert codes(_with(silent, medium={"air_absorption": True})) == []
    coarse = {"f_max_hz": 1000, "dx_m": 0.1}
    assert codes(_with(ROOM, grid=coarse)) == [(Code.RESOLUTION, "grid")]
    high = _with(example_scene(), sources__0__input__frequency_hz=3000)
    assert codes(high) == [(Code.RESOLUTION, "sources[0].input")]
    baffle = {"id": "p", "type": "baffle", "axis": "x", "range_m": [0.4, 0.44], "absorption": 0.1}
    scene = _with(ROOM, domain=OPEN, objects=[baffle], grid={"f_max_hz": 1000, "dx_m": 0.02})
    assert codes(scene) == [(Code.NO_EFFECT, "objects[0].absorption")]


def test_the_waveforms():
    instants = (np.arange(400) + 0.5) * 1e-4
    given = {"amplitude_m3_s": 2.0}
    source = {"id": "s", "position_m": [0, 0, 0], "input": given}

    def sampled(at=instants, **fields):
        scene = load_scene(_with(ROOM, sources=[{**source, "input": {**given, **fields}}]))
        return signals.sample_input(scene.sources[0].input, at)

    pulse = sampled(waveform="gaussian_pulse", f_max_hz=500)
    np.testing.assert_allclose(pulse, 2 * gaussian_pulse(400, 1e-4, 500.0), rtol=1e-12, atol=1e-30)
    sine = sampled(waveform="sine", frequency_hz=50)
    np.testing.assert_allclose(sine, 2 * np.sin(100 * np.pi * instants), atol=1e-12)
    # A line between samples, and nothing before or after.
    at = np.array([-0.5, 0.0, 0.5, 1.0, 1.75, 2.0, 2.1]) / 100
    ramp = sampled(at, waveform="samples", samples=[1, 3, -1], sample_rate_hz=100)
    np.testing.assert_allclose(ramp, [0, 2, 4, 6, 0, -2, 0], atol=1e-12)
    # The frequency of the sweep, from its zeros: it goes up as asked, then stops.
    fine = np.linspace(0, 0.3, 300_001)
    sweep = sampled(fine, waveform="log_sweep", f_start_hz=50, f_end_hz=800, duration_s=0.2)
    assert not sweep[fine > 0.2].any() and abs(sweep).max() == pytest.approx(2.0, rel=1e-4)
    zeros = fine[1:][np.diff(np.sign(sweep)) != 0]
    zeros = zeros[(zeros > 0) & (zeros < 0.2)]
    middle, frequency = 0.5 * (zeros[1:] + zeros[:-1]), 0.5 / np.diff(zeros)
    np.testing.assert_allclose(frequency, 50 * 16 ** (middle / 0.2), rtol=0.02)


def test_files_of_samples(tmp_path):
    signal = {"waveform": "samples", "amplitude_m3_s": 1, "sample_rate_hz": 100}
    source = {"id": "s", "position_m": [0, 0, 0], "input": signal}
    np.save(tmp_path / "good.npy", np.array([0.0, 1.0, 0.0], dtype=np.float32))
    (tmp_path / "good.txt").write_text("0\n1\n0\n")
    np.save(tmp_path / "bad.npy", np.array([0.0, np.nan]))
    np.save(tmp_path / "pickle.npy", np.array([{}], dtype=object), allow_pickle=True)
    (tmp_path / "bad.txt").write_text("hello")
    (tmp_path / "empty.npy").write_text("")
    scene = _with(ROOM, sources=[source])
    file = tmp_path / "scene.json"
    for name in ("good.npy", "good.txt", "bad.npy", "pickle.npy", "bad.txt", "empty.npy"):
        scene["sources"][0]["input"]["samples_file"] = name
        file.write_text(json.dumps(scene))
        report = _check(file, allow_files=True)
        assert report.ok == name.startswith("good"), name
        if not report.ok:
            assert report.errors[0].path == "sources[0].input.samples_file"


def _cut(duration, **fields):
    """The warning about a signal longer than the run, or None."""
    given = {"amplitude_m3_s": 1e-3, **fields}
    source = {"id": "s", "position_m": [0, 0, 0], "input": given}
    report = _check(_with(ROOM, sources=[source], run__duration_s=duration))
    assert report.ok
    found = [warning for warning in report.warnings if warning.code is Code.CUT]
    assert len(found) <= 1
    return found[0] if found else None


def test_a_signal_longer_than_the_run_is_a_warning():
    sweep = {"waveform": "log_sweep", "f_start_hz": 50, "f_end_hz": 200, "duration_s": 0.02}
    warning = _cut(0.015, **sweep)
    assert warning.path == "sources[0].input" and "0.02 s" in warning.message
    assert _cut(0.02, **sweep) is None and _cut(0.03, **sweep) is None
    # Samples end at the last that is not zero.
    samples = {"waveform": "samples", "sample_rate_hz": 1000, "samples": [0, 1] * 10 + [0] * 50}
    assert _cut(0.015, **samples) is not None and _cut(0.02, **samples) is None
    assert _cut(0.01, **samples | {"samples": [0] * 50}) is None
    # A pulse is over well after its centre, and a sine never.
    pulse = {"waveform": "gaussian_pulse", "f_max_hz": 200}
    centre = 4.0 * math.sqrt(math.log(100.0)) / (math.pi * 200)
    assert _cut(1.5 * centre, **pulse) is not None and _cut(1.7 * centre, **pulse) is None
    assert _cut(0.001, waveform="sine", frequency_hz=100) is None


def test_the_time_of_a_small_grid_is_that_of_its_steps():
    """Runs of 8,000 cells took 138 to 224 us a step, in C."""
    scene = load_scene(_with(ROOM, backend="numpy"))
    small = dataclasses.replace(cost.plan_run(scene, 0.05, Backend.C), steps=50_000)
    assert small.grid.n_cells < 50_000
    assert 5.0 < cost.run_time(scene, small) < 15.0


# -- drivers ---------------------------------------------------------------------------------------

DRIVEN = _with(
    example_scene(),
    speakers__0__drive={
        "kind": "driver",
        "driver": "ac-fdtd/mass-spring-damper",
        "params": {"mass_kg": 0.013, "stiffness_n_m": 1000, "resistance_n_s_m": 1},
    },
)


def test_the_built_in_driver():
    assert _check(DRIVEN).ok and "ac-fdtd/mass-spring-damper" in installed_drivers()
    params = "speakers__0__drive__params__"
    for change, path, message in (
        ({params + "mass_kg": ...}, ".mass_kg", "missing"),
        ({params + "mas": 1}, "", "unknown key"),
        ({params + "stiffness_n_m": 1e12}, "", "too long for this resonance"),
        ({params + "mass_kg": 1e-6, params + "stiffness_n_m": 0}, "", "the run may be unstable"),
    ):
        _, error = _error(_with(DRIVEN, **change))
        assert error.code is Code.DRIVER and error.path == "speakers[0].drive.params" + path
        assert message in error.message
    voltage = {"waveform": "sine", "amplitude_v": 1, "frequency_hz": 100}
    _, error = _error(_with(DRIVEN, speakers__0__drive__input=voltage))
    assert "takes no voltage" in error.message


def test_a_driver_that_is_not_installed():
    _, error = _error(_with(DRIVEN, speakers__0__drive__driver="os.system"))
    assert error.path == "speakers[0].drive.driver" and "not installed" in error.message
    assert "ac-fdtd/mass-spring-damper" in error.hint


def test_drivers_of_other_packages(monkeypatch):
    """Found through their entry points, given the voltage at 0, dt, 2 dt..., and never trusted."""
    seen = {}

    def good(params, dt, voltage):
        seen.update(params=dict(params), dt=dt, voltage=voltage)
        driver = MassSpringDamper(0.013, 1000.0, 1.0, dt)
        driver.area = params["Sd"]
        return driver

    def broken(params, dt, voltage):
        raise KeyError("Bl")

    def wrong_dt(params, dt, voltage):
        return MassSpringDamper(0.013, 1000.0, 1.0, 2 * dt)

    made = {"other/good": good, "other/broken": broken, "other/dt": wrong_dt}

    class Entry:
        def __init__(self, name):
            self.name = name

        def load(self):
            return made[self.name]

    def entry_points(group, name=None):
        assert group == "ac_fdtd.drivers"
        return [Entry(n) for n in made if name in (None, n)]

    monkeypatch.setattr(metadata, "entry_points", entry_points)
    assert set(made) < set(installed_drivers())
    drive = {
        "kind": "driver",
        "driver": "other/good",
        "params": {"Sd": 0.0133},
        "input": {"waveform": "sine", "amplitude_v": 2.83, "frequency_hz": 100},
    }
    report = _check(_with(DRIVEN, speakers__0__drive=drive))
    assert report.ok and report.warnings == ()
    assert seen["params"] == {"Sd": 0.0133} and seen["dt"] == report.estimate.dt
    t = np.arange(report.estimate.steps) * seen["dt"]
    np.testing.assert_allclose(seen["voltage"], 2.83 * np.sin(200 * np.pi * t), atol=1e-12)

    larger = {**drive, "params": {"Sd": 0.02}}
    (warning,) = _check(_with(DRIVEN, speakers__0__drive=larger)).warnings
    assert (warning.code, warning.path) == (Code.AREA, "speakers[0].membrane")
    _, error = _error(_with(DRIVEN, speakers__0__drive={**drive, "driver": "other/broken"}))
    assert error.message == "KeyError: 'Bl'"
    _, error = _error(_with(DRIVEN, speakers__0__drive={**drive, "driver": "other/dt"}))
    assert "was built for dt" in error.message
    assert drivers.find_driver("other/none") is None


def test_every_open_face_is_named_as_the_solvers_do():
    assert cost.absorbing_sides(load_scene(_with(ROOM, domain=OPEN))) == FACES
