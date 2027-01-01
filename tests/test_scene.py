"""Scene files: what they become, and every way they can be wrong."""

import copy
import json
import time
from pathlib import Path

import pytest

from ac_fdtd.boundaries import WallAdmittances, admittance_from_absorption
from ac_fdtd.geometry import (
    Baffle,
    Box,
    Cylinder,
    Disc,
    Membrane,
    Rect,
    Side,
    SolidBox,
    Sphere,
    build_geometry,
    lattice_dx,
)
from ac_fdtd.medium import AIR, Medium
from ac_fdtd.membrane import PrescribedVelocity
from ac_fdtd.scalar import ScalarFDTD
from ac_fdtd.scene import (
    ANNOTATED_EXAMPLE,
    Axis,
    Backend,
    Boundary,
    Domain,
    Drive,
    DriveKind,
    Dtype,
    GaussianPulse,
    GridSpec,
    Limits,
    LogSweep,
    Mic,
    Quantity,
    Samples,
    SceneError,
    SceneObject,
    Scheme,
    Sine,
    Source,
    Speaker,
    example_scene,
    load_scene,
)
from ac_fdtd.scene import schema as scene_module
from ac_fdtd.sources import gaussian_pulse

MINIMAL = {
    "schema": "ac-fdtd-scene/1",
    "domain": {"size_m": [1, 1, 1]},
    "grid": {"f_max_hz": 1000},
    "run": {"duration_s": 0.01},
}


def _with(path: str, value, base=None) -> dict:
    """The example, or ``base``, with one value changed; ``...`` removes it. ``a.0.b`` is a path."""
    scene = copy.deepcopy(base if base is not None else example_scene())
    *parents, last = [int(key) if key.isdigit() else key for key in path.split(".")]
    node = scene
    for key in parents:
        node = node[key]
    if value is ...:
        del node[last]
    else:
        node[last] = value
    return scene


def _issues(source, **options) -> list[str]:
    with pytest.raises(SceneError) as caught:
        load_scene(source, **options)
    assert all(issue.path and issue.message and issue.hint for issue in caught.value.issues)
    assert str(caught.value) == "\n".join(map(str, caught.value.issues))
    return [str(issue) for issue in caught.value.issues]


def _issue(source, **options) -> str:
    (issue,) = _issues(source, **options)
    return issue


# -- valid scenes ----------------------------------------------------------------------------------


def test_the_example_becomes_what_it_says():
    scene = load_scene(example_scene())
    assert scene.name == "closed-box-woofer"
    open_faces = tuple(side for side in Side if side is not Side.Z_MIN)
    floor = {Side.Z_MIN: 0.1}
    assert scene.domain == Domain((1.0, 0.8, 0.8), Boundary.OPEN, 10, open_faces, floor)
    assert scene.grid == GridSpec(2000.0, 8.0, None)
    assert scene.medium == Medium(343.0, 1.204) and scene.air_absorption is False
    assert (scene.scheme, scene.backend) == (Scheme.PRESSURE_ONLY, Backend.AUTO)
    assert (scene.dtype, scene.duration_s) == (Dtype.FLOAT64, 0.02)
    assert [item.absorption for item in scene.objects] == [0.05, 0.0, 0.0, 0.0, 0.0]
    assert tuple(item.shape for item in scene.objects) == (
        Box("cabinet", (0.2, 0.2, 0.2), (0.5, 0.6, 0.6), 0.02),
        SolidBox("block", (0.8, 0.0, 0.0), (0.9, 0.1, 0.1)),
        Cylinder("pillar", 2, (0.8, 0.7), 0.05, (0.0, 0.8)),
        Sphere("ball", (0.8, 0.4, 0.2), 0.05),
        Baffle("shelf", 2, (0.7, 0.72), ((0.0, 0.4), (0.0, 0.1))),
    )
    membrane = Membrane("woofer", "cabinet", Side.X_MAX, (0.4, 0.4), Disc(0.065))
    drive = Drive(DriveKind.VELOCITY, GaussianPulse(0.1, 1500.0))
    assert scene.speakers == (Speaker("woofer", membrane, drive),)
    assert scene.sources == (Source("clap", (0.7, 0.1, 0.4), Sine(1e-5, 500.0)),)
    assert scene.mics == (
        Mic("front", (0.9, 0.4, 0.4), Quantity.PRESSURE, None),
        Mic("flow", (0.7, 0.4, 0.4), Quantity.VELOCITY, Axis.X),
    )
    assert scene.limits == Limits(4.0, 600.0)


def test_the_example_can_be_built():
    """It is what an agent starts from, so it must be right beyond its form."""
    scene = load_scene(example_scene())
    built = _build(scene)
    assert built.report.warnings == ()
    for item in (*scene.sources, *scene.mics):
        built.to_grid(item.position_m)


def _build(scene):
    return build_geometry(
        scene.domain.size_m,
        lattice_dx(scene.grid.f_max_hz, [0.02], scene.medium.sound_speed),
        [item.shape for item in scene.objects],
        [speaker.membrane for speaker in scene.speakers],
        scene.domain.cpml_cells,
        tuple((side.axis, int(side.sign > 0)) for side in scene.domain.open_faces),
        {item.shape.id: item.absorption for item in scene.objects},
    )


def test_a_room_with_absorption_goes_silent_and_a_rigid_one_does_not():
    """From the scene to the solver: the box, its membrane and the walls, all in one room."""
    scene = _with("domain", {"size_m": [1, 0.8, 0.8], "boundary": "room", "wall_absorption": 0.3})
    scene["grid"] = {"f_max_hz": 800}
    scene["grid"]["points_per_wavelength"] = 8
    levels = []
    for change in ({}, {"walls": 0, "objects": 0.3}, {"walls": 0, "objects": 0}):
        for item in scene["objects"]:
            item["absorption"] = change.get("objects", 0)
        scene["domain"]["wall_absorption"] = change.get("walls", 0.3)
        read = load_scene(scene)
        built = _build(read)
        solver = ScalarFDTD(
            built.grid,
            read.medium,
            walls=read.domain.walls,
            rigid_cells=built.rigid_cells,
            obstacle_admittance=built.obstacle_admittance,
        )
        pulse = gaussian_pulse(40, solver.dt, 1500.0)
        solver.add_membrane(built.membranes["woofer"], PrescribedVelocity(pulse, solver.dt))
        solver.run(1500)
        air = solver.p[5:-5, 1:3, 1:-1]  # away from the box
        levels.append(float((air - air.mean()).std()))
    assert levels[0] < 1e-2 * levels[2] and levels[1] < 0.5 * levels[2]


def test_the_example_shows_every_key_and_every_choice(monkeypatch):
    """Whatever the reader asks for, in this file's scenes that use all of it, is in the text."""
    asked = set()
    take = scene_module._Reader.take
    monkeypatch.setattr(
        scene_module._Reader, "take", lambda s, key, *a: (asked.add(key), take(s, key, *a))[1]
    )
    for scene in (example_scene(), *ALTERNATIVES):
        load_scene(scene)
    assert len(asked) > 45
    assert [key for key in asked if f'"{key}"' not in ANNOTATED_EXAMPLE] == []
    for kind in ("Boundary", "Scheme", "Backend", "Dtype", "ObjectType", "DriveKind", "Waveform"):
        for member in getattr(scene_module, kind):
            assert member.value in ANNOTATED_EXAMPLE


def test_the_defaults():
    scene = load_scene(MINIMAL)
    assert scene.name == "scene" and scene.medium == AIR and scene.air_absorption is False
    assert scene.domain == Domain((1.0, 1.0, 1.0), Boundary.OPEN, 10, tuple(Side), {})
    assert scene.domain.walls.is_rigid
    assert scene.grid == GridSpec(1000.0, 8.0, None)
    assert (scene.scheme, scene.backend) == (Scheme.PRESSURE_ONLY, Backend.AUTO)
    assert scene.dtype is Dtype.FLOAT64 and scene.limits == Limits(None, None)
    assert scene.objects == scene.speakers == scene.sources == scene.mics == ()


TUBE = {
    "id": "tube", "type": "cylinder", "axis": "x", "range_m": [0, 1], "centre_m": [0.5, 0.5],
    "radius_m": 0.2, "wall_m": 0.05, "capped_faces": ["+x"],
}  # fmt: skip
RECT_AND_DRIVER = {
    "id": "s",
    "membrane": {"host": "tube", "face": "+x", "centre_m": [0.5, 0.5], "rect_m": [0.1, 0.2]},
    "drive": {
        "kind": "driver",
        "driver": "ac-loudspeaker/ts",
        "params": {"Re": 5.6, "curves": {"Bl": [1, 2.5]}, "note": None},
        "input": {
            "waveform": "log_sweep", "amplitude_v": 2.83,
            "f_start_hz": 20, "f_end_hz": 900, "duration_s": 0.5,
        },
    },
}  # fmt: skip
SAMPLES = {"waveform": "samples", "amplitude_m3_s": 2, "samples": [0, 1, -1], "sample_rate_hz": 8e3}
CONE = {
    "id": "c",
    "membrane": {
        "host": "tube", "face": "+x", "centre_m": [0.5, 0.5], "disc_radius_m": 0.1,
        "cone_depth_m": 0.05, "dome_radius_m": 0.04, "dome_depth_m": -0.02,
    },
    "drive": {"kind": "velocity", "input": {
        "waveform": "sine", "amplitude_m_s": 0.1, "frequency_hz": 100}},
}  # fmt: skip
ALTERNATIVES = [
    {**MINIMAL, "objects": [TUBE], "speakers": [RECT_AND_DRIVER]},
    {**MINIMAL, "sources": [{"id": "a", "position_m": [0, 0, 0], "input": SAMPLES}]},
    {**MINIMAL, "domain": {"size_m": [1, 1, 1], "boundary": "room", "wall_absorption": 0.36}},
    {**MINIMAL, "grid": {"f_max_hz": 1000, "dx_m": 0.01}},
    {**MINIMAL, "objects": [TUBE], "speakers": [CONE]},
]


def test_the_alternatives():
    tube, samples, room, spacing, cone = map(load_scene, ALTERNATIVES)
    shape = Cylinder("tube", 0, (0.5, 0.5), 0.2, (0, 1), 0.05, (False, True))
    assert tube.objects == (SceneObject(shape, 0.0),)
    (speaker,) = tube.speakers
    assert speaker.membrane.shape == Rect(0.1, 0.2)
    assert speaker.drive.driver == "ac-loudspeaker/ts"
    assert speaker.drive.params == RECT_AND_DRIVER["drive"]["params"]  # untouched
    assert speaker.drive.input == LogSweep(2.83, 20.0, 900.0, 0.5)
    assert samples.sources[0].input == Samples(2.0, 8000.0, (0.0, 1.0, -1.0), None)
    absorption = dict.fromkeys(Side, 0.36)
    assert room.domain == Domain((1.0, 1.0, 1.0), Boundary.ROOM, 0, (), absorption)
    assert room.domain.walls == WallAdmittances.from_absorption(0.36)
    each = {side.value: i / 10 for i, side in enumerate(Side)}
    walls = load_scene(_with("domain.wall_absorption", each, ALTERNATIVES[2])).domain.walls
    assert walls.values == tuple(admittance_from_absorption(i / 10) for i in range(6))
    assert spacing.grid.dx_m == 0.01
    assert cone.speakers[0].membrane.shape == Disc(0.1, 0.05, 0.04, -0.02)
    without = _with("speakers.0.drive.input", ..., ALTERNATIVES[0])
    assert load_scene(without).speakers[0].drive.input is None


def test_text_dict_and_file_give_the_same_scene(tmp_path):
    file = tmp_path / "scene.json"
    file.write_text(json.dumps(example_scene(), indent=3))
    scenes = [load_scene(s) for s in (example_scene(), file.read_text(), file)]
    assert scenes[0] == scenes[1] == scenes[2]


def test_the_hash_depends_on_the_content_only():
    scene = example_scene()
    shuffled = dict(reversed(scene.items()))
    first = load_scene(scene)
    assert load_scene(shuffled).scene_hash == first.scene_hash and len(first.scene_hash) == 64
    assert load_scene(_with("run.duration_s", 0.021)).scene_hash != first.scene_hash
    assert load_scene(first.canonical_json).scene_hash == first.scene_hash


# -- scenes that are wrong -------------------------------------------------------------------------

WRONG = [
    ("speakers.0.membrane.face", "x+", 'speakers[0].membrane.face: "x+" is not one of -x, +x, -y, '
     '+y, -z, +z (hint: did you mean "+x"?)'),
    ("schema", "ac-fdtd-scene/2", 'schema: "ac-fdtd-scene/2" is not "ac-fdtd-scene/1"'),
    ("schema", ..., "schema: it is missing"),
    ("domain", ..., 'domain: it is missing (hint: add "domain")'),
    ("domain", [1, 1, 1], "domain: a list is not an object"),
    ("domain.size_m", [1, 1], "domain.size_m: it has 2 values, not 3"),
    ("domain.size_m", [1, 0, 1], "domain.size_m[1]: 0 is not positive"),
    ("domain.size_m", "1 m", 'domain.size_m: "1 m" is not a list'),
    ("domain.cpml_cells", 10.5, "domain.cpml_cells: 10.5 is not a whole number from 1 to 64"),
    ("domain.open_faces", [], "domain.open_faces: it is empty"),
    ("domain.boundary", "rigid", 'domain.boundary: "rigid" is not one of open, room'),
    ("domain.wall_absorption", ..., "domain.wall_absorption: it is missing, for the walls -z"),
    ("domain.wall_absorption", {"-z": 30}, "-z: 30 is not from 0 to 1 (hint: write 0.3)"),
    ("domain.wall_absorption", {"-z": 0, "+z": 0}, 'domain.wall_absorption: unknown key "+z"'),
    ("domain.wall_absorption", {}, "domain.wall_absorption.-z: it is missing"),
    ("domain.open_faces", ..., "domain.wall_absorption: all the faces are open"),
    ("objects.0.absorption", -0.1, "objects[0].absorption: -0.1 is not from 0 to 1"),
    ("grid.f_max_hz", "2 kHz", 'grid.f_max_hz: "2 kHz" is not a number (hint: write it without'),
    ("grid.f_max_hz", True, "grid.f_max_hz: true is not a number"),
    ("grid.f_max_hz", None, "grid.f_max_hz: null is not a number"),
    ("grid.f_max_hz", float("nan"), "grid.f_max_hz: it is not a finite number"),
    ("grid.f_max_hz", 10**400, "grid.f_max_hz: it is not a finite number"),
    ("grid.f_max_hz", 1e13, "grid.f_max_hz: 10000000000000.0 is out of any useful range"),
    ("run.duration_s", 1e-13, "run.duration_s: 1e-13 is out of any useful range"),
    ("grid.points_per_wavelength", 1.5, "grid.points_per_wavelength: 1.5 is less than 2"),
    ("grid.dx_m", 0.01, "grid.dx_m: points_per_wavelength sets dx already"),
    ("medium.air_absorption", "false", 'medium.air_absorption: "false" is not true or false'),
    ("scheme", "pressure_only", 'hint: did you mean "pressure-only"?'),
    ("backend", "gpu", 'backend: "gpu" is not one of auto, numpy, c, torch'),
    ("run.durations_s", 1.0, '$run: unknown key "durations_s"'),
    ("mics.0.quantitty", "pressure", 'mics[0]: unknown key "quantitty"'),
    ("medium.rho_kg_m3", -1, "medium.rho_kg_m3: -1 is not positive"),
    ("name", "../../etc", 'name: "../../etc" is not a valid name'),
    ("name", ".hidden", "is not a valid name"),
    ("objects", {}, "objects: an object is not a list"),
    ("objects.0", "box", 'objects[0]: "box" is not an object'),
    ("objects.1.type", "cube", 'objects[1].type: "cube" is not one of box, solid_box'),
    ("objects.0.max_m", [0.5, 0.1, 0.6], "objects[0].max_m[1]: 0.1 is not above min_m, 0.2, along"),
    ("objects.0.wall_m", 0.3, "objects[0]: cabinet: walls of 0.3 m leave no room inside"),
    ("objects.1.wall_m", 0.01, 'objects[1]: unknown key "wall_m" (hint: known here: absorption'),
    ("objects.2.range_m", [0.8, 0.0], "objects[2].range_m: it goes from 0.8 to 0"),
    ("objects.2.axis", 2, "objects[2].axis: 2 is not one of x, y, z"),
    ("objects.2.capped_faces", ["+z"], "objects[2].capped_faces: a solid cylinder has no caps"),
    ("objects.2.capped_faces", ["+x"], 'objects[2].capped_faces[0]: "+x" is not one of -z, +z'),
    ("objects.4.extent_m", [[0, 1], [1, 0]], "objects[4].extent_m[1]: it goes from 1 to 0"),
    ("objects.1.id", "cabinet", 'objects[1].id: "cabinet" is the id of objects[0] already'),
    ("mics.0.id", "woofer", 'mics[0].id: "woofer" is the id of speakers[0] already'),
    ("speakers.0.membrane.host", "cabnet", 'there is no object "cabnet" (hint: did you mean "cab'),
    ("speakers.0.membrane.host", "clap", 'speakers[0].membrane.host: there is no object "clap"'),
    ("objects.0.id", 7, "objects[0].id: 7 is not a valid name"),
    ("objects", ..., 'speakers[0].membrane.host: there is no object "cabinet"'),
    ("speakers.0.membrane.rect_m", [1, 1], "speakers[0].membrane.rect_m: disc_radius_m gives a"),
    ("speakers.0.membrane.disc_radius_m", ..., "speakers[0].membrane.disc_radius_m: it is missing"),
    ("speakers.0.drive", ..., "speakers[0].drive: it is missing"),
    ("speakers.0.drive.kind", "voltage", 'drive.kind: "voltage" is not one of velocity, driver'),
    ("speakers.0.drive.params", {}, 'speakers[0].drive: unknown key "params"'),
    ("speakers.0.drive.input.waveform", "noise", 'input.waveform: "noise" is not one of sine'),
    ("mics.0.axis", "x", "mics[0].axis: a pressure has no direction"),
    ("mics.1.axis", ..., "mics[1].axis: it is missing"),
    ("limits.max_memory_gb", 0, "limits.max_memory_gb: 0 is not positive"),
]  # fmt: skip


@pytest.mark.parametrize(("path", "value", "expected"), WRONG)
def test_one_mistake_gives_one_error_at_its_place(path, value, expected):
    assert expected.removeprefix("$") in _issue(_with(path, value))


def test_the_errors_of_the_other_forms():
    tube, samples, room, _, cone = ALTERNATIVES
    where = "speakers.0.membrane"
    assert "is negative" in _issue(_with(f"{where}.cone_depth_m", -1, cone))
    assert "dome_radius must be from 0" in _issue(_with(f"{where}.dome_radius_m", 1, cone))
    assert 'unknown key "cone_depth_m"' in _issue(_with(f"{where}.cone_depth_m", 0.1, tube))
    assert "a room has no open face" in _issue(_with("domain.cpml_cells", 4, room))
    assert "walls -x, +x, -y, +y, -z, +z" in _issue(_with("domain.wall_absorption", ..., room))
    signal = "sources.0.input."
    assert "it is empty" in _issue(_with(signal + "samples", [], samples))
    assert "samples: it is missing" in _issue(_with(signal + "samples", ..., samples))
    assert "samples[1]: null" in _issue(_with(signal + "samples", [0, None], samples))
    too_many = [0] * (scene_module.MAX_SAMPLES + 1)
    assert "more than 16384" in _issue(_with(signal + "samples", too_many, samples))
    drive = "speakers.0.drive."
    assert "f_end_hz: it equals" in _issue(_with(drive + "input.f_end_hz", 20, tube))
    # The unit of the amplitude is in its key, and depends on what is driven.
    wrong_unit = _with(drive + "input.amplitude_m_s", 1, tube)
    del wrong_unit["speakers"][0]["drive"]["input"]["amplitude_v"]
    assert any("amplitude_v: it is missing" in issue for issue in _issues(wrong_unit))
    not_finite = _with(drive + "params", {"a": {"b": [0, float("inf")]}}, tube)
    assert "speakers[0].drive.params.a.b[1]: it is not a finite" in _issue(not_finite)


def test_all_the_mistakes_are_reported_at_once():
    scene = _with("speakers.0.membrane.face", "front")
    scene["objects"][0]["wall_m"] = -1
    scene["objects"][1]["type"] = "cube"
    scene["mics"][0]["position_m"] = [0, 0]
    scene["duration_s"] = 3
    places = [issue.split(": ")[0] for issue in _issues(scene)]
    assert places == [
        "objects[0].wall_m",
        "objects[1].type",
        "speakers[0].membrane.face",
        "mics[0].position_m",
        "$",
    ]


# -- text from outside -----------------------------------------------------------------------------


def test_text_that_is_not_a_scene():
    assert "it is not JSON" in _issue("{'schema': 1}") and "double quotes" in _issue("{'a': 1}")
    assert "a list is not an object" in _issue("[]")
    assert '"name" is there twice' in _issue('{"name": "a", "name": "b"}')
    assert "nested too deeply" in _issue("[" * 200_000)
    assert "it is not JSON" in _issue('{"a": ' + "1" * 5000 + "}")  # Python's limit on digits
    assert "it is not JSON" in _issue({"a": object()})
    assert "larger than 256 KiB" in _issue('"' + "a" * scene_module.MAX_SCENE_BYTES + '"')


def test_a_string_is_never_a_file_name(tmp_path):
    file = tmp_path / "scene.json"
    file.write_text(json.dumps(MINIMAL))
    assert "give a pathlib.Path" in _issue(str(file))
    assert "cannot read" in _issue(tmp_path / "none.json") and "cannot read" in _issue(tmp_path)


def test_files_of_samples_need_permission(tmp_path):
    scene = _with("sources.0.input.samples", ..., ALTERNATIVES[1])
    scene["sources"][0]["input"]["samples_file"] = "signal.npy"
    assert "files are not allowed here" in _issue(scene)
    file = tmp_path / "scene.json"
    file.write_text(json.dumps(scene))
    assert "files are not allowed here" in _issue(file)
    assert "no such file" in _issue(file, allow_files=True)
    (tmp_path / "signal.npy").touch()
    signal = load_scene(file, allow_files=True).sources[0].input
    assert signal == Samples(2.0, 8000.0, None, Path(tmp_path / "signal.npy"))
    scene["sources"][0]["input"]["samples"] = [1]
    file.write_text(json.dumps(scene))
    assert "keep only one" in _issue(file, allow_files=True)


def test_the_caps_hold_and_a_hostile_scene_is_refused_fast():
    mic = {"position_m": [0, 0, 0]}
    mics = [{"id": f"m{i}", **mic} for i in range(65)]
    assert "mics: it has 65 values, more than 64" in _issue({**MINIMAL, "mics": mics})
    assert len(load_scene({**MINIMAL, "mics": mics[:64]}).mics) == 64

    many_keys = {**MINIMAL, **{f"grit{i}": 0 for i in range(12_000)}}
    many_objects = {**MINIMAL, "objects": [{"id": "a"}] * 20_000}
    start = time.perf_counter()
    assert "11990 more unknown keys" in _issues(many_keys)[-1]
    _issues(many_objects)
    assert time.perf_counter() - start < 2.0
