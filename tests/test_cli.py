"""The ``ac-fdtd`` command: its exit codes, and an output that programs can read."""

import json
import re
import signal
from importlib import metadata
from pathlib import Path

import pytest

from ac_fdtd import cli
from ac_fdtd.scalar import ScalarFDTD
from ac_fdtd.scene import (
    MachineLimits,
    MachineState,
    RunState,
    checks,
    example_scene,
    load_scene,
    registry,
    running,
)
from ac_fdtd.scene.machine import GB

README = Path(__file__).parents[1] / "README.md"
SCENE = {
    "schema": "ac-fdtd-scene/1",
    "name": "small",
    "domain": {"size_m": [1, 0.9, 0.8], "boundary": "room", "wall_absorption": 0.1},
    "grid": {"f_max_hz": 800, "dx_m": 0.05},
    "backend": "numpy",
    "run": {"duration_s": 0.01},
    "sources": [
        {
            "id": "clap",
            "position_m": [0.1, 0.1, 0.1],
            "input": {"waveform": "gaussian_pulse", "amplitude_m3_s": 1e-3, "f_max_hz": 800},
        }
    ],
    "mics": [
        {"id": "near", "position_m": [0.5, 0.4, 0.4]},
        {"id": "far", "position_m": [0.9, 0.8, 0.7]},
    ],
}
LOSSLESS = {**SCENE, "domain": {**SCENE["domain"], "wall_absorption": 0}}  # a warning


@pytest.fixture(autouse=True)
def quiet_machine(tmp_path, monkeypatch):
    """The same machine and limits wherever the tests run, and a registry of its own."""
    monkeypatch.setattr(registry, "RUNS_DIR", tmp_path / "active")
    for module in (checks, running):
        monkeypatch.setattr(
            module, "read_machine", lambda in_flight=0: MachineState(64 * GB, 50 * GB, in_flight)
        )
        monkeypatch.setattr(module, "load_limits", MachineLimits)
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def call(capsys):
    """Type a command; get its exit code, its output and what it logged."""

    def type_it(*words):
        code = cli.main(["scene", *map(str, words)])
        captured = capsys.readouterr()
        return code, captured.out, captured.err

    return type_it


def _file(content, name="scene.json"):
    path = Path(name)
    path.write_text(content if isinstance(content, str) else json.dumps(content))
    return path


def test_the_command_is_installed():
    (script,) = metadata.entry_points(group="console_scripts", name="ac-fdtd")
    assert script.load() is cli.main


# -- check -----------------------------------------------------------------------------------------


def test_check(call):
    code, out, _ = call("check", _file(SCENE))
    assert code == 0 and out.startswith("ok\n") and "memory: run" in out
    assert "20 x 18 x 16 = 5,760 cells of 50 mm" in out

    code, out, err = call("check", _file(SCENE), "--json")
    report = json.loads(out)
    assert code == 0 and report["ok"] and report["estimate"]["cells"] == 5760 and err == ""


@pytest.mark.parametrize(
    ("content", "expected", "reason"),
    [
        ({**SCENE, "speed": 1}, 2, "unknown key"),
        ("{", 2, "JSON"),
        ({**SCENE, "limits": {"max_memory_gb": 0.01}}, 1, "GB"),
    ],
)
def test_a_scene_that_cannot_run(call, content, expected, reason):
    scene = _file(content)
    for command in ("check", "run"):
        code, out, _ = call(command, scene)
        assert code == expected and "error: " in out and reason in out
        code, out, _ = call(command, scene, "--json")
        report = json.loads(out)
        assert code == expected and report["ok"] is False and report["errors"][0]["hint"]
    assert not Path("runs").exists()


def test_a_file_that_is_not_there(call):
    for command in ("check", "run"):
        code, out, _ = call(command, "nothing.json", "--json")
        assert code == 2 and json.loads(out)["ok"] is False and "nothing.json" in out


# -- run and what follows --------------------------------------------------------------------------


def test_run_then_status_and_results(call):
    code, out, err = call("run", _file(SCENE), "--json")
    summary = json.loads(out)
    assert code == 0 and summary["ok"] and summary["state"] == RunState.DONE
    assert err.startswith("memory: run") and summary["run_dir"] in err
    folder = Path(summary["run_dir"])
    assert folder.parent == Path("runs/small")
    assert {Path(file).name for file in summary["files"]} >= {"mics.npz", "membranes.npz"}

    code, out, _ = call("status", folder)
    assert code == 0 and out.startswith("done: step ")
    assert json.loads(call("status", folder, "--json")[1])["state"] == "done"

    code, out, _ = call("results", folder, "--json")
    del summary["ok"]
    assert code == 0 and json.loads(out) == summary
    code, out, _ = call("results", folder)
    assert "mic near: peak " in out and "mic far: " in out and " dB)" in out
    code, out, _ = call("results", folder, "--mic", "far", "--json")
    assert list(json.loads(out)["mics"]) == ["far"]
    code, _, err = call("results", folder, "--mic", "fra")
    assert code == 2 and "near, far" in err


def test_a_warning_stops_it_unless_forced(call):
    scene = _file(LOSSLESS)
    assert call("check", scene)[0] == 0
    code, out, err = call("run", scene)
    assert code == 1 and "warning: " in out and "--force" in err and not Path("runs").exists()
    code, out, _ = call("run", scene, "--json")
    assert code == 1 and json.loads(out)["ok"] is False
    assert call("run", scene, "--force", "--out", "elsewhere")[0] == 0
    assert Path("elsewhere/small").is_dir()
    # An error stays one.
    assert call("run", _file({**LOSSLESS, "speed": 1}), "--force")[0] == 2


def test_ctrl_c_keeps_the_results_so_far(call, monkeypatch):
    advance = ScalarFDTD.run

    def interrupted(self, count):
        advance(self, count)
        signal.raise_signal(signal.SIGINT)

    monkeypatch.setattr(ScalarFDTD, "run", interrupted)
    code, out, _ = call("run", _file(SCENE), "--json")
    summary = json.loads(out)
    assert code == 3 and summary["ok"] is False and summary["state"] == "cancelled"
    assert 0 < summary["step"] < summary["steps"]
    assert call("results", summary["run_dir"])[0] == 0


def test_an_unstable_run(call, monkeypatch):
    advance = ScalarFDTD.run

    def diverge(self, count):
        advance(self, count)
        self.p[...] = float("nan")

    monkeypatch.setattr(ScalarFDTD, "run", diverge)
    code, out, _ = call("run", _file(SCENE), "--json")
    content = json.loads(out)
    assert code == cli.ExitCode.UNFINISHED and not content["ok"]
    assert content["state"] == "failed" and "not finite" in content["message"]
    assert content["mics"]["far"]["peak"] is None
    code, out, _ = call("results", content["run_dir"])
    assert code == cli.ExitCode.OK and "mic far: not finite" in out


def test_a_machine_that_is_busy(call):
    with registry.claim(1):
        code, out, _ = call("run", _file(SCENE), "--json")
    assert code == 1 and json.loads(out)["errors"][0]["code"] == "E_BUSY"


def test_a_run_still_going_or_dead_has_no_results(call):
    folder = Path("runs/small/x")
    folder.mkdir(parents=True)
    status = running.RunStatus(RunState.RUNNING, 3, 10, 90.0, 1)
    running.write_status(folder, status)
    with registry.claim(1) as (place, _):
        place.write(1, str(folder.resolve()))
        assert call("status", folder)[1] == "running: step 3 of 10, 90 s left\n"
        code, _, err = call("results", folder)
        assert code == 1 and "still running" in err
    assert call("status", folder)[1].startswith("failed: ")
    assert call("results", folder)[0] == 3


def test_a_folder_that_is_not_a_run(call):
    for command in ("status", "results"):
        code, out, _ = call(command, "nowhere", "--json")
        assert code == 2 and "nowhere" in json.loads(out)["error"]


# -- the documentation -----------------------------------------------------------------------------


def test_the_example(call):
    code, out, _ = call("schema")
    assert code == 0 and "// " in out
    code, out, _ = call("schema", "--json")
    assert json.loads(out) == example_scene()
    assert call("check", _file(out))[0] == 0


def test_the_scene_of_the_readme_runs(call):
    (text,) = re.findall(r"```json\n(.*?)```", README.read_text(encoding="utf-8"), re.DOTALL)
    assert load_scene(text).name in README.read_text(encoding="utf-8").split("```bash")[-1]
    code, out, _ = call("run", _file(text))
    assert code == 0 and "speaker woofer: " in out, out
