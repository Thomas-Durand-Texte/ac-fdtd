"""The ``ac-fdtd`` command: check, run and read scenes.

What was asked for goes to the standard output, the log of a run to the error output, so that with
``--json`` the standard output is one JSON object and nothing else.

Exit codes, for scripts:

- 0: done, or the scene can run;
- 1: refused, by the limits of the machine or by a warning; the scene itself is valid;
- 2: the scene, the folder or the command is not valid;
- 3: the run started and did not reach its end.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from collections.abc import Callable, Sequence
from enum import IntEnum
from pathlib import Path
from typing import Any

from .scene import (
    ANNOTATED_EXAMPLE,
    CheckReport,
    CheckStatus,
    Quantity,
    RunRefused,
    RunState,
    RunStatus,
    SceneError,
    check,
    example_scene,
    load_results,
    read_status,
    run,
)

__all__ = ["ExitCode", "main"]


class ExitCode(IntEnum):
    OK = 0
    REFUSED = 1
    INVALID = 2  # also what argparse gives for a wrong command
    UNFINISHED = 3


_EXIT_OF_CHECK = {
    CheckStatus.OK: ExitCode.OK,
    CheckStatus.REFUSED: ExitCode.REFUSED,
    CheckStatus.INVALID: ExitCode.INVALID,
}


class _Failure(Exception):
    """Ends the command with a message."""

    def __init__(self, code: ExitCode, message: str) -> None:
        super().__init__(message)
        self.code = code


def _print_json(content: Any) -> None:
    print(json.dumps(content, indent=2, allow_nan=False))


def _log(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


# -- texts -----------------------------------------------------------------------------------------


def _duration(seconds: float) -> str:
    if seconds < 1.0:
        return "less than 1 s"
    if seconds < 120.0:
        return f"{seconds:.0f} s"
    if seconds < 7200.0:
        return f"{seconds / 60:.0f} min"
    return f"{seconds / 3600:.1f} h"


def _findings(report: CheckReport) -> list[str]:
    lines = [f"error: {error}" for error in report.errors]
    return lines + [f"warning: {warning}" for warning in report.warnings]


def _text_of_check(report: CheckReport) -> str:
    lines = [report.status.value]
    if report.estimate is not None:
        e = report.estimate
        nx, ny, nz = e.shape
        lines += [
            f"grid: {nx} x {ny} x {nz} = {e.cells:,} cells of {e.dx * 1e3:.4g} mm",
            f"run: {e.steps:,} steps of {e.dt * 1e6:.4g} us in {e.backend}, "
            f"roughly {_duration(e.time_s)}",
        ]
    if report.memory_forecast is not None:
        lines.append(str(report.memory_forecast))
    return "\n".join(lines + _findings(report))


def _text_of_status(status: RunStatus) -> str:
    text = f"{status.state}: step {status.step:,} of {status.steps:,}"
    if status.eta_s is not None:
        text += f", {_duration(status.eta_s)} left"
    return f"{text}\n{status.message}" if status.message else text


def _text_of_summary(summary: dict[str, Any]) -> str:
    lines = [f"{summary['state']}: step {summary['step']:,} of {summary['steps']:,}"]
    if summary["message"]:
        lines.append(summary["message"])
    for name, mic in summary["mics"].items():
        if mic["peak"] is None:
            lines.append(f"mic {name}: not finite")
            continue
        unit = "Pa" if mic["quantity"] == Quantity.PRESSURE else "m/s"
        line = f"mic {name}: peak {mic['peak']:.3g} {unit}"
        if mic.get("peak_spl_db") is not None:
            line += f" ({mic['peak_spl_db']:.1f} dB)"
        line += f", rms {mic['rms']:.3g} {unit}"
        if mic["arrival_s"] is not None:
            line += f", arrives at {mic['arrival_s'] * 1e3:.2f} ms"
        lines.append(line)
    for name, speaker in summary["speakers"].items():
        if None in speaker.values():
            lines.append(f"speaker {name}: not finite")
            continue
        lines.append(
            f"speaker {name}: peak excursion {speaker['peak_excursion_m'] * 1e3:.3g} mm, "
            f"peak velocity {speaker['peak_velocity_m_s']:.3g} m/s"
        )
    return "\n".join([*lines, f"results in {summary['run_dir']}"])


# -- commands --------------------------------------------------------------------------------------


def _check(arguments: argparse.Namespace) -> ExitCode:
    # The person who types the command wrote or chose the scene: it may name files of samples.
    report = check(arguments.scene, allow_files=True)
    if arguments.json:
        _print_json(report.to_dict())
    else:
        print(_text_of_check(report))
    return _EXIT_OF_CHECK[report.status]


def _run(arguments: argparse.Namespace) -> ExitCode:
    def refuse(report: CheckReport, reason: str) -> None:
        if arguments.json:
            _print_json({**report.to_dict(), "ok": False})
        else:
            print(_text_of_check(report))
        _log(reason)

    report = check(arguments.scene, allow_files=True)
    if not report.ok:
        refuse(report, "not started")
        return _EXIT_OF_CHECK[report.status]
    if report.warnings and not arguments.force:
        refuse(report, "not started because of the warnings: add --force to run it as it is")
        return ExitCode.REFUSED

    try:
        result = run(arguments.scene, arguments.out, allow_files=True, echo=_log)
    except RunRefused as refusal:
        # The machine has changed since the check, or was busy: the check itself was good.
        report = refusal.report or report
        refuse(dataclasses.replace(report, errors=refusal.errors), "not started")
        return ExitCode.REFUSED if report.ok else _EXIT_OF_CHECK[report.status]

    try:
        summary = load_results(result.run_dir).summary()
    except (OSError, ValueError, KeyError) as error:
        # A run that could not write its results: its status says why.
        raise _Failure(ExitCode.UNFINISHED, result.status.message or str(error)) from None
    done = result.status.state is RunState.DONE
    if arguments.json:
        _print_json({"ok": done, **summary})
    else:
        print(_text_of_summary(summary))
    return ExitCode.OK if done else ExitCode.UNFINISHED


def _status_of(folder: Path) -> RunStatus:
    try:
        return read_status(folder)
    except (OSError, ValueError, TypeError, KeyError):
        raise _Failure(ExitCode.INVALID, f"{folder} is not the folder of a run") from None


def _status(arguments: argparse.Namespace) -> ExitCode:
    status = _status_of(arguments.run_dir)
    if arguments.json:
        _print_json(dataclasses.asdict(status))
    else:
        print(_text_of_status(status))
    return ExitCode.OK


def _results(arguments: argparse.Namespace) -> ExitCode:
    status = _status_of(arguments.run_dir)
    if status.state is RunState.RUNNING:
        raise _Failure(ExitCode.REFUSED, f"it is still running, at step {status.step}")
    try:
        summary = load_results(arguments.run_dir).summary()
    except (OSError, ValueError, KeyError):
        reason = f"this run left no results: {status.state}, {status.message}"
        raise _Failure(ExitCode.UNFINISHED, reason) from None
    if arguments.mic is not None:
        if arguments.mic not in summary["mics"]:
            known = ", ".join(summary["mics"]) or "none"
            raise _Failure(ExitCode.INVALID, f'no microphone "{arguments.mic}"; it has: {known}')
        summary["mics"] = {arguments.mic: summary["mics"][arguments.mic]}
        summary["speakers"] = {}
    if arguments.json:
        _print_json(summary)
    else:
        print(_text_of_summary(summary))
    return ExitCode.OK


def _schema(arguments: argparse.Namespace) -> ExitCode:
    if arguments.json:
        _print_json(example_scene())
    else:
        print(ANNOTATED_EXAMPLE, end="")
    return ExitCode.OK


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ac-fdtd", description="Acoustic FDTD simulations.")
    scene = parser.add_subparsers(required=True, metavar="COMMAND").add_parser(
        "scene", help="simulations written in JSON"
    )
    commands = scene.add_subparsers(required=True, metavar="COMMAND")

    def add(name: str, action: Callable[..., ExitCode], text: str) -> argparse.ArgumentParser:
        command = commands.add_parser(name, help=text, description=text)
        command.add_argument("--json", action="store_true", help="write one JSON object")
        command.set_defaults(action=action)
        return command

    command = add("check", _check, "say whether a scene can run here, and what it will cost")
    command.add_argument("scene", type=Path, help="the JSON file")

    command = add("run", _run, "run a scene; Ctrl-C stops it and keeps the results so far")
    command.add_argument("scene", type=Path, help="the JSON file")
    command.add_argument("--out", type=Path, default=Path("runs"), help="default: runs")
    command.add_argument(
        "--force", action="store_true", help="run in spite of warnings; errors always stop it"
    )

    command = add("status", _status, "say where a run is, from any terminal")
    command.add_argument("run_dir", type=Path, help="the folder of the run")

    command = add("results", _results, "sum up the results of a run")
    command.add_argument("run_dir", type=Path, help="the folder of the run")
    command.add_argument("--mic", metavar="ID", help="this microphone only")

    add("schema", _schema, "print an example with every field explained; --json: ready to run")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    try:
        return int(arguments.action(arguments))
    except _Failure as failure:
        code, message = failure.code, str(failure)
    except SceneError as error:  # the limits file of this machine: a scene has its own report
        code, message = ExitCode.INVALID, str(error)
    except OSError as error:  # such as a folder that cannot be written
        code, message = ExitCode.INVALID, str(error)
    if arguments.json:
        _print_json({"ok": False, "error": message})
    else:
        _log(f"error: {message}")
    return int(code)


if __name__ == "__main__":
    sys.exit(main())
