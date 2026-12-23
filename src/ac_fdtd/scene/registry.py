"""The runs in progress on this machine: how many there are, and the memory promised to them.

Each run has a file here and holds a lock on it. The system releases the lock when the process ends,
however it ends, so a file nobody locks is a run that died. A process number could not tell: another
program may have been given it since.
"""

from __future__ import annotations

import fcntl
import json
import os
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import IO

__all__ = ["RUNS_DIR", "ActiveRun", "TooManyRuns", "active_runs", "claim"]

RUNS_DIR = Path("~/.cache/ac-fdtd/runs-active")


@dataclass(frozen=True)
class ActiveRun:
    """``run_dir`` is empty while the run is still being checked."""

    pid: int
    memory_bytes: int
    run_dir: str


class TooManyRuns(Exception):
    def __init__(self, runs: tuple[ActiveRun, ...]) -> None:
        self.runs = runs
        super().__init__(f"{len(runs)} runs are active")


class Claim:
    """The place of one run. It keeps the lock as long as it is open."""

    def __init__(self, file: IO[str]) -> None:
        self._file = file
        self.write(0, "")

    def write(self, memory_bytes: int, run_dir: str) -> None:
        content = {"pid": os.getpid(), "memory_bytes": memory_bytes, "run_dir": run_dir}
        self._file.seek(0)
        self._file.truncate()
        json.dump(content, self._file)
        self._file.flush()


@contextmanager
def _alone(folder: Path) -> Iterator[None]:
    """One process at a time may count the runs or add one."""
    with (folder / "lock").open("a") as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        yield


def _read(folder: Path) -> tuple[ActiveRun, ...]:
    found = []
    for path in sorted(folder.glob("*.json")):
        try:
            with path.open() as file:
                try:
                    fcntl.flock(file, fcntl.LOCK_SH | fcntl.LOCK_NB)
                except BlockingIOError:
                    content = json.load(file)
                    found.append(
                        ActiveRun(content["pid"], content["memory_bytes"], content["run_dir"])
                    )
                else:
                    path.unlink()  # its process is gone
        except (OSError, ValueError, KeyError):
            continue  # it ended, or was being written, just now
    return tuple(found)


def active_runs() -> tuple[ActiveRun, ...]:
    folder = RUNS_DIR.expanduser()
    if not folder.is_dir():
        return ()
    with _alone(folder):
        return _read(folder)


@contextmanager
def claim(max_runs: int) -> Iterator[tuple[Claim, tuple[ActiveRun, ...]]]:
    """Take a place among the active runs until the end of the block, and get the other ones.

    Raises:
        TooManyRuns: If ``max_runs`` are active already.
    """
    folder = RUNS_DIR.expanduser()
    folder.mkdir(parents=True, exist_ok=True)
    with _alone(folder):
        others = _read(folder)
        if len(others) >= max_runs:
            raise TooManyRuns(others)
        path = folder / f"{uuid.uuid4().hex}.json"
        file = path.open("w")
        fcntl.flock(file, fcntl.LOCK_EX)
        place = Claim(file)
    try:
        yield place, others
    finally:
        path.unlink(missing_ok=True)
        file.close()
