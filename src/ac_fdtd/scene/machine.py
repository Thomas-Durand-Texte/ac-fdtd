"""What this machine has, and how much of it a run may take.

A run that does not fit does not fail cleanly: the system swaps, then stops answering, and other
people's work goes with it. So the limits belong to the machine, in one file its owner writes, and a
scene can only lower them.

``~/.config/ac-fdtd/limits.toml``, every line optional::

    fraction = 0.6            # of the memory of the machine, at most
    os_headroom_gb = 8        # always left to the system and the other applications
    max_memory_gb = 40        # one more cap, if wanted
    reserve_gb = 26           # for a program that may load during a run, such as a local AI model
    reserve_mode = "warn"     # what to do with a run that needs the reserve: warn | enforce
    max_wall_time_s = 21600
    max_runs = 1              # at the same time

A GB is 2**30 bytes here, as in the size of a machine's memory.
"""

from __future__ import annotations

import ctypes
import os
import re
import subprocess
import sys
import tomllib
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from .schema import SceneError, SceneIssue, _integer, _number, _one_of, _positive, _Reader

__all__ = [
    "GB",
    "LIMITS_FILE",
    "MachineLimits",
    "MachineState",
    "ReserveMode",
    "load_limits",
    "process_bytes",
    "read_machine",
]

GB = 2**30

LIMITS_FILE = Path("~/.config/ac-fdtd/limits.toml")


class ReserveMode(StrEnum):
    WARN = "warn"
    ENFORCE = "enforce"


@dataclass(frozen=True)
class MachineLimits:
    """The content of the limits file. The defaults suit a workstation of 64 GB."""

    fraction: float = 0.6
    os_headroom_gb: float = 8.0
    max_memory_gb: float | None = None
    reserve_gb: float = 26.0
    reserve_mode: ReserveMode = ReserveMode.WARN
    max_wall_time_s: float = 6 * 3600.0
    max_runs: int = 1


@dataclass(frozen=True)
class MachineState:
    """Memory in bytes: installed, free or reclaimable now (``None`` if the system does not say),
    and already promised to other runs of ac-fdtd."""

    total: int
    available: int | None
    in_flight: int = 0


def load_limits(path: Path | None = None) -> MachineLimits:
    """Read the limits file, or give the defaults when there is none.

    Raises:
        SceneError: If it is not valid. The defaults may be higher than what its owner meant, so
            they never replace a file that cannot be read.
    """
    file = (path or LIMITS_FILE).expanduser()
    try:
        content = tomllib.loads(file.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return MachineLimits()
    except (OSError, ValueError) as error:
        raise SceneError([SceneIssue(str(file), str(error), "mend or remove the file")]) from None

    def fraction(value: object) -> float:
        return min(_positive(value), 1.0)

    def not_negative(value: object) -> float:
        return max(_number(value), 0.0)

    issues: list[SceneIssue] = []
    default = MachineLimits()
    node = _Reader(content, "limits.toml", issues)
    limits = MachineLimits(
        fraction=node.take("fraction", fraction, default.fraction),
        os_headroom_gb=node.take("os_headroom_gb", not_negative, default.os_headroom_gb),
        max_memory_gb=node.take("max_memory_gb", _positive, default.max_memory_gb),
        reserve_gb=node.take("reserve_gb", not_negative, default.reserve_gb),
        reserve_mode=node.take("reserve_mode", _one_of(ReserveMode), default.reserve_mode),
        max_wall_time_s=node.take("max_wall_time_s", _positive, default.max_wall_time_s),
        max_runs=node.take("max_runs", _integer(1, 64), default.max_runs),
    )
    node.close()
    if issues:
        raise SceneError(issues)
    return limits


def read_machine(in_flight: int = 0) -> MachineState:
    """Ask the system for its memory."""
    total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    try:
        if sys.platform == "darwin":
            text = subprocess.run(
                ["/usr/bin/vm_stat"], capture_output=True, text=True, check=True, timeout=5
            ).stdout
            available = parse_vm_stat(text)
        else:
            available = parse_meminfo(Path("/proc/meminfo").read_text())
    except (OSError, subprocess.SubprocessError):
        available = None
    return MachineState(total, available, in_flight)


def process_bytes() -> int:
    """The memory this process has now. On macOS its footprint, which counts what was compressed or
    swapped: the resident size falls just when a machine runs out."""
    try:
        if sys.platform == "darwin":
            # struct rusage_info_v0: a uuid of 16 bytes, then 64-bit fields, the 8th of which is
            # the footprint.
            usage = (ctypes.c_uint64 * 64)()
            if ctypes.CDLL(None).proc_pid_rusage(os.getpid(), 0, ctypes.byref(usage)) == 0:
                return int(usage[2 + 7])
        else:
            pages = int(Path("/proc/self/statm").read_text().split()[1])
            return pages * os.sysconf("SC_PAGE_SIZE")
    except (OSError, AttributeError, ValueError):
        pass
    import resource  # not in a browser, which has no use for it

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # bytes on macOS, else kB
    return peak if sys.platform == "darwin" else peak * 1024


def parse_vm_stat(text: str) -> int | None:
    """Free, speculative and inactive pages of macOS. The inactive ones are given back on demand,
    some after being compressed, so this is the top of what a run can get without swapping."""
    size = re.search(r"page size of (\d+) bytes", text)
    counts = [re.search(rf"Pages {k}:\s+(\d+)", text) for k in ("free", "speculative", "inactive")]
    if size is None or None in counts:
        return None
    return int(size[1]) * sum(int(count[1]) for count in counts if count)


def parse_meminfo(text: str) -> int | None:
    found = re.search(r"MemAvailable:\s+(\d+) kB", text)
    return int(found[1]) * 1024 if found else None
