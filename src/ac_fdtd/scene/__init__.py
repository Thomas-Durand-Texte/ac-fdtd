"""Simulations written in JSON: read, checked and priced before anything is computed.

- :func:`load_scene` reads a scene and reports every mistake in it: :mod:`ac_fdtd.scene.schema`.
- :func:`check` says whether it can run here, what it will cost and what looks wrong in it:
  :mod:`ac_fdtd.scene.checks`.
- :func:`run` checks it again, runs it under those limits and writes the results in a folder:
  :mod:`ac_fdtd.scene.running`. :func:`read_status` follows it from another process, and
  :func:`load_results` reads the folder: :mod:`ac_fdtd.scene.results`.
"""

from .checks import CheckReport, CheckStatus, Code, Finding, check
from .drivers import installed_drivers
from .machine import MachineLimits, MachineState, ReserveMode, load_limits, read_machine
from .results import Recording, Results, RunState, RunStatus, load_results, read_status
from .running import RunRefused, RunResult, run
from .schema import (
    ANNOTATED_EXAMPLE,
    SCHEMA,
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
    ObjectType,
    Quantity,
    Samples,
    Scene,
    SceneError,
    SceneIssue,
    SceneObject,
    Scheme,
    Sine,
    Source,
    Speaker,
    Waveform,
    example_scene,
    load_scene,
)

__all__ = [
    "ANNOTATED_EXAMPLE",
    "SCHEMA",
    "Axis",
    "Backend",
    "Boundary",
    "CheckReport",
    "CheckStatus",
    "Code",
    "Domain",
    "Drive",
    "DriveKind",
    "Dtype",
    "Finding",
    "GaussianPulse",
    "GridSpec",
    "Limits",
    "LogSweep",
    "MachineLimits",
    "MachineState",
    "Mic",
    "ObjectType",
    "Quantity",
    "Recording",
    "ReserveMode",
    "Results",
    "RunRefused",
    "RunResult",
    "RunState",
    "RunStatus",
    "Samples",
    "Scene",
    "SceneError",
    "SceneIssue",
    "SceneObject",
    "Scheme",
    "Sine",
    "Source",
    "Speaker",
    "Waveform",
    "check",
    "example_scene",
    "installed_drivers",
    "load_limits",
    "load_results",
    "load_scene",
    "read_machine",
    "read_status",
    "run",
]
