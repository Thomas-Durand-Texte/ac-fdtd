"""Finding the models that drive a membrane, by name.

A scene names a driver; it never says where its code is. An import path in a scene would let whoever
wrote the scene run any code, so only what is installed and registered can be used. A package
registers one in the entry-point group ``ac_fdtd.drivers``::

    [project.entry-points."ac_fdtd.drivers"]
    "ac-loudspeaker/ts" = "ac_loudspeaker.fdtd:from_params"

It is a function ``(params, dt, voltage) -> driver``: the ``params`` of the scene as they are, the
time step of the grid in seconds, and the voltage at ``0, dt, 2*dt...`` or ``None`` if the scene
gives no input. It returns an :class:`ac_fdtd.membrane.MembraneDriver`, and raises ``ValueError``
with a message for the author of the scene when the parameters are wrong. The driver may have
an ``area`` in m^2, its nominal ``Sd``: the check compares it with the membrane on the grid.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from importlib import metadata
from typing import Any

import numpy as np

from ..membrane import MassSpringDamper, MembraneDriver
from .schema import SceneError, SceneIssue, _number, _positive, _Reader

__all__ = ["DRIVER_GROUP", "find_driver", "installed_drivers"]

DRIVER_GROUP = "ac_fdtd.drivers"

Factory = Callable[[Mapping[str, Any], float, np.ndarray | None], MembraneDriver]


def _mass_spring_damper(
    params: Mapping[str, Any], dt: float, voltage: np.ndarray | None
) -> MembraneDriver:
    """``mass_kg``, ``stiffness_n_m`` and ``resistance_n_s_m``: only the air drives it."""
    issues: list[SceneIssue] = []
    node = _Reader(params, "", issues)
    mass = node.take("mass_kg", _positive)
    stiffness = node.take("stiffness_n_m", _number)
    resistance = node.take("resistance_n_s_m", _number, 0.0)
    node.close()
    if voltage is not None:
        node.report("", "a passive membrane takes no voltage", 'remove "input"')
    if issues:
        raise SceneError(issues)
    return MassSpringDamper(mass, stiffness, resistance, dt)


#: The drivers of this package. Not entry points: those come from the metadata of an installation,
#: which a copy of the sources inside another application does not have.
_BUILT_IN: dict[str, Factory] = {"ac-fdtd/mass-spring-damper": _mass_spring_damper}


def installed_drivers() -> tuple[str, ...]:
    """The names a scene can use here."""
    registered = {entry.name for entry in metadata.entry_points(group=DRIVER_GROUP)}
    return tuple(sorted({*_BUILT_IN, *registered}))


def find_driver(name: str) -> Factory | None:
    """The function that builds the driver, or ``None``. Only then is its package imported."""
    if name in _BUILT_IN:
        return _BUILT_IN[name]
    for entry in metadata.entry_points(group=DRIVER_GROUP, name=name):
        return entry.load()
    return None
