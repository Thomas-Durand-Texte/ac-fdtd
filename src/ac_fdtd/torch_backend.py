"""The same scheme in PyTorch, to be checked against the NumPy reference rather than trusted.

Why this should win, and by how much
------------------------------------
A 3D FDTD step is about ten passes over four arrays and roughly one arithmetic operation per
byte moved. That makes it **memory-bandwidth-bound**, and bandwidth is exactly what a GPU has
more of. Measured on this machine with a plain fused add over 16.8 M elements: 306 GB/s on the
CPU through PyTorch's threads, 727 GB/s on the MPS device. So the ceiling is a factor of about
2.4 for the GPU over the threaded CPU, and single precision doubles both by halving the traffic.

That is the opposite regime from the companion `plate-fdtd` project, where the same framework
was found to be *kernel-launch bound* — the arrays there were small enough that dispatching an
operation cost more than performing it. Here the crossover is a property of the grid: below a
few hundred thousand cells the launches dominate and NumPy can win outright; above a few
million the hardware's bandwidth is all that matters. The benchmark measures where that happens
instead of asserting it.

Precision
---------
**MPS does not support float64 at all.** The GPU path is therefore single precision, and single
precision is not free: this scheme accumulates round-off over 10^4 to 10^5 steps for a room
impulse response. What that costs is measured against the double-precision reference rather
than assumed, and the answer is in `PROGRESS.md`.

Sharing with the reference
--------------------------
Everything that decides *what* the scheme does — wall coefficients, layer profiles, relaxation
strengths, the time step — is computed by the same shared functions the NumPy backend uses.
Only the ten lines that move numbers are written twice. That is the part parity tests can
police; a second copy of the physics would not be.

Membranes
---------
Their drivers are Python objects on the host, so each step has to wait for the device once, to copy
the pressures against the membranes back. That gives up the queue a GPU works from: on a small grid
the wait is most of the step. It is one wait per step however many membranes there are. The force is
then summed by the :func:`~ac_fdtd.membrane.membrane_force` of the references, not on the device, so
equal pressures give an equal force.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import torch

from .air import AirAbsorption
from .boundaries import (
    AbsorbingLayer,
    WallAdmittances,
    edge_slabs,
    layer_factors,
    wall_update_coefficients,
)
from .grid import Grid, max_stable_time_step
from .inputs import signal_samples, solid_mask
from .medium import AIR, Medium
from .membrane import MembraneDriver, MembraneFaces, MembraneRecord, membrane_force
from .recordings import channel_of_chunks, table_of_chunks
from .scheme import AcousticFDTD

__all__ = ["TorchAcousticFDTD", "available_devices", "synchronize"]

_AXES = (0, 1, 2)


def available_devices() -> tuple[str, ...]:
    """Devices this machine can actually run on, best last."""
    devices = ["cpu"]
    if torch.backends.mps.is_available():
        devices.append("mps")
    if torch.cuda.is_available():
        devices.append("cuda")
    return tuple(devices)


def synchronize(device: str) -> None:
    """Wait for queued work to finish. Timing anything on a GPU without this measures nothing."""
    if device.startswith("mps"):
        torch.mps.synchronize()
    elif device.startswith("cuda"):
        torch.cuda.synchronize()


def _upper(axis: int) -> tuple[slice, ...]:
    return tuple(slice(1, None) if a == axis else slice(None) for a in _AXES)


def _lower(axis: int) -> tuple[slice, ...]:
    return tuple(slice(None, -1) if a == axis else slice(None) for a in _AXES)


def _interior_faces(axis: int) -> tuple[slice, ...]:
    return tuple(slice(1, -1) if a == axis else slice(None) for a in _AXES)


class TorchAcousticFDTD:
    """The staggered pressure–velocity scheme on a PyTorch device.

    Operation for operation the same as :class:`~ac_fdtd.scheme.AcousticFDTD`, including the
    ``(p^n, v^{n-1/2})`` state pairing and the rule that wall velocity planes are never written
    to. Differences from the reference are bugs, and the parity tests say so.

    Args:
        grid: Geometry and spacing.
        medium: Fluid properties.
        courant: Fraction of the stability limit.
        device: ``"cpu"``, ``"mps"`` or ``"cuda"``.
        dtype: ``torch.float32`` or ``torch.float64``. MPS supports only the former.
        walls: Wall admittances. Default rigid.
        absorbing_layer: Graded matched layer, for free field.
        air_absorption: Atmospheric conditions, or ``None`` for lossless air.
        rigid_cells: Boolean mask of solid cells, a NumPy array of grid shape, as in the reference.
            It takes 4 bytes per cell on the device, and one on the host.
    """

    def __init__(
        self,
        grid: Grid,
        medium: Medium = AIR,
        courant: float = 1.0,
        device: str = "cpu",
        dtype: torch.dtype = torch.float32,
        walls: WallAdmittances | None = None,
        absorbing_layer: AbsorbingLayer | None = None,
        air_absorption: AirAbsorption | None = None,
        rigid_cells: np.ndarray | None = None,
    ) -> None:
        if not 0.0 < courant <= 1.0:
            raise ValueError(f"courant must be in (0, 1], got {courant}")
        if device.startswith("mps") and dtype == torch.float64:
            raise ValueError(
                "MPS has no float64 support at all, so the GPU path is single precision. "
                "Use device='cpu' for double, and see PROGRESS.md for what fp32 costs here."
            )

        self.grid = grid
        self.medium = medium
        self.courant = courant
        self.walls = walls or WallAdmittances()
        self.absorbing_layer = absorbing_layer
        self.air_absorption = air_absorption
        self.device = device
        self.dtype = dtype
        self.dt = courant * max_stable_time_step(grid.dx, medium.sound_speed)
        self.step_index = 0

        options = {"device": device, "dtype": dtype}
        self.p = torch.zeros(grid.shape, **options)
        self.velocity = [torch.zeros(grid.velocity_shape(axis), **options) for axis in _AXES]

        self._velocity_coefficient = self.dt / (medium.density * grid.dx)
        self._pressure_coefficient = medium.density * medium.sound_speed**2 * self.dt / grid.dx
        self._source_coefficient = medium.density * medium.sound_speed**2 * self.dt

        self._divergence = torch.empty(grid.shape, **options)
        self._scratch = torch.empty(grid.shape, **options)

        self._sources: list[tuple[int, torch.Tensor]] = []
        self._receiver_indices: list[int] = []
        self._recordings: list[torch.Tensor] = []  # one per run, of all the receivers there were

        indices, coefficient = wall_update_coefficients(grid, medium, self.dt, self.walls)
        self._wall_indices = torch.as_tensor(indices, device=device, dtype=torch.long)
        self._wall_from_updated = torch.as_tensor(1.0 / (1.0 + coefficient), **options)
        self._wall_from_previous = torch.as_tensor(coefficient / (1.0 + coefficient), **options)

        self._relaxation: list[tuple[torch.Tensor, float, float, float]] = []
        self._relaxation_scratch: torch.Tensor | None = None
        if air_absorption is not None:
            processes = air_absorption.processes(medium.sound_speed, self.dt)
            relaxed_speed_squared = medium.sound_speed**2 / (
                1.0 + sum(process.strength for process in processes)
            )
            for process in processes:
                decay = math.exp(-self.dt / process.relaxation_time)
                mean_weight = (process.relaxation_time / self.dt) * (1.0 - decay)
                self._relaxation.append(
                    (
                        torch.zeros(grid.shape, **options),
                        decay,
                        self.dt * mean_weight,
                        medium.density * relaxed_speed_squared * process.strength / grid.dx,
                    )
                )
            self._relaxation_scratch = torch.empty(grid.shape, **options)
        # NumPy floats, as in the reference: Python's sum() corrects the rounding of its own floats
        # and not of these, and that last digit is the difference between equal and nearly equal.
        self._relaxation_target_scale = float(
            self.dt * sum(np.float64(gain) for _, _, _, gain in self._relaxation)
        )

        self._pressure_damping = []
        self._velocity_damping = [[] for _ in _AXES]
        if absorbing_layer is not None:
            pressure_factors, velocity_factors = layer_factors(
                grid, medium, self.dt, absorbing_layer
            )

            def to_tensor(slabs):
                return [(index, torch.as_tensor(factor, **options)) for index, factor in slabs]

            self._pressure_damping = [
                slab
                for axis in _AXES
                for slab in to_tensor(edge_slabs(pressure_factors[axis], axis))
            ]
            for component in _AXES:
                self._velocity_damping[component] = [
                    slab
                    for axis in _AXES
                    for slab in to_tensor(edge_slabs(velocity_factors[component][axis], axis))
                ]

        # Solid cells: the reference's masks. The host keeps one copy, which add_membrane checks.
        self._rigid_cells: np.ndarray | None = None
        self._open: list[torch.Tensor] = []
        if rigid_cells is not None:
            rigid = solid_mask(rigid_cells, grid.shape)
            self._rigid_cells = rigid
            self._solid = torch.tensor(rigid, device=device)
            self._open = [
                ~(self._solid[_lower(axis)] | self._solid[_upper(axis)]) for axis in _AXES
            ]

        # Membranes, as in the reference. On the device: the cells against all of them, one after
        # the other, and the moving faces of each. ``_gathered`` is where each one's pressures are
        # in the small vector that comes back to the host.
        self._membranes: list[tuple[MembraneFaces, MembraneDriver, list[tuple]]] = []
        self._membrane_cells = torch.empty(0, device=device, dtype=torch.long)
        self._membrane_faces: list[torch.Tensor] = []
        self._gathered: list[MembraneFaces] = []

    @property
    def sample_rate(self) -> float:
        return 1.0 / self.dt

    @property
    def time(self) -> float:
        return self.step_index * self.dt

    def add_volume_source(self, point: tuple[float, float, float], signal: np.ndarray) -> None:
        """Inject a volume-velocity source, as in the reference backend.

        The signal is moved to the device once rather than sampled from the host each step: a
        scalar crossing the bus per step would serialise the whole run against it.
        """
        flat = int(np.ravel_multi_index(self.grid.cell_index(point), self.grid.shape))
        # In the precision of the field on the host already: what is finite there stays so.
        samples = signal_samples(signal, np.dtype(str(self.dtype).removeprefix("torch.")))
        self._sources.append((flat, torch.as_tensor(samples, device=self.device)))

    def add_membrane(self, faces: MembraneFaces, driver: MembraneDriver) -> int:
        """As :meth:`ac_fdtd.scheme.AcousticFDTD.add_membrane`, above all in this: **the driver must
        have been built with** ``dt=solver.dt``.

        The device is then waited for once per step; see the module's notes.
        """
        # The checks and the bookkeeping are the reference's own code: it reads the grid, medium,
        # dt, mask and membrane list, which this object has under the same names.
        number = AcousticFDTD.add_membrane(self, faces, driver)
        start, middle = self._membrane_cells.numel(), faces.front.size
        cells = torch.as_tensor(np.concatenate([faces.front, faces.back]), device=self.device)
        self._membrane_cells = torch.cat((self._membrane_cells, cells))
        self._membrane_faces.append(torch.as_tensor(faces.faces, device=self.device))
        place = start + np.arange(cells.numel())
        self._gathered.append(dataclasses.replace(faces, front=place[:middle], back=place[middle:]))
        return number

    def recorded_membrane(self, membrane: int) -> MembraneRecord:
        """Force, velocity and driver channels of a membrane, one sample per step."""
        return AcousticFDTD.recorded_membrane(self, membrane)

    def add_pressure_receiver(self, point: tuple[float, float, float]) -> int:
        """Record pressure at ``point``. Samples stay on the device until :meth:`recorded_pressure`.

        Reading one value per step back to the host would force a synchronisation every step and
        throw away everything the device was gaining.
        """
        self._receiver_indices.append(
            int(np.ravel_multi_index(self.grid.cell_index(point), self.grid.shape))
        )
        return len(self._receiver_indices) - 1

    @property
    def recorded_pressure(self) -> np.ndarray:
        """Everything the receivers have recorded, as ``(channel, sample)`` on the host.

        Raises:
            ValueError: If they were added at different steps: :meth:`pressure_recording` reads one.
        """
        count = len(self._receiver_indices)
        if self._recordings and all(len(chunk) == count for chunk in self._recordings):
            # Joined on the device, to cross to the host once.
            self._recordings = [torch.cat(self._recordings, dim=1)]
        return table_of_chunks(self._on_host(), count, np.float64, "pressure")

    def pressure_recording(self, channel: int) -> np.ndarray:
        """What one receiver has recorded since it was added."""
        count = len(self._receiver_indices)
        return channel_of_chunks(self._on_host(), count, channel, np.float64)

    def _on_host(self) -> list[np.ndarray]:
        return [chunk.detach().cpu().numpy() for chunk in self._recordings]

    def run(self, n_steps: int) -> None:
        """Advance ``n_steps``, making room for the recordings once rather than per step."""
        receivers = len(self._receiver_indices)
        recording = torch.zeros((receivers, max(n_steps, 0)), device=self.device, dtype=self.dtype)
        indices = torch.as_tensor(self._receiver_indices, device=self.device, dtype=torch.long)
        done = 0
        try:
            for _ in range(n_steps):
                self._step()
                if receivers:
                    recording[:, done] = self.p.view(-1)[indices]
                done += 1
        finally:
            # A driver that raised, or Ctrl-C: without the samples that were never computed.
            if receivers and done:
                self._recordings.append(recording[:, :done])

    def step(self) -> None:
        """Advance one time step, recorded like the others."""
        self.run(1)

    def _step(self) -> None:
        """One time step of the fields, preserving the ``(p^n, v^{n-1/2})`` pairing."""
        # The reference asks the drivers after its velocity update. Before it p^n is the same, and a
        # driver that raises leaves the fields on a whole step.
        membrane_velocities = self._ask_drivers() if self._membranes else []
        self._update_velocity()
        for axis in _AXES:
            self._damp(self.velocity[axis], self._velocity_damping[axis])
        if self._rigid_cells is not None:
            for axis in _AXES:
                self.velocity[axis][_interior_faces(axis)] *= self._open[axis]
        for (faces, _, _), index, velocity in zip(
            self._membranes, self._membrane_faces, membrane_velocities, strict=True
        ):
            self.velocity[faces.axis].view(-1)[index] = faces.normal_sign * velocity
        self._update_pressure()
        self._damp(self.p, self._pressure_damping)
        self._inject_sources()
        if self._rigid_cells is not None:
            # For a source inside a solid, or a membrane more than one cell thick.
            self.p.masked_fill_(self._solid, 0.0)
        self.step_index += 1

    def _ask_drivers(self) -> list[float]:
        """Hand each driver its ``F^n``, and return the ``u^{n+1/2}`` they answer."""
        pressures = self.p.view(-1)[self._membrane_cells].cpu().numpy()  # the wait for the device
        velocities = []
        for (_, driver, samples), gathered in zip(self._membranes, self._gathered, strict=True):
            force = membrane_force(pressures, gathered)
            velocity = float(driver.step(force))
            velocities.append(velocity)
            record = getattr(driver, "record", None)
            samples.append((force, velocity, dict(record()) if record is not None else {}))
        return velocities

    @staticmethod
    def _damp(field: torch.Tensor, slabs) -> None:
        for index, factor in slabs:
            field[index] *= factor

    def _update_velocity(self) -> None:
        for axis in _AXES:
            self.velocity[axis][_interior_faces(axis)] -= self._velocity_coefficient * (
                self.p[_upper(axis)] - self.p[_lower(axis)]
            )

    def _update_pressure(self) -> None:
        flat = self.p.view(-1)
        previous_at_walls = flat[self._wall_indices].clone() if self._wall_indices.numel() else None

        divergence = self._divergence
        torch.sub(self.velocity[0][_upper(0)], self.velocity[0][_lower(0)], out=divergence)
        for axis in (1, 2):
            component = self.velocity[axis]
            torch.sub(component[_upper(axis)], component[_lower(axis)], out=self._scratch)
            divergence += self._scratch

        self._advance_relaxation(divergence)

        divergence *= self._pressure_coefficient
        self.p -= divergence

        if previous_at_walls is not None:
            flat[self._wall_indices] = (
                flat[self._wall_indices] * self._wall_from_updated
                - previous_at_walls * self._wall_from_previous
            )

    def _advance_relaxation(self, divergence: torch.Tensor) -> None:
        target = self._scratch
        offset = self._relaxation_scratch
        for state, decay, mean_weight, gain in self._relaxation:
            torch.mul(divergence, gain, out=target)
            torch.sub(state, target, out=offset)

            torch.mul(offset, decay, out=state)
            state += target

            torch.mul(offset, mean_weight, out=offset)
            self.p += offset

        if self._relaxation:
            torch.mul(divergence, self._relaxation_target_scale, out=target)
            self.p += target

    def _inject_sources(self) -> None:
        flat = self.p.view(-1)
        for index, signal in self._sources:
            if self.step_index < signal.shape[0]:
                flat[index] += self._source_coefficient * signal[self.step_index]

    def energy(self) -> float:
        """Total acoustic energy, in joules, for the stored ``(p^n, v^{n-1/2})`` pairing.

        The energy of the air: as in the reference, the faces of a membrane are left out.
        """
        medium = self.medium
        cell_volume = self.grid.dx**3

        potential = float(torch.sum(self.p * self.p)) / (
            2.0 * medium.density * medium.sound_speed**2
        )

        kinetic = 0.0
        coupling = 0.0
        for axis in _AXES:
            component = self.velocity[axis]
            moving = [
                index
                for (faces, _, _), index in zip(self._membranes, self._membrane_faces, strict=True)
                if faces.axis == axis
            ]
            if moving:
                component = component.clone()
                component.view(-1)[torch.cat(moving)] = 0.0
            kinetic += 0.5 * medium.density * float(torch.sum(component * component))
            gradient = (self.p[_upper(axis)] - self.p[_lower(axis)]) / self.grid.dx
            coupling += float(torch.sum(component[_interior_faces(axis)] * gradient))

        return cell_volume * (potential + kinetic - 0.5 * self.dt * coupling)

    def synchronize(self) -> None:
        """Wait for the device to finish. Needed before timing, never needed for correctness."""
        synchronize(self.device)
