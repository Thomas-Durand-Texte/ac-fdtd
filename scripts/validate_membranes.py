"""M9 — does a membrane in the grid behave like a loudspeaker?

Three questions, each with an answer known from elsewhere:

1. **Piston in a wall.** Its velocity is imposed. The pressure in front must be Rayleigh's integral,
   ``p = rho / (2 pi) * sum over the piston of a(t - r/c) / r dS``, exact for any flat piston in an
   infinite rigid wall. The sum is over the very faces of the grid's staircased disc, so nothing is
   left to blame on its shape.
2. **Closed box.** A voltage drives a loudspeaker model whose box and air are the grid's. Its
   resonance ``fc`` and damping ``Qtc`` must be those of the Thiele-Small formulas.
3. **Shorted coil.** A clap in a closed room without losses, and the same loudspeaker with no
   voltage. It can only take energy. The same run with the force one step late is the control: that
   error must be seen, or the check means nothing.

2 and 3 need the package ac-loudspeaker. The scenes are in ``scripts/scenes``.

Run::

    uv run --with-editable ../ac-loudspeaker python scripts/validate_membranes.py --plan
    uv run --with-editable ../ac-loudspeaker python scripts/validate_membranes.py

The first only says what each run costs. The second goes on where a stopped one left off: a run of
the piston or the box that is complete in ``runs/validation`` is read again. For one part alone, add
``piston``, ``box`` or ``coil``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import plotstyle  # noqa: E402

from ac_fdtd.scene import (  # noqa: E402
    Results,
    RunState,
    Scene,
    check,
    load_results,
    load_scene,
    run,
)
from ac_fdtd.scene.checks import Estimate, build_scene_geometry  # noqa: E402
from ac_fdtd.scene.running import make_solver  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SCENES = ROOT / "scripts" / "scenes"
RUNS = ROOT / "runs" / "validation"
FIGURE_PATH = ROOT / "docs" / "figures" / "m9_membranes.svg"

# Every length of a scene is a multiple of its coarsest dx, so that only the disc changes with dx.
PISTON_DX = (0.02, 0.01, 0.005)
BOX_DX = (0.02, 0.01, 0.005)
COIL_DX = (0.02, 0.01)

#: Metres of absorbing layer around the piston, whatever dx (at most 64 cells): one of 20 cells gets
#: too thin for the low end of the pulse when dx falls, and its echo (2 to 4 % at 10 mm) hides the
#: error of the grid.
#: The box does not need it: fc moves by 0.02 % from 3 to 24 cells.
PISTON_LAYER = 0.32

#: What a pass is. The piston's error is that of the grid, and must fall with dx. The formulas of
#: the box take its air as a spring and the cone as if in a wall: they are good to a few per cent.
PISTON_ERROR = 0.01
FC_ERROR, QTC_ERROR = 0.03, 0.05
#: Over the initial energy. In a trial of 0.6 s the energy never rose, and the control by 1e-3.
ENERGY_RISE = 1e-6

#: Where the box's impedance is fitted: around fc, far below the first mode of its air (610 Hz).
FIT_BAND = (40.0, 160.0)


def scene_at(name: str, dx: float) -> Scene:
    content = json.loads((SCENES / f"{name}.json").read_text(encoding="utf-8"))
    content["name"] += f"-{dx * 1e3:g}mm"
    content["grid"]["dx_m"] = dx
    if name == "baffled_piston":
        content["domain"]["cpml_cells"] = round(PISTON_LAYER / dx)
    return load_scene(content)


def results_of(scene: Scene) -> Results:
    """The results of a complete run of this very scene, made now if there is none."""
    for folder in sorted((RUNS / scene.name).glob(f"*-{scene.scene_hash[:8]}*"), reverse=True):
        try:
            results = load_results(folder)
        except FileNotFoundError:
            continue
        if results.status.state is RunState.DONE:
            print(f"{scene.name}: read from {folder.relative_to(ROOT)}")
            return results
    print(f"{scene.name}: running")
    result = run(scene, RUNS, echo=lambda line: print(f"  {line}"))
    if result.status.state is not RunState.DONE:
        sys.exit(f"{scene.name}: {result.status.state} {result.status.message}")
    return load_results(result.run_dir)


def verdict(passed: bool) -> str:
    return "PASS" if passed else "FAIL"


# -- 1. a piston in a wall -------------------------------------------------------------------------


def rayleigh(scene: Scene, results: Results, mic: str) -> np.ndarray:
    """The exact pressure at the centre of the cell where the microphone is."""
    signal = scene.speakers[0].drive.input
    dx, t = results.meta["dx"], results.mics[mic].t
    built = build_scene_geometry(scene, dx)
    faces = built.membranes[scene.speakers[0].id]
    # The front cells touch the piston with their lower x face.
    i, j, k = np.unravel_index(faces.front, built.grid.shape)
    (position,) = (entry.position_m for entry in scene.mics if entry.id == mic)
    cell = built.grid.cell_index(built.to_grid(position))
    distance = dx * np.sqrt((cell[0] + 0.5 - i) ** 2 + (cell[1] - j) ** 2.0 + (cell[2] - k) ** 2.0)
    # The derivative of the scene's Gaussian pulse: 40 dB down at f_max, centred 4 widths after 0.
    width = math.sqrt(math.log(100.0)) / (math.pi * signal.f_max_hz)
    late = (t[:, None] - distance[None, :] / scene.medium.sound_speed - 4.0 * width) / width
    acceleration = signal.amplitude * np.exp(-(late**2)) * -2.0 * late / width
    return scene.medium.density / (2.0 * math.pi) * dx**2 * (acceleration / distance).sum(axis=1)


def piston(ax_wave: plt.Axes, ax_error: plt.Axes) -> bool:
    errors: dict[str, list[float]] = {}
    for dx in PISTON_DX:
        scene = scene_at("baffled_piston", dx)
        results = results_of(scene)
        for name, mic in results.mics.items():
            exact = rayleigh(scene, results, name)
            errors.setdefault(name, []).append(
                float(np.sqrt(np.sum((mic.values - exact) ** 2) / np.sum(exact**2)))
            )
    t = results.mics["axis-far"].t * 1e3
    ax_wave.plot(t, rayleigh(scene, results, "axis-far"), color=plotstyle.INK, label="Rayleigh")
    ax_wave.plot(t, results.mics["axis-far"].values, "--", label=f"grid, {dx * 1e3:g} mm")
    ax_wave.set(title="Piston in a wall, on its axis", xlabel="time (ms)", ylabel="pressure (Pa)")
    ax_wave.legend()

    print("\nPiston in a wall: rms error against Rayleigh's integral")
    passed = True
    for (name, values), marker in zip(errors.items(), "osD", strict=True):
        good = values[-1] < PISTON_ERROR and all(np.diff(values) < 0)
        passed &= good
        shown = "  ".join(
            f"{dx * 1e3:g} mm {100 * error:.2f} %"
            for dx, error in zip(PISTON_DX, values, strict=True)
        )
        print(f"  {name:10} {shown}   {verdict(good)}")
        ax_error.loglog(
            1e3 * np.array(PISTON_DX), 100 * np.array(values), marker=marker, label=name
        )
    ax_error.set(title="Its error", xlabel="dx (mm)", ylabel="rms error (%)")
    ax_error.set_xticks([1e3 * dx for dx in PISTON_DX], [f"{1e3 * dx:g}" for dx in PISTON_DX])
    ax_error.minorticks_off()
    ax_error.set_yticks([0.1, 0.2, 0.5, 1, 2, 5], ["0.1", "0.2", "0.5", "1", "2", "5"])
    ax_error.legend()
    return passed


# -- 2. a closed box -------------------------------------------------------------------------------


def spectrum(t: np.ndarray, values: np.ndarray, frequencies: np.ndarray) -> np.ndarray:
    """At chosen frequencies, with the instants the samples really have."""
    return np.exp(-2j * np.pi * frequencies[:, None] * t[None, :]) @ values


def box(ax: plt.Axes) -> bool:
    from ac_loudspeaker import ClosedBox, Medium, Speaker, small_signal, syn165

    from ac_fdtd.scene.signals import sample_input

    frequencies = np.arange(FIT_BAND[0], FIT_BAND[1] + 0.5, 1.0)
    omega = 2.0 * np.pi * frequencies
    print("\nClosed box: SYN-165, against the Thiele-Small formulas")
    passed = True
    for dx in BOX_DX:
        scene = scene_at("closed_box", dx)
        results = results_of(scene)
        membrane = results.membranes["woofer"]
        built = build_scene_geometry(scene, dx)
        area = built.membranes["woofer"].area
        shape = scene.objects[0].shape
        volume = math.prod(hi - lo - 2.0 * shape.wall for lo, hi in shape.spans())

        # The formulas, for the cone the grid has: its staircased area, the same mass and motor.
        medium = Medium(rho=scene.medium.density, c=scene.medium.sound_speed)
        nominal = syn165()
        speaker = Speaker(nominal.Re, nominal.Mmd, nominal.Rms, area, nominal.curves)
        theory = small_signal(speaker, ClosedBox(Vb=volume), medium)

        # The grid's: from the voltage and the velocity alone. The motor's two equations give
        # V / U = Bl / ((Re + jw Le) Z + Bl^2), Z being all that opposes the cone, box included.
        volts = sample_input(scene.speakers[0].drive.input, membrane.t_force)
        ratio = spectrum(membrane.t_force, volts, frequencies) / spectrum(
            membrane.t_velocity, membrane.velocity, frequencies
        )
        bl, coil = theory["Bl0"], theory["Re"] + 1j * omega * theory["Le0"]
        impedance = (bl * ratio - bl**2) / coil
        # Z = R + jw M + K / jw around fc.
        (mass, minus_stiffness), *_ = np.linalg.lstsq(
            np.stack([omega, 1.0 / omega], axis=1), impedance.imag, rcond=None
        )
        stiffness = -minus_stiffness
        omega_c = math.sqrt(stiffness / mass)
        resistance = float(np.interp(omega_c, omega, impedance.real))
        fc = omega_c / (2.0 * math.pi)
        qtc = omega_c * mass / (resistance + bl**2 / theory["Re"])

        left = np.abs(membrane.velocity[-20:]).max() / np.abs(membrane.velocity).max()
        off_fc, off_qtc = fc / theory["fc"] - 1.0, qtc / theory["Qtc"] - 1.0
        good = abs(off_fc) < FC_ERROR and abs(off_qtc) < QTC_ERROR and left < 1e-3
        passed &= good
        air_spring = stiffness - theory["Kms0"]
        print(
            f"  {dx * 1e3:4g} mm  fc {fc:6.2f} Hz ({theory['fc']:.2f}, {100 * off_fc:+.2f} %)"
            f"  Qtc {qtc:.4f} ({theory['Qtc']:.4f}, {100 * off_qtc:+.2f} %)   {verdict(good)}\n"
            f"           cone {area * 1e4:.1f} cm2 for {nominal.Sd * 1e4:.1f}, box "
            f"{volume * 1e3:.2f} L, air spring {air_spring:.0f} N/m ({theory['Kab']:.0f}), "
            f"air mass {1e3 * (mass - theory['Mmd']):.2f} g ({1e3 * theory['Mmr']:.2f}), "
            f"motion left {left:.0e}"
        )

    # The finest grid. Admittance shows the resonance as a peak.
    z = theory["Rms"] + 1j * omega * theory["Mms"] + (theory["Kms0"] + theory["Kab"]) / (1j * omega)
    ax.plot(frequencies, 1e3 * bl / np.abs(coil * z + bl**2), color=plotstyle.INK, label="formulas")
    ax.plot(frequencies, 1e3 / np.abs(ratio), "--", label=f"grid, {dx * 1e3:g} mm")
    ax.set(
        title="Loudspeaker in a closed box",
        xlabel="frequency (Hz)",
        ylabel="cone velocity (mm/s/V)",
    )
    ax.legend()
    return passed


# -- 3. a shorted coil -----------------------------------------------------------------------------


class Late:
    """The control: a driver that gets the force one step late."""

    def __init__(self, driver) -> None:
        self.driver, self.force = driver, 0.0
        self.dt, self.moving_mass = driver.dt, driver.moving_mass

    def step(self, force: float) -> float:
        force, self.force = self.force, force
        return self.driver.step(force)


def energies(scene: Scene, estimate: Estimate, late: bool) -> tuple[np.ndarray, np.ndarray]:
    """Air, cone and coil together, in J, about 1000 times in the run, once the clap is over.

    Everything at the instant of the velocities: the driver's own state is there, and the air's
    pressure is taken as the product of the one before and the one after, its exact invariant.
    """
    solver, built = make_solver(scene, estimate)
    faces = built.membranes["woofer"]
    driver = solver._membranes[0][1]
    if late:
        solver._membranes[0] = (faces, Late(driver), [])
    speaker, medium = driver.speaker, scene.medium
    stiffness, inductance = float(speaker.Kms(0.0)), float(speaker.Le(0.0))
    cell = solver.grid.dx**3

    # The clap: 8 widths of its Gaussian.
    width = math.sqrt(math.log(100.0)) / (math.pi * scene.sources[0].input.f_max_hz)
    solver.run(math.ceil(8.0 * width / solver.dt))
    every = max(2, (estimate.steps - solver.step_index) // 1000)
    t, energy = [], []
    while solver.step_index + every <= estimate.steps:
        solver.run(every - 1)
        before = solver.p.copy()
        solver.run(1)
        kinetic = sum(float(np.sum(np.square(v, dtype=np.float64))) for v in solver.velocity)
        kinetic -= faces.faces.size * driver.v**2  # the membrane's faces are not air
        air = 0.5 * medium.density * kinetic
        air += float(np.sum(before * solver.p)) / (2.0 * medium.density * medium.sound_speed**2)
        moving = 0.5 * (speaker.Mmd * driver.v**2 + stiffness * driver.x**2)
        t.append((solver.step_index - 0.5) * solver.dt)
        energy.append(cell * air + moving + 0.5 * inductance * driver.i**2)
    return np.array(t), np.array(energy)


def rise(energy: np.ndarray) -> float:
    """The most the energy ever climbs above its lowest value so far, over the initial energy."""
    return float(np.max(energy - np.minimum.accumulate(energy)) / energy[0])


def coil(ax: plt.Axes) -> bool:
    print("\nShorted coil: the energy of a closed room can only fall")
    passed = True
    for dx in COIL_DX:
        scene = scene_at("shorted_coil", dx)
        report = check(scene)
        if not report.ok:
            sys.exit("\n".join(map(str, report.errors)))
        for late in (False, True) if dx == COIL_DX[0] else (False,):
            start = time.perf_counter()
            t, energy = energies(scene, report.estimate, late)
            climb = rise(energy)
            good = (climb > ENERGY_RISE) if late else (climb < ENERGY_RISE)
            passed &= good
            name = f"{dx * 1e3:g} mm" + (", force one step late" if late else "")
            print(
                f"  {name:28} highest rise {climb:.1e}, left after {t[-1]:.1f} s "
                f"{energy[-1] / energy[0]:.3g}   {verdict(good)}"
                f"{' (the control must rise)' if late else ''}"
                f"   [{time.perf_counter() - start:.0f} s]"
            )
            ax.plot(t, energy / energy[0], "--" if late else "-", label=name)
    ax.set(title="Shorted coil in a closed room", xlabel="time (s)", ylabel="energy (1 at first)")
    # The control grows several hundred times: whole, it would flatten the curves that matter.
    ax.set_ylim(0.0, 1.5)
    ax.legend()
    return passed


# -- all -------------------------------------------------------------------------------------------


def plan(parts: list[str]) -> None:
    scenes = {
        "piston": ("baffled_piston", PISTON_DX),
        "box": ("closed_box", BOX_DX),
        "coil": ("shorted_coil", COIL_DX),
    }
    print(f"{'run':24} {'cells':>12} {'steps':>8} {'memory':>8} {'check says':>11}")
    for part in parts:
        name, spacings = scenes[part]
        for dx in spacings:
            scene = scene_at(name, dx)
            report = check(scene)
            if report.estimate is None or report.errors:
                print(f"{scene.name:24} {report.status}: {'; '.join(map(str, report.errors))}")
                continue
            e = report.estimate
            print(
                f"{scene.name:24} {e.cells:12,} {e.steps:8,} {e.memory_bytes / 2**30:5.1f} GB "
                f"{e.time_s:9.0f} s"
            )
            for warning in report.warnings:
                print(f"  {warning}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Membranes against theory.")
    choices = ["piston", "box", "coil"]
    parser.add_argument("parts", nargs="*", metavar="PART", help=f"{', '.join(choices)}; all")
    parser.add_argument("--plan", action="store_true", help="say what each run costs, run nothing")
    arguments = parser.parse_args()
    parts = arguments.parts or choices
    if unknown := set(parts) - set(choices):
        parser.error(f"unknown part {', '.join(unknown)}: {', '.join(choices)}")
    if arguments.plan:
        plan(parts)
        return

    plotstyle.apply()
    figure, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    passed = []
    if "piston" in parts:
        passed.append(piston(axes[0, 0], axes[0, 1]))
    if "box" in parts:
        passed.append(box(axes[1, 0]))
    if "coil" in parts:
        passed.append(coil(axes[1, 1]))
    for ax in axes.flat:
        ax.set_visible(ax.has_data())
    # The committed figure has the three parts; a part alone is for looking at.
    path = FIGURE_PATH if set(parts) == set(choices) else RUNS / f"{'-'.join(parts)}.svg"
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, bbox_inches="tight")
    print(f"\n{verdict(all(passed))}, figure in {path.relative_to(ROOT)}")
    sys.exit(not all(passed))


if __name__ == "__main__":
    main()
