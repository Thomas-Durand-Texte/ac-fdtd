# Room Impulse Responses from First Principles

**A 3D finite-difference time-domain solver for linear acoustics** — a staggered
pressure–velocity scheme with locally reacting walls, an absorbing layer for free field, and
ISO 9613-1 air absorption, validated at every step against cases where an exact answer exists,
and then made fast enough to be useful.

![A pulse crossing a room](docs/figures/wavefront.svg)

*Four snapshots of a horizontal slice through the source in a 4 × 3 × 2.5 m room, on a common
colour scale so the decay between panels is visible; the first is clipped, by the factor given
in its title. Blue is rarefaction, orange compression. The expanding wavefront, the first
reflections arriving from each wall, and by 28 ms an interference pattern that is the beginning
of a reverberant field.*

---

## What it does

- **Rooms.** Rectangular geometry, walls specified by absorption coefficient or admittance,
  from rigid to impedance-matched, and rigid obstacles of any staircased shape as a mask of
  solid cells.
- **Free field.** A graded matched layer, with its reflection measured rather than assumed;
  and on the pressure-only schemes a CFS-CPML: 24 cells of it leave less than −45 dB of a pulse
  sent in all directions, corners included (measured in 2D).
- **Air.** The full ISO 9613-1 attenuation — classical losses plus oxygen and nitrogen
  relaxation — as a property of the medium, parameterised by temperature, humidity and pressure.
- **Output.** Band-limited excitation, deconvolution, receivers, wav export at 48 kHz, and the
  usual room-acoustics parameters: Schroeder decay, TR20/TR30, EDT, C50, over the whole
  response or in an octave band.
- **Two dimensions.** A 2D peer of the scheme with the same walls, layer, air and energy
  identity, for plane problems and quick studies.
- **Speed.** Three interchangeable backends — NumPy (reference), PyTorch (CPU/MPS/CUDA), and a
  compiled C loop (2D: NumPy and C) — plus a pressure-only variant in half the memory and two to
  three times faster again.

```python
from ac_fdtd import Room, simulate_impulse_response, write_wav

room = Room(dimensions=(5.0, 4.0, 3.0), absorption=0.15)
response = simulate_impulse_response(
    room,
    source=(1.0, 1.0, 1.2),
    receivers=[(3.5, 2.5, 1.4)],
    max_frequency=1000.0,
)
write_wav("room.wav", response.signals, response.sample_rate)
```

```bash
uv sync --extra dev && uv run pytest      # 750+ tests
uv sync --extra torch                     # optional GPU path; the C one needs only a compiler
```

### A scene in a file

A simulation can also be written in JSON and run with no code: objects of simple shapes, sources,
speakers whose cone the air pushes back, microphones, in a room or in open air.

```json
{
  "schema": "ac-fdtd-scene/1",
  "name": "woofer-on-the-floor",
  "domain": { "size_m": [1.2, 0.9, 0.8], "boundary": "open",
              "open_faces": ["-x", "+x", "-y", "+y", "+z"], "wall_absorption": 0.1 },
  "grid": { "f_max_hz": 1500, "dx_m": 0.025 },
  "run": { "duration_s": 0.02 },
  "objects": [
    { "id": "cabinet", "type": "box", "wall_m": 0.025, "absorption": 0.05,
      "min_m": [0.2, 0.3, 0.1], "max_m": [0.5, 0.6, 0.5] }
  ],
  "speakers": [
    { "id": "woofer",
      "membrane": { "host": "cabinet", "face": "+x", "centre_m": [0.45, 0.3], "rect_m": [0.15, 0.15] },
      "drive": { "kind": "velocity",
                 "input": { "waveform": "gaussian_pulse", "amplitude_m_s": 0.1, "f_max_hz": 1500 } } }
  ],
  "mics": [ { "id": "front", "position_m": [1.0, 0.45, 0.3] } ]
}
```

```bash
uv run ac-fdtd scene check scene.json     # can it run here? memory, time, mistakes
uv run ac-fdtd scene run scene.json       # checks again, then runs it: results in runs/
uv run ac-fdtd scene results runs/woofer-on-the-floor/<run>
uv run ac-fdtd scene schema               # an example with every field explained
```

`check` estimates the memory before anything is allocated and refuses a scene too large for the
machine; the limits can be set in `~/.config/ac-fdtd/limits.toml`. `run` stops at a warning unless it
gets `--force`. `scene status <run>` follows a run from another terminal, and Ctrl-C stops it and
keeps the results so far. Every command takes `--json`.

A round membrane (`disc_radius_m`) is flat, or a cone with `cone_depth_m`, a dome with `dome_radius_m` and
`dome_depth_m`, or both. It moves as one rigid piece.

Instead of a velocity, a speaker can have a driver that the air loads: a mass on a spring is built
in, and other packages can add theirs through the entry points `ac_fdtd.drivers`.

From Python: `load_scene`, `check`, `run` and `load_results` in `ac_fdtd.scene`.

---

## Does it work?

Every claim below is a measurement, reproducible by one script in `scripts/`. The full log,
with conditions and figures, is in [`PROGRESS.md`](PROGRESS.md).

| What is checked | Against | Result |
| --- | --- | --- |
| Energy conservation, lossless rigid box | exact identity | **4.4e-16** over 4000 steps |
| A single mode stays a single mode | exact discrete eigenmode | **1.3e-13** over 3000 steps |
| Modal frequencies of a rigid box | closed form | second order, **4.0×** per halving of `dx` |
| Free-field monopole | spherical Green's function | **0.21 %** at 61 points/wavelength |
| Wall reflection coefficient | `(1−ξ)/(1+ξ)` | within **0.005** of theory |
| Air absorption | ISO 9613-1, 20–80 % RH | within **1.2 %** above 20 points/wavelength |
| Piston in a wall | Rayleigh's integral | **0.2–0.7 %** at 5 mm |
| Loudspeaker in a closed box | Thiele-Small formulas | `fc` and `Qtc` within **1.5 %** at 5 mm |
| Same loudspeaker, coil shorted | energy can only fall | **no rise** over 2 s |
| Reverberation time (TR30) | Sabine and Eyring | **4–8 %** of Eyring above the Schroeder frequency |

The last row is the only one whose reference is not exact, and it is the interesting one: below
the Schroeder frequency the simulation departs from Sabine by 29 %, **which is the correct
answer**. A small room there is a handful of separately decaying modes rather than a diffuse
field, and Sabine's derivation does not apply. Agreement in that band would have meant the code
was reproducing the formula instead of the physics.

![Reverberation time against Sabine and Eyring](docs/figures/m4_reverberation.svg)

*Left: the impulse response itself — direct sound, early reflections, decay. Centre:
backward-integrated energy decay in three octave bands, with the two fit ranges shaded: TR20 is
fitted from −5 to −25 dB, TR30 from −5 to −35. Right: reverberation time per octave band,
measured (TR30 solid, TR20 dotted, error bars over eight source–receiver pairs) against Sabine
and Eyring. The shaded region is below the Schroeder frequency — the frequency above which modes
overlap enough for statistical theory to mean anything.*

---

## Three findings worth the read

### 1. The half time step between pressure and velocity is not an implementation detail

![The staggered grid in space and time](docs/figures/staggering.svg)

*Left: where each field lives in space — pressure at cell centres, each velocity component on
the faces it flows through, which is what puts a rigid wall exactly on the boundary plane.
Right: where each lives in time. Pressure is known at whole steps and velocity at half steps;
one step updates velocity from the pressure gradient, then pressure from the velocity
divergence. The ringed pair is what the solver holds at any moment.*

The two fields are never known at the same instant, so anything combining them — energy,
intensity, a boundary condition — has to name one. Getting it wrong does not blow up; it quietly
biases the result by O(dt).

That discipline pays for itself through the **energy identity**. With rigid walls the discrete
divergence and gradient are exact negative adjoints, so the discrete energy is conserved
*exactly* — and it caught sign errors, off-by-one slices and mistimed boundary updates that
showed up nowhere else. The same run scored with the naive `p² + v²` energy oscillates by 7.7 %
instead: not a worse diagnostic, but no diagnostic at all.

The absorbing wall is the same idea applied twice. Imposing `v = Y p` directly is off by half a
step, and the sign of that error decides whether the wall gains or loses energy — which is the
usual reason FDTD boundaries go unstable. Centring it in time gives an implicit condition that
still solves in closed form within a single cell, and edges and corners then need no special
case at all: the coefficients simply add.

### 2. The compiled CPU loop beats the GPU — because of bytes moved, not bandwidth

| grid | NumPy fp64 | Torch CPU fp32 | Torch MPS fp32 | C fp32 | C fp32, pressure-only |
| --- | --- | --- | --- | --- | --- |
| 64³ | 0.21 | 0.18 | 0.89 | 1.07 | 2.86 |
| 256³ | 0.20 | 1.43 | 2.86 | **4.06** | **19.3** |
| 384³ | 0.21 | 1.75 | 2.84 | **4.20** | **18.6** |

Billions of cell-updates per second on an M2 Ultra, from a single run of
`scripts/backend_benchmark.py` (about 10 % run-to-run variance). MPS has more than twice the
CPU's streaming bandwidth — 710 against 333 GB/s, measured rather than quoted — and loses
anyway. PyTorch on the CPU runs at nearly the streaming
ceiling — about as efficient per byte as the machine gets — and still loses by 2×, because a
step written as whole-array operations moves about forty passes over memory where a fused loop
moves 48 bytes per cell.

Eliminating velocity entirely (the second-order wave equation on pressure alone) removes half
the fields. It reproduces the pressure–velocity scheme to round-off — the two are algebraically
the same scheme — and halves the memory. With rigid walls only, as in the column above, it was
**five times faster again**, at 87 % of the machine's streaming bandwidth. A more recent
measurement gives **2.5–3.1×**, rising with grid size: that is the figure to count on.

So the order of operations for speed is: **fix the resolution, fuse the loop, then choose the
device.** Not the order the hardware specifications suggest.

### 3. The expensive decision is the resolution, and "ten points per wavelength" has a number

![Dispersion](docs/figures/m7_dispersion.svg)

*Left: phase velocity error against grid resolution for three propagation directions. The axes
are the worst case; the body diagonal is exact, so it has no error to plot and is drawn along
the bottom of the frame and labelled. The dashed line is an `n⁻²` slope through the axis curve.
Centre: the same error over an octant of propagation directions at ten points per wavelength —
largest along the axes (marked), zero at the body diagonal (marked). Right: the design rule —
resolution needed to hold the error below a target, for three Courant numbers.*

The scheme's dispersion relation is closed-form, so this costs nothing to compute. At the
stability limit the scheme is **exact along the body diagonal** — not small, zero, at every
resolution — while the axes are the worst case. Ten points per wavelength buys 1.1 % phase
velocity error; 1 % costs 10.5 points.

That also settles the **Courant number** — the time step as a fraction of the largest stable
one, `C = c · dt · √3 / dx` in three dimensions, so `C = 1` sits exactly at the stability limit.
Backing off from it looks like prudence and is not: it breaks the cancellation that makes the
body diagonal exact, and then needs 60 % more cells *and* twice the steps for the same accuracy.
Three times the run time to be more careful, spent on being less accurate.

Since cost scales as the fourth power of bandwidth, this is the highest-leverage number in the
project — halving the required resolution is worth 16× in run time, more than the spread
between the fastest and slowest backend.

**What a room costs** — 5 × 4 × 3 m, one second of impulse response:

| bandwidth | cells | memory | NumPy | Torch MPS | C fp32 | pressure-only |
| --- | --- | --- | --- | --- | --- | --- |
| 1 kHz | 1.7 M | 48 MB | 163 s | 14 s | 15 s | 3 s |
| 2 kHz | 13.8 M | 0.4 GB | 42 min | 3 min | 2 min | **27 s** |
| 4 kHz | 110 M | 2.9 GB | 10.8 h | 47 min | 32 min | **7 min** |
| 8 kHz | 885 M | 23 GB | 173 h | 12.6 h | 8.5 h | **1.9 h** |

The pressure-only column comes from the first measurement above. On the more recent one, expect it
to be two to three times faster than the C fp32 column rather than five.

---

## Layout

```
src/ac_fdtd/
  scheme.py       the reference solver, and the module docstring worth reading first
  boundaries.py   walls and the absorbing layer
  air.py          ISO 9613-1, and the relaxing medium that has its attenuation
  scalar.py       the pressure-only reference, the same scheme in two arrays
  cpml.py         the CFS-CPML open boundary of the pressure-only schemes
  dispersion.py   what the grid does to the speed of sound
  scene/          simulations in JSON: read, checked, run, results on disk
  geometry.py     shapes in metres to solid cells and membranes
  membrane.py     cones that the air pushes back
  inputs.py       signals, masks and faces, checked and copied
  recordings.py   what the receivers have recorded
  cli.py          the ac-fdtd command
  room.py         the short path: a room, a source, an impulse response
  metrics.py      Schroeder, TR20/TR30, EDT, C50, Sabine, Eyring
  *2d.py          the 2D peers: scheme2d, scalar2d, boundaries2d, cpml2d, grid2d, analytic2d
  torch_backend.py · c_backend.py · c/acfdtd.c
scripts/          one per study; each regenerates its own figure
tests/            750+ tests, including cross-backend parity
```

| Document | What it is |
| --- | --- |
| [`PLAN.md`](PLAN.md) | Scope, physics, and the validation ladder |
| [`PROGRESS.md`](PROGRESS.md) | The measured log: every result with its conditions |
| [`STATUS.md`](STATUS.md) | Where the project stands and what is next |

## Licence

MIT.
