# Status

The stable state file: where the project is, what is known to work, what is not implemented,
and what to do next. [`PROGRESS.md`](PROGRESS.md) is the append-only log of what was measured
and when; this file is the current picture and gets rewritten.

**Last updated:** after the kernels for a browser. 1164 tests pass, 18 are skipped, `ruff` clean.

---

## What works

| Area | State |
| --- | --- |
| Scheme | Staggered pressure–velocity, 2nd order in space and time, Courant 1 by default; a 2D peer `AcousticFDTD2D` (Courant 1/√2) with the same walls, layer, air and exact energy identity |
| Geometry | Rectangular rooms; a grid rounds each axis to whole cells and reports what it built. The NumPy p–v references (`AcousticFDTD`, `AcousticFDTD2D`) and the pressure-only schemes also take a **rigid-cell mask** (`rigid_cells=…`): lossless interior obstacles of any staircased shape |
| Geometry builders | `ac_fdtd.geometry`: boxes, tubes, spheres, baffles and membranes in metres → the padded grid, the rigid-cell mask, the admittance of the absorbing surfaces, the membranes' faces and a report of what the staircase changed (`build_geometry`, `lattice_dx`). Axis-aligned, 3D. Refuses leaks, vanished walls and blocked membranes. A round membrane is flat, or a cone, a dome or both (`Disc(radius, cone_depth, dome_radius, dome_depth)`), made of steps and moving as one rigid piece |
| Scene files | `ac_fdtd.scene.load_scene`: a simulation in JSON (`ac-fdtd-scene/1`), open air or a room, with the absorption of its walls and objects → checked dataclasses, every mistake reported with its place and a hint. `ANNOTATED_EXAMPLE` shows every field. `check` then says if it can run here: what the solvers can do, dx, steps, memory (refused before anything is allocated if over the limits of `~/.config/ac-fdtd/limits.toml`), geometry, positions and drivers. `run` runs it under these limits, can be stopped, and writes its results in a folder that `load_results` reads. From a terminal: `ac-fdtd scene check, run, status, results, schema` |
| Walls | Rigid, locally reacting real admittance, impedance-matched; from an absorption coefficient or directly |
| Free field | Graded matched absorbing layer, any subset of the six faces |
| Air | ISO 9613-1: classical + O₂ + N₂ relaxation, from temperature / humidity / pressure |
| Membrane | A rigid piston through a wall of either 3D scheme (p–v, pressure-only), NumPy, C or (p–v only) Torch, prescribed or coupled to a driver model (`add_membrane`); the driver must be built with `dt=solver.dt`. Validated (M9, `scripts/validate_membranes.py`): at 5 mm, 0.7 % of Rayleigh's integral, and `fc` and `Qtc` in a closed box within 1.5 % of Thiele-Small; no energy gained over 2 s |
| Sources | Band-limited impulse, Gaussian pulse, soft volume source, deconvolution; prescribed (hard) pressure/velocity sources with a time window (`add_prescribed_source`, reference backend) |
| Receivers | Pressure probes on all backends; velocity probes on the reference |
| Analysis | Schroeder decay, TR20/TR30, EDT, C50, each in one octave band if asked (`centre=`), octave bands, Sabine/Eyring, Schroeder frequency |
| Export | Polyphase resampling and 32-bit float wav |
| Backends | NumPy (fp64), PyTorch (CPU/MPS/CUDA, fp32/fp64), C (pthreads, fp32/fp64); 2D has NumPy + a C kernel (`CAcousticFDTD2D`), no Torch yet |
| In a browser | The whole package under Pyodide, one thread: `python -m ac_fdtd.wasm_build FOLDER` makes the kernels beforehand, with clang and `wasm-ld`, no Emscripten. scipy is only needed for resampling and octave bands. Same results as on a Mac: fp32 bit for bit in 2D, fp64 to round-off |
| Variant | Pressure-only ("scalar", three-level) scheme: NumPy references **`ScalarFDTD2D`** / **`ScalarFDTD`** (3D) and a compiled **`CScalarFDTD2D`** — rigid + locally-reacting walls + rigid obstacles + volume sources + pressure & (reconstructed) velocity receivers, **bit-identical** to the p–v schemes, in **two cell arrays not 1+d** (measured −51% RAM in 3D, −33% in 2D). The C kernels are `CScalarFDTD2D` and `CScalarFDTD` |
| Open boundary | Both scalar schemes take a **CFS-CPML** (`AbsorbingBoundary` / `AbsorbingBoundary2D`) on any subset of walls: a true PML, measured −45 dB+ absorbing a pulse into the corners (all angles), far past the sponge layer and the locally-reacting wall (which saturates near −13 dB obliquely). Velocity + the memory fields live only in the boundary shell, so a closed room is still two arrays. A shallow tuned skin (`partial_skin`) is the same mechanism as an angle-robust partial absorber. Solid cells inside the shell are rigid, so a baffle can cross it (an `obstacle_admittance` does not act there). The layer must leave a cell inside along each axis that has one: a duct may be narrower than the layers at its ends are deep |

## What is deliberately not there

- **Non-rectangular geometry.** No cut cells, no unstructured meshes; staircasing only.
- **Frequency-dependent wall impedance.** Walls are a single real admittance. An IIR boundary
  fitted to octave-band absorption data is in `PLAN.md` and not implemented.
- **A true PML.** The matched sponge (−17 to −31 dB in a real 3D field) is still all the p–v
  scheme and the 3D path have. The 2D *pressure-only* scheme now has a CFS-CPML
  (`AbsorbingBoundary2D`, −45 dB+ at all angles including corners); porting it to the p–v form and
  to 3D is open.
- **Fourth order in space.** Analysed, not implemented — see below.
- **Moving sources or media, flow, temperature gradients.**
- **Auralisation.** This produces impulse responses; convolution and HRTF are someone else's job.

---

## What to do next, in value order

1. **Pressure-only ("scalar") backend — in progress.** The three-level boundary derivations are
   done and validated (see `docs/kernel_study/`): rigid, locally-reacting impedance walls
   (`(1+a)p^{n+1} = 2p^n − (1−a)p^{n−1} + λ²L_N`), rigid obstacles, and the difference-injected
   soft source. The NumPy references **`ScalarFDTD2D`** and **`ScalarFDTD`** (3D) have
   landed, bit-identical to the p–v schemes in two arrays not 1+d (measured −51% RAM in 3D; the
   compiled speed-up was 2–3× in earlier benchmarks, the older "5×" optimistic), both carrying the
   **CFS-CPML open boundary** (−45 dB+ at all angles including corners, plus a tunable
   `partial_skin` that beats the locally-reacting wall). The **compiled 2D kernel `CScalarFDTD2D`**
   (three-level walls + obstacles + volume sources + prescribed pressure/velocity sources (T007) +
   receivers) has landed too — bit-identical to
   the reference, 1.8–2.5× the p–v C kernel. The 3D `CScalarFDTD` now has the locally-reacting
   walls (T001), volume sources + pressure/velocity receivers (T002) and rigid obstacles (T003,
   `rigid_cells`), all bit-identical to `ScalarFDTD`. The CPML shell is in both C kernels (T004 2D,
   T005 3D: `absorbing_boundary`, shell-only slabs, bit-identical). Absorbing obstacles are in 3D
   too (T011 `ScalarFDTD`, T012 `CScalarFDTD`: `obstacle_admittance`, bit-identical). Still to do: adapter +
   auto-selection in the app. Air relaxation has landed in both NumPy references (T006: divergence rebuilt from the
   two pressure levels, +1 array/process, equal to the p–v scheme with air to ~1e-14; not yet with
   the CPML shell or prescribed pressure sources, nor in C); the matched sponge does not port — the
   CPML is its pressure-only replacement.

2. **Fourth order in space.** A further **6.8× fewer cell-updates** for the same 1 % phase
   error. The design is settled and written down: build the gradient with whatever stencils the
   boundary allows and *define* the divergence as its transpose, so the energy identity survives
   — a summation-by-parts construction, changing the pressure update in the three cells nearest
   each wall on each axis. Note what it does not buy: with a leapfrog time step the scheme stays
   second order overall; the constant improves by 2.8×, not the order.

3. **Frequency-dependent walls.** The single real admittance is the least realistic thing left
   in the physics. Octave-band absorption data fitted to an IIR boundary.

4. **A true PML**, if any application needs better than −30 dB of free field.

5. **Validation against a measured room impulse response.** Rung 5 of the ladder, still open.

---

## Working notes

**Environment.** `uv sync --extra dev` for everything except the GPU path, which is
`--extra torch`. The C backend compiles itself on first use and needs nothing but a compiler —
it uses pthreads rather than OpenMP because PyTorch ships its own libomp and a second OpenMP
runtime aborts the process.

**A gap to know about.** CI does not install PyTorch, so the cross-backend parity tests **skip**
on GitHub Actions and only run locally. Anything touching either backend wants
`uv sync --extra torch && uv run pytest` before pushing.

**Threads.** One pool for all the kernels of a precision, which takes one run at a time: solvers in two Python
threads wait for each other, at each call of `run`. A thread without work looks for some for a few tens of
microseconds before it sleeps: waking one costs more than a step of a small grid. On a machine busy with
other work, too many threads are slower than a few: `set_threads` sets the most a run may take.

**The compiled library.** Its file name holds a fingerprint of the source, the compiler and the flags, so a
stale one is never used. It is built next to the source, or in `~/.cache/ac-fdtd/lib` when that folder is
read-only. The kernels get bare addresses: `_real`, `_signal` and `_check_field` refuse what they would misread.

**Benchmarks.** Roughly 10 % run-to-run variance. Quote one run rather than mixing them, and
re-run `scripts/backend_benchmark.py` rather than editing a number in a table.

**Committing.** `./commit.sh "message"` — untracked, sets the identity per-repo, bypasses the
global git config, refuses to commit if `tmp/` ever becomes tracked, and stops at the local
commit. Pushing happens outside the sandbox.

**Figures.** Every script writes its own SVG into `docs/figures/`. They are committed, so a
figure and the text around it should be regenerated together.

**2D scheme.** A full-fidelity NumPy reference (`grid2d`/`boundaries2d`/`scheme2d`/`analytic2d`,
class `AcousticFDTD2D`) mirrors the 3D scheme: rigid + locally-reacting absorbing walls, matched
layer, air relaxation, soft and prescribed (hard) sources, pressure receivers, and the exact energy
identity — tested the same way (energy to round-off, a single mode staying sinusoidal, second-order
dispersion). It is the plane mode for the front end. A **compiled C kernel** (`CAcousticFDTD2D`, pthreads,
fp32/fp64, in the same `acfdtd.c`/`c_backend.py` as the 3D one) now matches the reference to
round-off — parity-tested across rigid / absorbing walls / matched layer / air. Both 2D kernels do a step
in one sweep over the rows (`run_rows`), on as many threads as the plane deserves (`team_for`), and the
pressure-only one is the 3D kernel on a slab one cell thick (`scripts/backend_benchmark_2d.py`: 10 to
18 GCU/s fp32 on a busy M2 Ultra). Remaining 2D
follow-ups: a **WASM build** (for the in-browser demo) and a **Torch/MPS** path (large planes). The
2D C kernel now has **prescribed (hard) sources** too — `CAcousticFDTD2D.add_prescribed_source`,
pressure and velocity, parity-tested against the reference — so a driven piston / pressure source
(a shaped loudspeaker) runs on C; the hook is still pending on the 3D C kernel and on Torch. The
reference leads; the compiled kernels mirror it.

**Golden outputs.** `tests/golden/` pins what the four NumPy references produce, bit for bit on the
platform that recorded them and to round-off elsewhere. A change that means to move the numbers
records them again with `uv run python tests/golden/golden_cases.py`. Done twice: the two `mask-cpml`
cases, when solid cells inside the CPML shell became rigid (they acted as a p = 0 surface); the same two
and the two scalar `prescribed-pressure` ones, when sources in the shell and the release of a held node
were corrected.

**What a pressure-only step must remember** is in `three_level.py`: what sources and held nodes have added
to a cell is taken away in the next step, except in the absorbing shell. The velocity is not stored, so a
start, and a velocity probe outside the shell, come before the first step.

**Rigid obstacles (3D p–v).** `AcousticFDTD(rigid_cells=…)` is the 2D mask below with one more axis:
energy exact, equal to `ScalarFDTD` with the same mask to round-off. `CAcousticFDTD(rigid_cells=…)` takes it too,
bit-identical in fp64 (to round-off with a layer or air absorption, as without a mask). `TorchAcousticFDTD(rigid_cells=…)`
too: bit-identical on the CPU in fp64, layer and air included.

**Memory of a mask.** The masks built from `rigid_cells` take one byte per face or cell in every
backend: about 3 bytes per cell in the 3D NumPy schemes and 4 in the C scalar kernel (32 before, in
fp64). They are still multiplied and not tested, so the results are the same to the bit.

**Membrane (3D).** `add_membrane(faces, driver)`, on `AcousticFDTD` and `ScalarFDTD`, moves a plug of solid cells as one
rigid piston (`membrane.py`). Each step the driver gets the air force and returns the velocity:

```python
solver = ScalarFDTD(grid, rigid_cells=rigid)  # or AcousticFDTD
faces = membrane_faces(rigid, plug, axis=0, normal_sign=1, dx=grid.dx)
driver = MassSpringDamper(mass, stiffness, resistance, dt=solver.dt)  # always the solver's dt
number = solver.add_membrane(faces, driver)
solver.run(1000)
solver.recorded_membrane(number).velocity
```

- **The driver must be built for the solver's time step.** `step(force)` does not carry `dt`, and a
  driver built for another one runs without an error and gives a wrong result. A driver with a `dt`
  attribute is refused when it differs from `solver.dt`; one without it cannot be checked. Build a
  new driver whenever `dx`, `courant` or the sound speed changes.
- A driver needs `step(force)` and `moving_mass` (without air load); `dt` and `record()` are optional.
- Energy: the air gains exactly the membrane's work, so a mass and a spring in a closed space
  conserve the total to 1e-11 over 10⁴ steps. A damper takes exactly `dt·R·ū²` per step.
- Stability: `M ≥ ρ·dx·Sd`, the mass of one layer of air cells, is enough at any Courant number, and
  less is refused. Measured blow-up is lower, between 0.2 and 0.4 of it for membranes 1 to 5 cells wide.
- `ScalarFDTD` keeps one velocity per membrane and folds its change into the cells on both sides. It
  equals `AcousticFDTD` to 1e-10 of the peak (`tests/test_scalar_membrane.py`; the operation order
  differs, so not to the bit). It works in an open field (CPML), as long as the membrane does not
  touch the absorbing shell. Refused there: air absorption, and an `obstacle_admittance` on the
  membrane's own cells.
- `CAcousticFDTD` and `CScalarFDTD` take the same call and give the same bits as their reference in
  fp64 (`tests/test_c_backend_membrane.py`). The driver stays in Python, so the kernel returns after
  every step: about 10 µs per step, plus the driver's own time, which can dominate on a small grid.
- `TorchAcousticFDTD` takes it as well: bit-identical on the CPU in fp64, fp32 and approximate on a GPU
  (`tests/test_torch_membrane.py`). The GPU is waited for once per step, about 0.6 ms on the M2 Ultra,
  so there the C kernel is the faster choice. No pressure-only scheme and no CPML in Torch.
- The force always comes from both sides, so a driver that models its own rear box must not be used:
  mesh the box.

**Rigid obstacles (2D).** `AcousticFDTD2D` takes `rigid_cells`, a boolean mask of solid cells. Each
velocity face touching a solid is held at zero (`v·n = 0`) before the pressure update reads it, so
an obstacle of any staircased shape is a lossless rigid reflector and the energy identity is
unchanged (`tests/test_obstacles2d.py`: energy conserved with an obstacle, a barrier seals the far
side, a shadow forms). The front end voxelises geometry (e.g. a Helmholtz resonator) into this mask.
The compiled 2D kernel takes the mask too (`CAcousticFDTD2D(rigid_cells=…)`): two extra 0/1-masking
sweeps per step, skipped when there is none, parity-tested against the reference including an
obstacle in an absorbing room (`tests/test_c_backend_2d.py`). Not yet: a 2D Torch kernel. Absorbing masked surfaces exist in 2D scalar form (T008:
`ScalarFDTD2D(obstacle_admittance=…)`, ξ per solid cell, folded into the wall `a` terms; equal to an
outer wall of the same ξ to 1e-12; T009: `CScalarFDTD2D` takes the same keyword, merged in Python
into its wall table, bit-identical in fp64); `AcousticFDTD2D` does not take it yet. The same in 3D
(T011/T012): `ScalarFDTD(obstacle_admittance=…)` sums ξ over the 6 solid neighbours, equals an outer
wall of the same ξ to 1e-12 (with air absorption too), and `CScalarFDTD` takes it with no C change,
bit-identical in fp64. Its rigid-mask setup now runs before `_setup_cpml`, which filters the merged
table.
