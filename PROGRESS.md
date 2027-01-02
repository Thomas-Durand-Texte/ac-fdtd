# Progress log

Newest last. Each entry records what was measured, under what conditions, and what it means.

---

## M0 — Scaffold

Repository laid out to match the companion `plate-fdtd` project: `src/` layout with uv,
ruff + pytest under GitHub Actions, `PLAN.md` / `PROGRESS.md`, figures as SVG in
`docs/figures/`.

`commit.sh` is deliberately untracked. It bypasses the unreadable global git config, sets the
identity per-repo, and stops at the local commit — pushing happens outside the sandbox. It also
refuses to commit if `tmp/` ever becomes tracked: that directory holds the 2D prototype this
work grew out of, the repository is public, and a guard is worth more than a comment.

---

## M1 — The lossless core

Staggered pressure–velocity leapfrog in 3D, rigid walls, NumPy, double precision.

### Design decisions

**The stored state is always `(p^n, v^{n-1/2})`.** Every diagnostic is written for that
pairing. This is the decision the whole module rests on: mixing the two fields without naming
an instant costs O(dt) in anything derived from both, and O(dt) errors do not announce
themselves.

**Rigid walls are structural, not a boundary routine.** The velocity planes lying on the walls
are never written to, so they hold the zero they were allocated with. Fastest, least fragile,
and it is what makes the energy identity exact rather than approximate.

**The time step comes from the Courant condition.** The 2D prototype used
`dt = 1e-2 / (1.2 * f_max)`, which is stable only because its `dx = 1e-2` was baked into the
numerator; changing the spacing there would have produced an unstable run with no warning.
Here `dt = C * dx / (c sqrt(3))` with `C = 1` by default — the stability limit, which is also
the point of minimum numerical dispersion.

**The simulated room is reported, not the requested one.** One uniform spacing cannot divide
three arbitrary lengths, so each axis rounds to whole cells. The half-cell difference shifts
the modal frequencies by about as much as the discretisation error being measured, so
`Grid.lengths` gives what is actually simulated and `Grid.length_error` gives the gap.

### Results

![M1 validation](docs/figures/m1_box_validation.svg)

*Left: the scheme's own modal frequency approaching the analytical one as `dx²` — three modes, with the `dx²` slope drawn through the axis curve. Centre: relative deviation of the discrete energy from its starting value, for the correct staggered form and for the naive `p² + v²` one; the dashed line is double-precision epsilon. Right: transfer function of a rigid box from a pulse at one corner, with the analytical mode frequencies drawn as vertical lines.*

**Energy conservation.** Rigid box 0.8 x 0.65 x 0.55 m, `dx = 50 mm`:

| initial condition | Courant | steps | relative energy drift |
| --- | --- | --- | --- |
| three exact modes | 1.0 | 4000 | `4.4e-16` |
| broadband noise | 1.0 | 2000 | `6.2e-16` |
| broadband noise | 0.9 | 2000 | `0.0` (exactly) |

This is round-off, i.e. the identity holds. The same run scored with the naive `p^2 + v^2`
energy — the one that ignores the half step — oscillates at `7.7e-2`. That form is not a
slightly worse diagnostic; it is not conserved at all, its error scaling as `omega dt / 2`,
which is a fraction of a percent for a well-resolved low mode and order one for content near
the grid limit. It cannot be used to detect bugs, which is what the correct one is for.

**A single mode stays a single mode.** The cosine mode shapes are exact eigenvectors of the
*discrete* rigid-wall operator, so with a consistently staggered initial velocity
(`v^{-1/2} = (dt / 2 rho) grad p^0`, not zero) the field must stay exactly
`cos(omega n dt) * Phi` forever. Over 3000 steps, mode (2,1,1), `dx = 40 mm`:

- max absolute error `1.3e-13` at unit amplitude.

This is the strongest single test here: a sign error, a slice off-by-one, a mistimed boundary
or a wrong half-step initialisation each detune the oscillation or leak energy into other
modes, and both are visible far above that tolerance.

**Convergence to the analytical frequencies.** Room 1.6 x 1.2 x 1.0 m, mode (2,1,1):

| dx [m] | points per wavelength | relative error |
| --- | --- | --- |
| 0.100 | 11 | `4.93e-4` |
| 0.050 | 22 | `1.23e-4` |
| 0.025 | 44 | `3.06e-5` |
| 0.0125 | 89 | `7.65e-6` |
| 0.00625 | 177 | `1.91e-6` |

Ratio 4.0 per halving — second order, as it should be. Note this is the *scheme's* frequency
from its dispersion relation against the continuous one; it is the discretisation error alone,
with no simulation noise in it.

**Broadband run.** Room 1.6 x 1.2 x 1.0 m, `dx = 25 mm` (64 x 48 x 40 cells), `dt = 42.05 us`,
0.6 s simulated, Gaussian pulse source, single pressure probe, both at asymmetric points:

- 25 analytical modes below 400 Hz, **24 matched within one FFT bin** (1.67 Hz)
- median offset between an analytical mode and the nearest interpolated peak: **0.080 Hz**

The one miss is not a discrepancy: that mode has a node at the source or the probe, so it is
not excited and its "nearest peak" belongs to a neighbour.

### Baseline throughput (NumPy, fp64)

Single-threaded NumPy on the M2 Ultra, for reference before the fast backends exist:

| grid | cells | cell-updates/s |
| --- | --- | --- |
| 32³ | 0.03 M | 173 M |
| 64³ | 0.26 M | 234 M |
| 96³ | 0.88 M | 214 M |

What that means in practice: one second of impulse response in a 5 x 4 x 3 m room at 1 kHz
(`dx = 34 mm`, 1.5 M cells, 17 000 steps) is about **2 minutes** at this rate, and the cost
scales as `f_max^4` — three spatial dimensions and the time step together. At 4 kHz the same
room is roughly 8 hours. That is the whole argument for M5–M7.

### Next

M2: boundaries. Rigid is the only wall condition so far, which also means the energy test
currently covers the easiest case there is — the passivity of the impedance and PML
formulations is the next thing that needs proving rather than assuming.

---

## M2 — Boundaries

Locally reacting absorbing walls, a graded absorbing layer for free field, and the free-field
Green's function as the check that ties propagation, source calibration and boundaries
together.

### Design decisions

**The wall condition is centred in time, and therefore implicit — but only within one cell.**
Imposing `v = Y p` directly means setting `v^{n+1/2}` from `p^n`, which is off by `dt/2`; the
sign of that error decides whether the wall quietly gains or loses energy, and it is the usual
reason FDTD boundaries go unstable. Centring it, `v^{n+1/2} = Y (p^{n+1} + p^n) / 2`, is
implicit in `p^{n+1}` — but the coupling is local, so it solves in closed form:

```
p^{n+1} = ((1 - a) p^n - rho c^2 dt div_interior) / (1 + a),     a = c dt xi / (2 dx)
```

Each absorbing face touching a cell adds its own `a`, so edges and corners need no special
case: the coefficients simply sum. This form can only remove energy, for any `xi >= 0`.

**The wall velocity planes stay at zero.** The flux through a wall enters through the
coefficient above and nowhere else. Storing a wall velocity as well would double-count it on
the next step — the kind of bug that halves an absorption coefficient and looks like a
modelling disagreement.

**The absorbing layer damps both equations by the same sigma.** That leaves the local impedance
at `rho c` everywhere, including where sigma varies. It is separable per axis, so it costs
three 1D profiles, no extra field, and is applied only to the slabs where it differs from one.

### Results

![M2 validation](docs/figures/m2_boundaries.svg)

*Left: measured reflection magnitude of a wall against frequency, for three normalised admittances ξ; the dashed lines are the theoretical `(1−ξ)/(1+ξ)`. Centre: error the absorbing layer injects into a free-field simulation, against how many clear cells separate the receiver from the layer, for two layer thicknesses — isolated by re-running the same problem in a domain large enough that its own walls cannot answer. Right: monopole waveforms at three distances, scaled by `r` so the 1/r decay is divided out and the three collapse onto one; the analytical Green's function is dashed underneath and invisible because it coincides.*

**Absorbing walls, normal incidence.** Pulse down a one-cell duct, gated into incident and
reflected arrivals, mean over 60 Hz – 2 kHz:

| xi | measured \|R\| | theory `(1-xi)/(1+xi)` |
| --- | --- | --- |
| 0 (rigid) | 0.9998 | 1 |
| 0.25 | 0.6026 | 0.6 |
| 0.5 | 0.3384 | 0.3333 |
| 1 (matched) | 0.0477 | 0 |

The rigid row is the measurement's own accuracy — 0.02 % — so the two middle rows agree with
theory to within about half a percent of the incident amplitude.

The matched wall is the interesting one. It is exact at DC and degrades with frequency,
reaching `|R| = 0.09` at 2 kHz, which is 17 points per wavelength on this grid. Nothing is
wrong with the boundary: the *discrete* wave impedance is not exactly `rho c` once the grid
starts to disperse, so matching the continuous impedance stops being a match. That is a
property of first-order absorbing conditions in general, and it is the reason free-field runs
get a layer instead.

**The absorbing layer.** At normal incidence the layer is not approximately transparent but
exactly so: with the same sigma on both equations the two characteristics decouple, so a
right-going wave stays right-going whatever sigma does — grading included. Measured in the
duct, over the same band:

| layer depth | worst reflection in band |
| --- | --- |
| 8 cells | −86 dB |
| 16 cells | −108 dB |
| 32 cells | −111 dB |

Which is why the useful measurement is a 3D one. Running the same monopole problem twice — once
in a domain lined with the layer, once in a domain large enough that its own walls cannot answer
within the window — isolates exactly what the layer contributes:

| clear cells between receiver and layer | 16-cell layer | 32-cell layer |
| --- | --- | --- |
| 10 | −16.8 dB | −19.5 dB |
| 40 | −30.8 dB | −33.2 dB |

Doubling the layer buys 3 dB; moving the receiver 30 cells further from it buys 14. **The limit
is obliquity, not thickness** — a matched layer is matched at normal incidence only, and a
spherical wave hits it at every angle. If a job needs better than about −30 dB, the answer is a
true PML with coordinate stretching, not a thicker sponge. That is now a measured argument
rather than a guess, and −30 dB is the number it has to beat.

**Free field against the analytical Green's function.** Monopole at the centre, compared to
`p = rho Q'(t - r/c) / (4 pi r)` with `Q = q dx^3`:

| points per wavelength | r = 5 cells | r = 20 cells | r = 35 cells |
| --- | --- | --- | --- |
| 10.4 | 8.5 % | 30.9 % | 47.6 % |
| 28.6 | 2.1 % | 1.2 % | 2.4 % |
| 60.8 | 1.4 % | 0.21 % | 0.21 % |

At 61 points per wavelength the simulation and the closed-form solution agree to two parts in a
thousand, which also pins the source calibration: a mis-scaled volume source would show up as a
constant offset at every radius, and there is none to two decimal places. The residual at
5 cells is the near field of a source that is a cube rather than a point, and it does not
improve with resolution in the way the far field does.

The top row is the dispersion error growing with propagation distance, and it is the strongest
argument in this log for measuring the required resolution rather than assuming ten points per
wavelength: at 10 points, a pulse is 48 % wrong after 35 cells of travel.

### Two bugs this milestone found

**Cell indexing.** `1.2 / 0.01` is `119.99999999999999`, so a plain floor put a point on a cell
boundary one cell low — while `0.5 / 0.01` is exact and did not. Two grids of the same spacing
disagreed by one cell about where the same point was, which surfaced as a 7 % amplitude error
in the free-field comparison and looked like physics. `Grid.cell_index` now snaps within a
millionth of a cell.

**Comparing at a radius nothing was measured at.** A probe snaps to the cell containing it, so
a receiver asked for at 17.5 cells is measured at 17 — and comparing it against the analytical
solution at 17.5 costs a 7 % error that has nothing to do with the solver. Separations are now
read back from the indices rather than from the request.

Neither was caught by a test. Both were caught by comparing against a closed-form answer, which
is the argument for having one.

---

## M3 — Air absorption

ISO 9613-1 attenuation, as a property of the simulated medium rather than a post-processing
filter.

### Design decisions

**No fitting step.** The ISO formula is a sum of a classical `f^2` term and two relaxation
terms of the form `C f^2 F / (F^2 + f^2)`. A relaxing fluid with one auxiliary field per
process has exactly that attenuation:

```
dp/dt = -rho c_inf^2 div v + sum_nu psi_nu
tau_nu dpsi_nu/dt + psi_nu = rho c_0^2 Delta_nu div v

  =>  alpha_nu(f) = (pi Delta_nu / c) f^2 F_nu / (F_nu^2 + f^2)
```

so the strengths follow by matching coefficients: `Delta_nu = C_nu c / pi`, with `C_nu` read
straight out of the standard. There is no curve fit and no free parameter. Cost is two extra
cell-sized fields and about ten flops per cell.

**The classical term's relaxation frequency is the Nyquist frequency of `dt`.** An `f^2` law is
a relaxation with `F` at infinity, which a grid cannot have. Placing it at Nyquist makes the
term indistinguishable from `f^2` across the resolved band and roll off above it instead of
growing — the right way to be wrong in a band the scheme cannot represent anyway.

**The relaxation states are integrated exactly, not by a difference formula.** The oxygen
process has `tau` of a few microseconds, which is *shorter than `dt`* on any ordinary grid. The
trapezoidal rule is stable there but rings at Nyquist; the exponential form
`psi <- e^{-dt/tau} psi + (1 - e^{-dt/tau}) G` is exact in that limit and simply pins the state
to its target. The pressure update takes the exact mean of that solution over the step rather
than the endpoint average, which costs one precomputed constant and removes a half-step lag.

**`Medium.sound_speed` is the unrelaxed speed.** Relaxation makes sound speed frequency
dependent — here by 0.05 % between the low- and high-frequency limits. The time step is derived
from the fast one, so reading it as the low-frequency speed would make the Courant number
0.05 % larger than requested, which at the stability limit is not a rounding difference.

### Results

![M3 validation](docs/figures/m3_air_absorption.svg)

*Left: ISO 9613-1 attenuation against frequency at three relative humidities (lines) with the simulated values measured in a duct (circles). Centre: the simulation's error against the standard, plotted against grid resolution rather than frequency; all three humidities overlap, which is the sign that what remains is the grid and not the air. Right: what the attenuation is worth — level lost along a path of 5, 20 and 100 m, against a 1 dB reference.*

A pulse down a 20 m duct at `dx = 2 mm`, recorded 16 m apart and differenced. The measurement
works because dispersion changes a spectrum's phase and not its magnitude, so the ratio of two
magnitude spectra sees the attenuation alone.

Measured attenuation against the standard, dB/km at 20 °C:

| f [Hz] | 20 % RH | | 50 % RH | | 80 % RH | |
| --- | --- | --- | --- | --- | --- | --- |
| | measured | ISO | measured | ISO | measured | ISO |
| 1000 | 6.59 | 6.53 | 4.72 | 4.66 | 5.22 | 5.15 |
| 2000 | 21.52 | 21.55 | 9.89 | 9.89 | 9.02 | 9.00 |
| 4000 | 74.76 | 74.71 | 29.64 | 29.67 | 21.38 | 21.41 |
| 8000 | 218.44 | 217.13 | 105.83 | 105.29 | 69.81 | 69.49 |
| 16000 | 446.97 | 434.54 | 375.31 | 364.54 | 259.52 | 252.17 |

**Within 1.2 % of ISO 9613-1 wherever the grid gives at least 20 points per wavelength**, and
within 3 % down to 11. Note that the three humidities span a factor of three in attenuation at
8 kHz and the model tracks all of them — matching the *dependence* is a much stronger claim
than matching one curve, and the humidity dependence is where a hand-tuned damping constant
would come apart.

The residual error is independent of humidity, which is the tell that what is left is the grid
rather than the air.

### What it is worth, stated plainly

At 20 °C and 50 % RH, air absorption reaches 1 dB after 12 m at 8 kHz, 5 m at 12 kHz, and
100 m at 2 kHz. So for a room it is a top-octave effect on the late decay, and for anything
outdoors or in a large hall it is not optional.

It is **not** a stability mechanism, and it was never expected to be. Nothing about these
numbers rescues a run that would otherwise diverge; stability comes from the Courant condition
and from passive boundaries. What absorption buys is a physically correct high-frequency decay
slope and a bound on accumulated high-frequency numerical energy.

### Next

M4: sources, receivers, impulse-response export and the room-acoustics metrics — the first
milestone whose output is a file someone can listen to.

---

## M4 — Impulse responses and room acoustics

Excitation, receivers, deconvolution, wav export, and the standard parameters — plus rung 4 of
the validation ladder, which is the first one whose reference is not exact.

### Design decisions

**Band-limited excitation, then deconvolution.** A unit impulse is flat to Nyquist, and the top
of that range is where the grid is worst — a response excited that way is not visibly wrong, it
just has a smeared top end with nothing in the output to say so. The excitation is a windowed
sinc flat to a stated `max_frequency`, divided back out afterwards, and the response is exactly
zero above that limit because above it the grid was not asked to be right.

**No swept sines.** Sweeps exist to buy signal-to-noise ratio against background noise and to
push distortion out of the measurement window. A simulation is silent between arrivals and
exactly linear, so a sweep would be ceremony at several times the run length.

**Schroeder integration runs to the end of the response.** Real analysis needs a truncation
point because the tail of a measurement is noise, not decay. A simulated response decays into
round-off, so the integration is exact and none of that machinery is needed. The absence is a
property of the input, not a simplification.

### Results

![M4 validation](docs/figures/m4_reverberation.svg)

*Left: the impulse response itself — direct sound, early reflections, decay. Centre: backward-integrated energy decay in three octave bands, with the two fit ranges shaded: TR20 is fitted from −5 to −25 dB, TR30 from −5 to −35. Right: reverberation time per octave band, measured (TR30 solid, TR20 dotted, error bars over eight source–receiver pairs) against Sabine and Eyring; the shaded region is below the Schroeder frequency, where a room is a set of individual modes and statistical theory does not apply.*

Room 3.2 x 2.7 x 2.3 m (19.9 m³), walls at 0.15 normal-incidence absorption, 20 °C / 50 % RH,
grid 108 x 91 x 78 at 29.6 mm, 2 sources x 4 receivers:

| octave band | simulated TR30 | simulated TR20 | Sabine | Eyring | TR30 vs Eyring |
| --- | --- | --- | --- | --- | --- |
| 125 Hz | 0.321 ± 0.017 s | 0.335 ± 0.019 s | 0.286 | 0.248 | **+29 %** |
| 250 Hz | 0.283 ± 0.016 s | 0.266 ± 0.038 s | 0.285 | 0.248 | +14 % |
| 500 Hz | 0.256 ± 0.017 s | 0.261 ± 0.035 s | 0.285 | 0.247 | +3.7 % |
| 1000 Hz | 0.266 ± 0.021 s | 0.267 ± 0.026 s | 0.284 | 0.247 | +8.0 % |

Both evaluation ranges are quoted: TR20 fits the decay from −5 to −25 dB, TR30 from −5 to −35.
TR30 uses more of the decay and is the more robust of the two — visible here in the spread
across positions, which it roughly halves in three bands out of four — so it is the one to read.
Where they disagree, the decay is not a single straight line.

Above the Schroeder frequency (223 Hz) the simulation sits between Eyring and Sabine, within
4–8 % of Eyring at 500 Hz and 1 kHz. The 250 Hz band is 14 % out, and it is the band that
straddles the crossover: its lower edge is 177 Hz, below the Schroeder frequency, so part of
what it measures is modal rather than diffuse.

The 125 Hz band is 29 % away, and **that is the correct answer**. Below the Schroeder frequency
a room is a handful of separately decaying modes rather than a diffuse field, and Sabine's
derivation does not apply. The small spread across the eight positions (± 0.017 s) confirms it
is a property of the room and not measurement scatter. Agreement in that band would have meant
the simulation was reproducing the formula rather than the physics.

### The trap that cost the most here

**The absorption coefficient in Sabine's formula is the random-incidence one, and a wall
admittance is defined at normal incidence.** A locally reacting surface absorbs considerably
more obliquely than head-on: a wall quoted at 0.15 normal-incidence is 0.252 averaged over
angle, and the predicted reverberation time differs by a factor of 1.7. The first run of this
comparison showed a "measured" T60 of half the predicted value and looked like a serious bug in
the boundaries. The boundaries were right; the comparison was wrong. `Room.diffuse_absorption`
now does the Paris integral, and `Room.sabine_reverberation_time` uses it.

A second, smaller one: decay rates are measured on the **raw recording**, not the deconvolved
response. Deconvolution leaves a broadband residue where the excitation had little energy; that
residue never decays, so the backward integral flattens onto it and a T30 fit reports the noise
floor as a reverberation time — 5.1 s in the first attempt. The excitation is a few
milliseconds long, so using the raw recording costs only the first few milliseconds of the
decay curve, which the fit already excludes.

### Next

M5: the PyTorch backend. The physics is complete enough to be worth running fast — the room
above took 130 s for 0.45 s of response at 1.45 kHz, and every extra octave of bandwidth costs
a factor of sixteen.

---

## M5 — The PyTorch backend

The same scheme on CPU, MPS or CUDA, in single or double precision.

### Design decisions

**Only the ten lines that move numbers are written twice.** Everything that decides *what* the
scheme does — wall coefficients, layer profiles, relaxation strengths, the time step — comes
from the same shared functions the reference uses. A second copy of the physics would be a
second thing to get wrong, and no parity test would catch a shared misunderstanding.

**Receiver samples never leave the device during a run.** Reading one value per step back to
the host forces a synchronisation every step and throws away everything the device gained. The
recording is a tensor on the device, copied back once when asked for. The same applies to
source signals, which are uploaded once rather than fed a scalar at a time.

**MPS is rejected for float64 with an explanation rather than a cast.** The device has no
double-precision support at all. Silently demoting the request would make a run quietly less
accurate than asked for.

### Results

**Parity.** In double precision on the CPU, the PyTorch backend agrees with the NumPy reference
**bitwise** — a maximum absolute difference of exactly zero in the pressure field, the velocity
fields, the receiver recordings and the energy — for every combination of features: rigid box,
absorbing walls, absorbing layer, air absorption, and all three at once. The tests assert
`rtol=1e-10` rather than exact equality, since bitwise agreement depends on the platform's
libm and vectorisation, but on this machine it is exact.

**Throughput**, in billions of cell-updates per second, absorbing walls, single source:

| grid | cells | NumPy fp64 | Torch CPU fp64 | Torch CPU fp32 | MPS fp32 | MPS vs NumPy |
| --- | --- | --- | --- | --- | --- | --- |
| 64³ | 0.3 M | 0.19 | **0.15** | 0.17 | 0.67 | 3.5x |
| 128³ | 2.1 M | 0.20 | 0.57 | 0.79 | 1.96 | 10.0x |
| 192³ | 7.1 M | 0.18 | 0.69 | 0.99 | 2.68 | 14.9x |
| 256³ | 16.8 M | 0.20 | 0.92 | 1.22 | 2.78 | 14.0x |
| 320³ | 32.8 M | 0.20 | 0.91 | 1.79 | 2.80 | 13.8x |

The bold entry is the interesting one: **at 64³, PyTorch on the CPU is slower than NumPy.** That
is the kernel-launch-bound regime the companion `plate-fdtd` project lived in entirely — the
arrays are small enough that dispatching an operation costs more than performing it. It is
gone by 128³, and by 256³ the hardware's bandwidth is the only thing that matters. Anyone
porting the `plate-fdtd` conclusion to this repository would have got the answer backwards,
which is why it was re-measured rather than assumed.

For scale: as a bandwidth ceiling, a plain fused add over 16.8 M float32 elements runs at
306 GB/s on the CPU through PyTorch's threads and 727 GB/s on MPS. NumPy is single-threaded and
sits at about 17 GB/s, which is what the flat 0.2 GCUPS across every grid size is really saying.

**What single precision costs.** Against the double-precision reference, over a 20 000-step run
in a live room (α = 0.05):

| steps | fp32 error at the receiver, relative to the peak |
| --- | --- |
| 1 000 | 2.62e-06 (−111.6 dB) |
| 5 000 | 2.62e-06 (−111.6 dB) |
| 20 000 | 2.62e-06 (−111.6 dB) |

It does not grow with run length. fp32 puts a noise floor at about **−112 dB relative to the
peak** and leaves it there, which is 50 dB below the bottom of a T30 fit and far below anything
audible. For this scheme, on this problem, single precision is free — the opposite of the
finding in `plate-fdtd`, where fp32 broke down at fine grids because the biharmonic operator's
condition number grows as `dx^-4`. First-order acoustics has no such term.

### A gap worth naming

CI does not install PyTorch, so the parity tests **skip** on GitHub Actions and only run
locally. Adding a 900 MB CUDA-flavoured wheel to every CI run to test a CPU code path is a poor
trade, but the consequence is that a change breaking parity would go green upstream. Anything
touching either backend needs `uv sync --extra torch && uv run pytest` locally first.

### Next

M6: the C backend. MPS saturates at 2.8 GCUPS, which is about 60 % of what its measured
bandwidth ceiling allows — the gap is probably the strided slice access the scheme is written
in. A compiled loop that fuses the whole step into one pass over memory is the natural
comparison, and it is also the one that will say whether the remaining 40 % is reachable.

---

## M6 — The C backend

The whole time loop compiled, fused into two sweeps per step, driven from Python by ctypes and
built on first use.

### Design decisions

**Two sweeps, not forty passes.** NumPy and PyTorch both express a step as a sequence of
whole-array operations — about forty passes over memory per step, each one larger than any
cache. Fusing the step into one velocity sweep and one pressure sweep cuts the traffic to about
48 bytes per cell per step in single precision. It is two sweeps and not one because the
pressure update needs the *updated* velocity across its whole stencil; fusing further needs
temporal blocking, which is a different piece of work.

**pthreads, not OpenMP — and this was forced rather than chosen.** OpenMP was the obvious first
attempt and it works, on Apple's clang via `-Xpreprocessor -fopenmp` against Homebrew's libomp.
It does not survive contact with PyTorch: torch ships its own copy of libomp, a second runtime
in the same process aborts the interpreter with *"found libomp.dylib already initialized"*, and
the documented workaround is a flag that admits it "may silently produce incorrect results".
Since both backends are loaded together in the test suite and in any honest benchmark, that was
not a tradeoff worth making. A persistent pthread pool is sixty lines, cannot conflict with
anyone, and removes the build's only external prerequisite — the library now needs nothing but
a C compiler.

**The default thread count is the number of performance cores, not of processors.** On this
machine that is 16 rather than 24, and the difference is not academic:

| threads | GCUPS | GB/s | speedup |
| --- | --- | --- | --- |
| 1 | 1.06 | 51 | 1.0x |
| 2 | 1.90 | 91 | 1.8x |
| 4 | 3.10 | 149 | 2.9x |
| 8 | 3.29 | 158 | 3.1x |
| **16** | **4.15** | **199** | **3.9x** |
| 24 | 3.68 | 176 | 3.5x |

A sweep ends when its slowest share does, so adding eight efficiency cores to sixteen
performance ones makes it 11 % *slower*. Dynamic block-stealing was implemented to fix that and
measured no better — the kernel saturates the memory system somewhere around eight threads, so
what limits a sweep is bandwidth, not one thread finishing late. The simpler static split
stayed, and the default now asks the OS which cores are the fast ones.

Note also the single-thread figure: **one core of compiled C is five times the whole NumPy
reference**, which is what forty passes over memory costs.

**`-ffp-contract=off`.** At `-O3` clang fuses `a*b+c` into a single FMA, which is *more*
accurate than the reference but not *equal* to it. A backend that differs by a few ulp is more
dangerous than one that differs by a lot, because it reads as a physics result.

### Results

**Parity.** Against the NumPy reference in double precision: exactly zero difference for the
rigid box and for absorbing walls; 2e-15 to 4e-15 relative with the absorbing layer or air
absorption, where the fused loop sums the same terms in a different order. Velocity fields,
receiver recordings and energy all agree to the same tolerance.

**Throughput**, billions of cell-updates per second:

| grid | cells | NumPy fp64 | Torch CPU fp32 | MPS fp32 | C fp64 | C fp32 | C vs MPS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 64³ | 0.3 M | 0.21 | 0.18 | 0.78 | 0.84 | 1.06 | 1.35x |
| 128³ | 2.1 M | 0.19 | 0.86 | 1.97 | 1.82 | 2.35 | 1.19x |
| 192³ | 7.1 M | 0.20 | 1.00 | 2.89 | 2.31 | 3.47 | 1.20x |
| 256³ | 16.8 M | 0.21 | 1.14 | 2.84 | 2.00 | 4.07 | 1.43x |
| 320³ | 32.8 M | 0.21 | 1.37 | 2.82 | 2.12 | 3.77 | 1.33x |
| 384³ | 56.6 M | 0.21 | 1.94 | 2.84 | 2.22 | 3.71 | 1.30x |

**The compiled CPU backend beats the GPU at every size tested**, by 20–40 %, and beats the
NumPy reference by about 18x. It also wins where the GPU is weakest — small grids, where
kernel launches dominate — and it does so in *double* precision as well: C fp64 moves twice
the bytes of Torch fp32 and is still faster than it.

That is the answer to the question this repository set out to ask, and it is not the answer
the hardware's raw numbers suggest. MPS has 2.4x the CPU's streaming bandwidth (727 GB/s
against 306 GB/s, measured) and loses anyway, because a scheme written as whole-array
operations spends most of its traffic re-reading arrays that a fused loop keeps in registers.
The framework's convenience costs more than the GPU's bandwidth is worth. Given that a CUDA
device has far more bandwidth headroom than MPS does, the conclusion to carry elsewhere is
narrower: **fuse the loop first, then ask which device to run it on.**

### Two bugs in sixty lines of thread pool

Both were mine, both were found by running the thing rather than by reading it, and both are
now regression tests.

**A stale generation counter, surfacing as a bus error.** Rebuilding the pool — which is what
changing the thread count does — left the generation counter where it was, so every new worker
started with a counter that already looked like pending work and immediately ran a chunk
against the *previous* run's state pointer. That pointer belonged to a freed array by then. The
crash was in the benchmark, a long way from the cause.

**Fixing it the obvious way introduced a deadlock.** Having each worker read the *current*
generation at startup fixes the first bug and creates a worse one: a worker that finishes
starting up after a sweep has been dispatched decides it has already done that sweep, never
decrements the outstanding counter, and leaves the dispatching thread waiting forever. The test
suite stopped producing output at all. The correct fix is to reset the counter when the pool is
torn down and have workers start from zero — both halves, and either alone is a bug.

### Next

M7: the benchmark and dispersion studies proper — the sweep across grid size, bandwidth and
precision, the roofline analysis, and the decision table those tables are the raw material for.

---

## M7 — How fine, and on what

Two studies. The first decides the grid, the second decides the hardware, and they are in that
order because the first one matters more.

### Resolution, which is the expensive decision

![Dispersion](docs/figures/m7_dispersion.svg)

*Left: phase velocity error against grid resolution for three propagation directions. The axes are the worst case and the body diagonal is exact — it has no error to plot, so it is drawn along the bottom of the frame and labelled. The dashed line is an `n⁻²` slope through the axis curve. Centre: the same error over an octant of propagation directions at ten points per wavelength, showing the four-fold anisotropy — largest along the axes (marked), zero at the body diagonal (marked). Right: the design rule — resolution needed to hold the error below a target, for three Courant numbers; running below the stability limit costs resolution rather than buying safety.*

The dispersion relation is closed-form, so none of this needs a simulation:

```
sin(omega dt / 2) = (c dt / dx) sqrt( sum_axes sin^2(k_axis dx / 2) )
```

Phase velocity error by direction, at the stability limit:

| points per wavelength | axis (1,0,0) | face diagonal | body diagonal | worst |
| --- | --- | --- | --- | --- |
| 5 | −4.556 % | −1.153 % | 0 | 4.556 % |
| 8 | −1.740 % | −0.437 % | 0 | 1.740 % |
| 10 | −1.107 % | −0.278 % | 0 | 1.107 % |
| 20 | −0.275 % | −0.069 % | 0 | 0.275 % |
| 60 | −0.031 % | −0.008 % | 0 | 0.031 % |

**At Courant 1 the body diagonal is exact** — not small, zero, at every resolution, because the
arcsine and its argument cancel identically. The axes are the worst case and everything else
falls between, so the grid's error is anisotropic by about a factor of four.

That is also the answer to why the default Courant number is 1. Running below the limit is not
a safety margin; it breaks the cancellation and makes the error worse in *every* direction:

| error target | Courant 1.0 | 0.9 | 0.5 | cells at 0.5 |
| --- | --- | --- | --- | --- |
| 5 % | 4.8 | 5.0 | 5.5 | 1.50x |
| 1 % | **10.5** | 11.0 | 12.3 | 1.59x |
| 0.5 % | 14.8 | 15.5 | 17.4 | 1.60x |
| 0.1 % | 33.1 | 34.7 | 38.8 | 1.61x |

So the conventional ten points per wavelength buys 1.1 % phase error, and 1 % costs 10.5 — the
folk rule with a number attached at last. And a "safety" Courant of 0.5 costs 60 % more cells
*and* twice as many steps for the same accuracy: a factor of three in run time to be more
careful, spent on being less accurate.

This is the highest-leverage number in the repository. Halving the required resolution divides
the cell count by eight and the step count by two — sixteen times faster, which is more than
the spread between the fastest and slowest backend measured below.

### Backends

![Backends](docs/figures/backends.svg)

*Left: throughput against grid size for every backend; colour is the backend family, dashes distinguish precision or device. Centre: the same runs expressed as memory traffic achieved, against each device's measured streaming ceiling — the backends sit at comparable fractions of the hardware, and differ mainly in how many bytes their formulation has to move. Right: what a 5 × 4 × 3 m room costs, in hours of compute per second of impulse response, against the bandwidth resolved.*

Throughput in Gcell-updates/s, absorbing walls, steps per size chosen to time about 0.4 G
cell-updates each so a small grid is not timed over three milliseconds:

| cells | NumPy fp64 | Torch CPU fp32 | Torch MPS fp32 | C fp64 | C fp32 |
| --- | --- | --- | --- | --- | --- |
| 0.3 M | 0.22 | 0.17 | 0.89 | 0.80 | **1.04** |
| 2.1 M | 0.19 | 0.80 | 2.45 | 1.77 | 2.40 |
| 7.1 M | 0.19 | 0.94 | 2.87 | 2.22 | **3.43** |
| 16.8 M | 0.21 | 1.23 | 2.81 | 2.17 | **3.89** |
| 56.6 M | 0.20 | 1.77 | 2.83 | 2.24 | **4.11** |

**Where the bandwidth goes.** Measured stream ceilings on this machine, best of five trials of
a fused add over 32.8 M float32: **328 GB/s on the CPU, 709 GB/s on MPS**. Traffic counted from
each implementation — 41 array passes per cell per step for the whole-array backends, 12
elements for the fused C loop:

| backend | bytes/cell/step | achieved | of its device's ceiling |
| --- | --- | --- | --- |
| NumPy fp64 | 328 | 66 GB/s | 20 % (single-threaded) |
| Torch CPU fp32 | 164 | 290 GB/s | 88 % |
| Torch MPS fp32 | 164 | 465 GB/s | 66 % |
| C fp64 | 96 | 215 GB/s | 66 % |
| C fp32 | 48 | 197 GB/s | 60 % |

This is the result worth taking away, and it is not the flattering one: **the fused C loop wins
by moving 3.4x less data, not by moving data better.** PyTorch on the CPU is running at nearly
the streaming ceiling — it is about as efficient per byte as this machine gets — and still
loses by a factor of two, because expressing a step as whole-array operations means moving
three times the bytes. It also means the C kernel has headroom: at Torch's efficiency it would
reach about 5.9 Gcell-updates/s.

(The traffic model is a count of array passes and is good to perhaps 20 %. An earlier version
of this table divided one approximation by another and reported a backend at "108 % of the
hardware", which is why the figure now plots bandwidth rather than a percentage.)

### The decision table

5 x 4 x 3 m room, 10.5 points per wavelength, one second of impulse response:

| bandwidth | cells | memory | NumPy fp64 | Torch CPU | Torch MPS | C fp64 | C fp32 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 500 Hz | 0.2 M | 6 MB | 9 s | 11 s | 2 s | 2 s | 2 s |
| 1 kHz | 1.7 M | 48 MB | 166 s | 42 s | 14 s | 20 s | 14 s |
| 2 kHz | 13.8 M | 0.4 GB | 42 min | 7 min | 3 min | 4 min | **2 min** |
| 4 kHz | 110 M | 2.9 GB | 10.9 h | 1.3 h | 47 min | 58 min | **33 min** |
| 8 kHz | 885 M | 23 GB | 175 h | 20 h | 12.6 h | 15.6 h | **8.7 h** |

Memory is for seven fp32 fields — pressure, three velocities, three relaxation states — so the
full audio band fits in this machine's 64 GB with room to spare, and the wall is time rather
than memory. Above 57 M cells the throughput is held at its measured plateau; the last three
sizes support that, but memory pressure at 23 GB could still spoil it.

**What to use.** Below about a million cells everything finishes in seconds and the choice does
not matter. From there up it is the compiled backend, in single precision, which is 1.2–1.4x
the GPU and 18x the NumPy reference. The GPU is the answer only if the machine has a CUDA
device with bandwidth MPS does not — and even then, the honest order of operations is: fix the
resolution first, fuse the loop second, choose the device third.

### Next

M8: the two scheme variants the plan has been holding in reserve — fourth-order in space, which
would trade flops for a coarser grid, and the pressure-only form, which halves the fields. Both
are attacks on the same quantity the last two studies say is the binding constraint: bytes
moved per useful second of output.

---

## M8 — The two variants

Both variants attack the same quantity: bytes moved per second of output. One is implemented
and measured; the other is analysed, and the analysis is the reason it is not implemented yet.

### The pressure-only form — implemented, and it is the biggest lever left

Eliminating velocity from the staggered pair gives the second-order wave equation on pressure
alone, over three time levels:

```
p^{n+1} = 2 p^n - p^{n-1} + (c dt / dx)^2 laplacian(p^n)
```

This is not an approximation of the pressure–velocity scheme, it *is* that scheme with the
intermediate variable removed — same Courant limit, same dispersion relation. Started from
`p^{-1} = p^0`, which is what `v^{-1/2} = 0` becomes, it reproduces a pressure–velocity run to
round-off: **3.7e-16 after one step and 4.5e-14 after two hundred**, the drift being nothing but
a different order of operations.

Two arrays instead of four, and with the new level written over the oldest there are three
array touches per cell per step against twelve:

| grid | p–v fp32 | pressure-only fp32 | ratio |
| --- | --- | --- | --- |
| 0.3 M | 0.91 | 2.53 | 2.8x |
| 2.1 M | 2.03 | 10.30 | 5.1x |
| 16.8 M | 4.09 | 22.10 | 5.4x |
| 56.6 M | 4.17 | 19.95 | 4.8x |

Gcell-updates/s. **About five times faster** — more than the C-versus-PyTorch fusion, more than
the GPU. And it reaches 216–286 GB/s against the 323 GB/s stream ceiling, so where the p–v
kernel sits at 60 % of the hardware this one is at 70–87 %: fewer arrays in flight is also a
simpler access pattern.

In the decision table that is **8 kHz in a 5 x 4 x 3 m room in 2.3 hours instead of 8.5**, and
one second of response at 2 kHz in 24 seconds instead of 133.

**What it costs is every boundary condition.** The impedance wall, the absorbing layer and the
relaxation states are all natural in a first-order system and would each need re-deriving as a
three-level relation. This kernel therefore supports rigid walls only, and exists to bound what
that derivation is worth before doing it. At a factor of five, it is worth doing.

### Fourth order in space — analysed, not implemented

The dispersion module now carries the fourth-order staggered symbol, so the trade-off is a
calculation rather than a guess. The name promises more than it delivers:

| points per wavelength | second order | fourth order |
| --- | --- | --- |
| 5 | 4.556 % | 1.553 % |
| 10 | 1.107 % | 0.399 % |
| 20 | 0.275 % | 0.101 % |

**A fourth-order spatial operator with a leapfrog time step is still second order overall** —
the error still falls as the square of the resolution, and what improves is the constant, by
about 2.8x. What is left is the time discretisation, and the exact cancellation along the body
diagonal is gone as well, because the wider stencil forces a smaller Courant number (0.495
against 0.577).

It is still a real gain: 6.3 points per wavelength instead of 10.5 for one percent, which is
4.7x fewer cells and, after paying for the shorter time step, **6.8x fewer cell-updates**.

**Why it is not implemented.** The wider stencil reaches outside the domain near a wall, and the
usual fix — dropping to a narrower stencil in the boundary cells — breaks the property this
repository rests on: the discrete divergence and gradient are exact negative adjoints, which is
what makes the energy identity hold to round-off rather than approximately. Keeping it means
constructing the gradient with whatever stencils the boundary allows and then *defining* the
divergence as its transpose, which changes the pressure update in the three cells nearest each
wall on each axis. That is a summation-by-parts redesign of the interior operator, not an
increment, and doing it carelessly would trade a measurable factor of six for an unmeasurable
loss of the repository's sharpest test.

So it is written down with its payoff quantified and its design settled, and left as the next
piece of work. Ordered by value, what remains is: the three-level boundary conditions (5x,
already measured), then fourth order (a further 6.8x, design known), then hardware.

### An example, because a table is not a picture

![Wavefront](docs/figures/wavefront.svg)

*Four snapshots of a horizontal slice through the source, on a common colour scale so the decay between panels is visible; the first is clipped, by the factor given in its title. Blue is rarefaction, orange compression. The expanding wavefront, the first reflections arriving from each wall, and by 28 ms an interference pattern that is the beginning of a reverberant field.*

A pulse crossing a 4 x 3 x 2.5 m room: the expanding wavefront, the first reflections arriving
from each wall, and by 28 ms an interference pattern that is the beginning of a reverberant
field. Everything in it is validated quantitatively elsewhere; it is here because a field of
numbers is hard to have intuitions about.

### Where the project stands

Every rung of the validation ladder that has an exact answer is met to round-off or better:
energy to 4e-16, a single mode to 1e-13, the free-field Green's function to 0.2 %, ISO 9613-1
to 1.2 %. The two rungs without exact answers behave as they should — T60 between Eyring and
Sabine above the Schroeder frequency, and away from both below it.

The performance question the repository set out to ask has an answer that is not the expected
one: the fastest thing on this machine is single-precision compiled C on the CPU, and the
ranking is set by how many bytes a formulation moves rather than by how fast the hardware can
move them.

---

## M9 — A loudspeaker in the grid

A membrane is a plug of solid cells that moves as one rigid piston, driven by a loudspeaker model.
Three checks against answers known from elsewhere, by `scripts/validate_membranes.py`. The limits of a
pass were set before the full runs. Scenes in `scripts/scenes`, double precision, M2 Ultra,
2026-12-26. All pass.

![Membranes against theory](docs/figures/m9_membranes.svg)

*Top: a piston in a wall, its pressure on the axis and its error as the grid gets finer. Bottom left:
cone velocity per volt of a loudspeaker in a closed box. Bottom right: total energy with the coil
shorted; the dashed control leaves the frame and reaches 747.*

### A piston in a wall, against Rayleigh's integral

The velocity is imposed, and the integral is summed over the grid's own staircased disc. Rms error:

| Microphone | 20 mm | 10 mm | 5 mm (limit 1 %) |
| --- | --- | --- | --- |
| on the axis, near | 1.40 % | 0.45 % | **0.17 %** |
| on the axis, far | 4.38 % | 1.57 % | **0.68 %** |
| oblique | 1.74 % | 0.72 % | **0.35 %** |

The error falls by 2.1 to 3.1 per halving of `dx`, not by the 4 of a second-order scheme. The likely
remainder is the echo of the absorbing layer: in trials, a thinner one gave 2 to 4 % at 10 mm. Not
separated here.

### A loudspeaker in a closed box, against the Thiele-Small formulas

The box and the air are the grid's; only the motor and the suspension are a model (a 165 mm woofer, 10.56 L).
The formulas use the grid's own cone area, which is why their values change with `dx`.

| `dx` | `fc`, grid | formula | off (limit 3 %) | `Qtc`, grid | formula | off (limit 5 %) |
| --- | --- | --- | --- | --- | --- | --- |
| 20 mm | 82.08 Hz | 80.40 | +2.09 % | 0.784 | 0.801 | −2.12 % |
| 10 mm | 77.56 Hz | 76.43 | +1.48 % | 0.738 | 0.749 | −1.49 % |
| 5 mm | 81.23 Hz | 80.07 | +1.45 % | 0.784 | 0.796 | −1.48 % |

**The 1.5 % that stays is the formula's, not the grid's.** The air spring of the box agrees within 0.1 %.
What differs is the mass of air that moves with the cone: 1.40 g at 5 mm, against 1.81 g in the formula,
which puts the cone in an infinite wall. The end of a plain tube, closer to this small box, carries about
0.65 g per side instead of 0.90 g, so 1.3 g for both: the grid's value is the plausible one.

At 10 mm the disc loses 6.6 % of its area to the staircase, and `fc` moves by 4 Hz. **The cone's area on
the grid matters more than `dx` itself**; `ac-fdtd scene check` warns about it.

### A shorted coil, against conservation of energy

A clap in a closed room without losses, and the same loudspeaker with 0 V at its terminals. The air
pushes the cone, the coil moves in its magnet and makes a current, and its resistance turns that into
heat. Nothing gives energy, so the total (air, cone, suspension, coil) can only fall.

| Run | Highest rise | Energy left after 2 s |
| --- | --- | --- |
| 20 mm | **0** | 0.791 |
| 10 mm | **0** | 0.812 |
| 20 mm, force one step late (control) | 750 | 747 |

The control shows that the check can fail, and what is at stake: one step of delay between the air and
the driver, 34 µs here, is enough to make the simulation blow up. It grows slowly at first: after 0.6 s it had
risen by only 0.1 %, so a short run would have hidden it.

### Membranes on the PyTorch backend

`TorchAcousticFDTD` takes solids and membranes. On the CPU in fp64 it gives the reference's bits, with
impedance walls, the absorbing layer or air absorption. Air absorption differed in the last digit before:
Python's `sum()` rounds its own floats and NumPy's differently.

The drivers run on the host, so the GPU is waited for once per step. Milliseconds per step in fp32, 40
steps each, on an M2 Ultra **that was busy with other work**, so only the order of size counts:

| Cells | Torch MPS, no membrane | Torch MPS, membrane | C, membrane |
| --- | --- | --- | --- |
| 40³ | 0.28 | 0.85 | 0.43 |
| 128³ | 1.61 | 2.29 | 1.24 |

The wait is about 0.6 ms whatever the grid. The C kernel stays the faster one on this machine; the
Torch one is for a machine with a CUDA device, where it has not been run.

### The exact sweep of the pressure-only C kernel, 4 to 6 times faster

An absorbing wall or a solid takes the exact sweep, which was far from the fast one of an empty rigid
room, for three reasons, none of them the arithmetic:

- a cell at a time, with tests on its six faces: the compiler made no vector code. Now one plain loop
  in the air, and one loop per face elsewhere, in the reference's order of operations;
- the masks of the solids were read everywhere. Now only in the span of each row that touches a solid;
- the wall cells were finished on one thread, and the solids zeroed in a sweep of their own. Now
  each plane is finished while it is in cache, with one meeting of the threads per step.

The results have the same bits. Billions of cells per second, 3.8 M cells, best of 9, old and new in turn,
on an M2 Ultra **that was busy with other work**: the ratios count, not the values.

| Scene | fp32 before | after | fp64 before | after |
| --- | --- | --- | --- | --- |
| Absorbing walls, empty | 1.11 | 4.99 | 0.94 | 3.83 |
| Absorbing walls, solids | 0.75 | 4.06 | 0.61 | 3.63 |
| Open on six sides, solids | 0.69 | 1.16 | 0.57 | 0.75 |
| Air absorption, solids (pressure-velocity) | 1.18 | 1.36 | 0.91 | 0.99 |

With an open boundary the time then went to the two loops of the absorbing layer: next section.

### Open boundaries in the pressure-only C kernel, 2 to 4 times faster

Four things, again none of them the arithmetic:

- each thread got as many planes of the layer, but those of the x walls span the whole cross-section:
  one thread had a third of the work. Now the parts are of equal cost;
- the wave update also ran on the cells of the layer, which then overwrote them. Now it stops there;
- a wall's layer damps along one axis, two or three on its edges. Along the others the memory field
  stays at 0: it is no longer read and written;
- the layer was two sweeps of its own over cells no longer in cache, nearly the whole grid for the z
  walls. Now a plane gets its wave update, its layer and its solids in one go. This was the largest gain.

The same bits as before, checked on 300 random open rooms in both precisions (every array of the state)
and against the NumPy reference (`tests/test_c_backend_open_sweep.py`). Billions of cells per second, open
on six sides, best of 9, old and new in turn, on an M2 Ultra **that was busy with other work**: the ratios
count, not the values.

| Grid, layer | Scene | fp32 before | after | fp64 before | after |
| --- | --- | --- | --- | --- | --- |
| 0.5 M cells, 12 | empty | 0.77 | 1.54 | 0.40 | 1.07 |
| 3.8 M cells, 12 | empty | 1.89 | 4.60 | 0.96 | 2.64 |
| 3.8 M cells, 12 | solids | 1.57 | 4.78 | 0.95 | 2.62 |
| 3.8 M cells, 24 | solids | 0.81 | 3.03 | 0.53 | 1.70 |
| 14.4 M cells, 12 | solids | 1.91 | 6.52 | 1.44 | 3.77 |
| 14.4 M cells, 24 | solids | 1.16 | 4.29 | 0.85 | 2.17 |

The 2D kernel still shares its layer by rows, unequal in the same way.

### Membranes with a shape

A round membrane can be a cone, a dome that stands out or goes in, or both. The solvers have not changed:
they already took a plug whose faces are at any depth. `build_geometry` makes it from the profile.

- It is one cell thick, and more where it is steep: air passes between two neighbouring columns when the
  back of one is in front of the front of the other. 150 random shapes, some steeper than 45 degrees, in
  walls of one and two cells: none leaks.
- The faces are those of the flat disc, moved along the axis by at most half a cell from the profile
  (more at the edge of a dome, which is vertical there). So `Sd` is still the projected area.
- In a closed box the four shapes give `rho c^2 Sd x / V` to 1e-10, `V` being the air left behind them.
- It moves as one piece: a real cone bends above some frequency, and this one does not.

### The 2D C kernels, 2 to 5 times faster on large planes, 5 to 30 on small ones

On small planes the time did not go to the arithmetic: 16 threads were slower than one. In the order of
what they bring there:

- a thread without work slept at once, and waking it took about 100 µs, several times per step, where a
  step of 300 x 300 cells takes 30 µs of work. Now it looks for work for a short while first;
- a plane takes as many threads as it deserves: 2 for 100 x 100 cells, 5 for 300 x 300, 8 for 500 x 500;
- a step is one sweep over the rows, all that is done on a row following closely, with one meeting of the
  threads instead of 2 to 6;
- plain loops, which the compiler turns into vector code, and the masks only where the solids are;
- the two pressure levels no longer start at the same place in a page. The processor compares addresses by
  their last bits first, so writing one level held back the reading of the other, 2 to 5 times slower for
  some sizes only. This one is for 3D too: 2.5 times faster at 100³, 1.8 at 128³ (one thread, fp32).

The pressure-only kernel has lost most of its code: a plane is a slab one cell thick, which the 3D functions do.

The same bits as the NumPy references, on 700 random scenes (to 4e-15 with a layer or air, as before).
Billions of cells per second, best of 12, old and new in turn, on an M2 Ultra **that was busy with other
work**: the ratios count, not the values. The dip at 1000 x 1000 is that other work: with 8 threads at most,
it gave 18.

| Plane | Scene | fp32 before | after | fp64 before | after |
| --- | --- | --- | --- | --- | --- |
| 150 x 150 | empty | 0.28 | 5.09 | 0.28 | 3.05 |
| 150 x 150 | open, solids | 0.07 | 1.85 | 0.07 | 1.35 |
| 300 x 300 | empty | 1.12 | 10.3 | 1.11 | 6.07 |
| 300 x 300 | open, solids | 0.28 | 5.09 | 0.28 | 3.32 |
| 300 x 300 | solids (pressure-velocity) | 0.40 | 6.49 | 0.39 | 4.01 |
| 1000 x 1000 | open, solids | 1.23 | 5.39 | 1.46 | 4.23 |
| 2400 x 2400 | empty | 7.43 | 18.2 | 9.19 | 11.0 |
| 2400 x 2400 | open, solids | 3.26 | 16.7 | 3.10 | 9.04 |
| 2400 x 2400 | solids (pressure-velocity) | 3.19 | 12.4 | 2.14 | 6.91 |

**Two errors of `CAcousticFDTD2D` came out**, both corrected, both absent from the other solvers:

- prescribed sources of different lengths: a short one held its node at 0 until the longest had ended,
  instead of letting it go. Runs with several such sources were wrong;
- a driven face on a wall, inside the matched layer: once let go, its velocity was not damped.

### A review, and the compiled library as a guest

A review of the whole package (2027-01-01) found the kernels right on some 20 000 random scenes, and weak in
what surrounds them. Corrected:

- two solvers run from two Python threads shared one pool without a word: wrong results, a hang or a crash.
  They take turns now. `set_threads` during a run, a child made by `fork`, and a machine that refuses more
  threads hung as well;
- types other than float32 and float64 were read as one of them, beyond the end of the array. Refused, like a
  field replaced by an array of another shape, type or order;
- a library that was stale, damaged, half-written by another process or made for another machine was used, or
  counted as there. Its name now says what it is made from;
- `step()` of the Torch backend recorded nothing.

### The pressure-only scheme where a step is not the plain wave

Driven from silence by sources in the middle of the room it was right; the review found where it was not:

| Case | Error before | Now |
| --- | --- | --- |
| start with a field next to absorbing walls | 19 to 430 % | 2e-14 |
| start with a flow into a solid | grows without limit | 5e-14 |
| prescribed pressure, after its window | 340 % (2D), 93 % (3D) | 5e-14 |
| source added during the run | 380 % (2D), 102 % (3D) | 5e-14 |
| source in the open layer | peak 4 to 5 times too low | as the closed room, 1e-10 |

The errors were in the NumPy references and the kernels followed them, so the tests of one against the other
saw nothing; `tests/test_three_level.py` compares with the first-order scheme. The rules are in
`three_level.py`. A prescribed pressure works with air absorption too. A velocity probe on a face of the
layer reads its stored velocity; elsewhere it must be added before the first step, as the velocity of a
field on its way is not known. A start can no longer be set during a run.

### Reverberation times and levels of the short path

Found by the review in `simulate_impulse_response` and `metrics.py`:

| Case | Before | Now |
| --- | --- | --- |
| TR20 of the deconvolved response, 5 × 4 × 3 m, 0.15, 300 Hz | 2.5 s | 0.39 s (raw recording: 0.39 s) |
| TR30 of an exponential of 1 s, run of 0.5 s | 0.88 s | refused: too short |
| EDT and C50, direct sound after 60 ms | 0.8 s for 0.5 s, −∞ dB | counted from the direct sound |
| Level of a response, band of 400 or 800 Hz | 18 dB apart | the same: it is per m³/s |
| Sabine and Eyring in water | as in air | with the sound speed of the medium |

The band of a deconvolved response was cut dead at its top, and what rings before time zero came back at the
end, where the room has decayed. The last tenth of the band now fades out, and the transform has room for
negative times; `transfer_function` gives the spectrum itself, up to the end of the band.

`partial_skin` takes 1 − α for the reflection of the pressure, where the energy asks for √(1 − α). That was
tried and dropped: at 0.99 the skin is then no better than a locally reacting wall (−13.7 dB against −13.1),
which is all it is for. What it really absorbs at normal incidence is in its documentation.

### Geometry that leaked or was not what was asked

Nine findings of the review in `geometry.py`, none in how the membranes move. Refused now, and accepted without
a word before: an open round tube whose one-cell wall lets the air through its side, a cavity or a port with
no cell in it, a membrane on an open side (it was put in the opposite wall), two shaped membranes side by side with
no wall between them (137 of 4000 random pairs leaked, none now), and two cones that collide, whichever is
listed first. Warned about: a cavity whose volume is more than 5 % off, and a side of a solid block likewise.
The report has the volume of the air inside, asked and built, and takes the hole of a cone off its host.

An object that ends at the edge of the domain asked reaches the edge of the one built. Half a cell of the
domain is rounded down for that. A point on the far edge of an open domain is in its last cell and no longer in the layer.

### Scenes that keep what they played

Five findings of the review in the scenes. The files of samples are copied into the folder of the run before
anything reads them, and its `scene.json` names the copies: what is kept is what was played, and the folder can be run
again. They were hashed at the end of the run, by bare name, so a file changed meanwhile, or two of the same
name, gave a false record. The results of an unstable run are `null` in the JSON, which stopped the command
before. Two microphones called `a` and `a.npy` no longer read the same record. A signal that lasts longer than
the run is a warning.

The estimate of the time has a fixed cost per step, nearly all of it on a small grid: 50,000 steps of 8,000 cells
took 7 to 11 s where 0.1 was announced. The figures come from runs already made on the development machine, with
others running beside them: an order of magnitude, as before.

### What is given to a solver, and receivers added late

The last findings of the review. A receiver added during a run has a shorter recording, as documented, but reading
the recordings then crashed in every class. `pressure_recording(channel)` and `velocity_recording(channel)` now
read one; the table of all of them still exists when they have one length, and says what to call when not.

Signals and masks are copied, so the caller may change them during the run. Refused, and accepted before: a signal
with a value that is not finite, a point more than one cell out of the grid, a face that does not exist (its wall
was left closed), a spacing, length, density, sound speed or admittance that is not a sensible number.

A velocity source on the far wall drove the face one cell inside the room. It now drives the wall, in both 2D
references and both 2D kernels, and in the 3D reference: the result is the mirror image of a piston on the near
wall. 700 random scenes with sources on the far walls agree between the kernels and the references.

The 45 findings of the review of 2027-01-01 are done.

### Room parameters in an octave band

`clarity`, `early_decay_time` and `reverberation_time` take `centre=`, the octave band to read, and then the whole
response. Given a response already filtered by `octave_band`, they were wrong in the low bands: the filter rings on both
sides of the direct sound, whose arrival was then found too early, and carries energy from one side of the 50 ms to the
other. On decaying noise of 0.15 to 1.2 s, C50 came out 2 to 6 dB too low at 63 Hz and 1 to 3 dB at 125 Hz; at 0.3 s and
63 Hz, EDT 1.6 times too long. The arrival is now that of the whole response, and C50 filters its two parts each on its
own, as in ISO 3382: what remains of the C50 error is
1.5 dB at 0.15 s and under 1 dB for longer decays, where one noise scatters by 1 to 4 dB.

A time whose product with the width of the band is under 16 is refused: the filter alone gives 5 to 6. The shortest time
is 0.36 s at 63 Hz, 0.18 s at 125 Hz, 0.02 s at 1 kHz.

### The kernels in a browser

The plan was a WebAssembly kernel behind a small C API of its own, with everything around it written again in the page.
Instead, the whole package runs there under Pyodide (Python for browsers), and `c_backend` loads the same C file compiled to
WebAssembly beforehand by `python -m ac_fdtd.wasm_build FOLDER`. The library's name carries a fingerprint of the source, so an
old one is refused. The thread pool is left out there: a page has one thread.

Emscripten is not needed: the kernels call no library function but `memcpy` and the like, so Apple's clang and the
`wasm-ld` of LLVM or Rust are enough. scipy (14 MB to download) is now imported only by the functions that use it.

Checked in Node with Pyodide 314.0.8 against the native kernels, on planes of 8295 cells over 636 steps with a turned
box: rigid, absorbing, open walls, and air. The recordings are the same bit for bit in fp32, and within 3e-15 of the peak in
fp64. A run took 0.01 to 0.06 s there.

### Next

Membranes in the front end.
