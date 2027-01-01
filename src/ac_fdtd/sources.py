"""Excitation signals, and getting the impulse response back out of what they produce.

Why not just inject an impulse
------------------------------
A single-sample impulse is flat all the way to the Nyquist frequency, and the top of that range
is exactly where the grid is at its worst: at four points per wavelength the scheme's phase
velocity is wrong by tens of percent. The response would not be wrong in a way anyone could
see — it would just have a smeared, wrong-sounding top end, with nothing in the output to say
so. So excitation is band-limited to the range the grid can carry, and the band is a stated
parameter rather than an accident of the time step.

Why not a sine sweep
--------------------
Swept sines exist to buy signal-to-noise ratio against background noise and to push harmonic
distortion out of the measurement window. A simulation has neither: it is silent between
arrivals and exactly linear. A short band-limited pulse plus deconvolution gives the same
impulse response for a fraction of the run time, so the sweep would be ceremony.

Deconvolution
-------------
The recorded pressure is the impulse response convolved with the excitation, so the excitation
has to be divided back out. Dividing spectra is only well posed where the excitation actually
has energy, which is what the regularisation and the band limit in :func:`transfer_function` are
for.

A band that stops dead rings for ever in time, and a discrete transform is periodic: the ringing
before the direct sound comes back at the end of the response, where the room has long decayed. So
:func:`deconvolve` fades the top of the band out and leaves the transform room for what comes before
time zero. Without either, the reverberation time of a room was read on that ringing.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "band_limited_impulse",
    "deconvolve",
    "gaussian_pulse",
    "transfer_function",
]

#: Level, relative to the peak of the spectrum, defining a Gaussian pulse's stated bandwidth.
_BANDWIDTH_LEVEL_DB = 40.0

#: The part of the band, at its top, over which a deconvolved response fades out. With a tenth the
#: ringing stays below the decay of a room down to -90 dB; more of it changes nothing.
_FADED_PART = 0.1


def gaussian_pulse(n_steps: int, dt: float, max_frequency: float) -> np.ndarray:
    """A Gaussian pulse whose spectrum is 40 dB down at ``max_frequency``.

    The smooth choice: no ringing, no cutoff to place, and nothing above the stated band worth
    worrying about. Its drawback is that the spectrum is not flat, so levels within the band
    have to be deconvolved rather than read directly.
    """
    decay = np.log(10.0 ** (_BANDWIDTH_LEVEL_DB / 20.0))
    width = np.sqrt(decay) / (np.pi * max_frequency)
    centre = 4.0 * width
    instants = (np.arange(n_steps) + 0.5) * dt
    return np.exp(-(((instants - centre) / width) ** 2))


def band_limited_impulse(n_steps: int, dt: float, max_frequency: float) -> np.ndarray:
    """A windowed sinc: flat, 6 dB down at ``max_frequency``, and nothing from 1.25 times that on.

    The flat spectrum is what makes this the better excitation for an impulse response — every
    frequency in the band is driven equally hard, so the deconvolution has no weak spots.
    """
    if max_frequency >= 0.5 / dt:
        raise ValueError(
            f"max_frequency {max_frequency} is at or above the Nyquist frequency {0.5 / dt}"
        )
    half_length = int(np.ceil(4.0 / (max_frequency * dt)))
    if 2 * half_length + 1 > n_steps:
        raise ValueError(
            f"a pulse band-limited to {max_frequency} Hz needs {2 * half_length + 1} steps, "
            f"but only {n_steps} were asked for"
        )

    offsets = np.arange(-half_length, half_length + 1)
    kernel = 2.0 * max_frequency * dt * np.sinc(2.0 * max_frequency * dt * offsets)
    kernel *= np.hanning(kernel.size)

    signal = np.zeros(n_steps)
    signal[: kernel.size] = kernel
    return signal


def transfer_function(
    recorded: np.ndarray,
    excitation: np.ndarray,
    dt: float,
    max_frequency: float,
    regularisation: float = 1e-6,
    n_fft: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """The spectrum of a recording divided by that of the excitation: ``(frequencies, response)``.

    Args:
        recorded: Pressure at a receiver, one sample per step. May be a stack of receivers,
            with time along the last axis.
        excitation: The signal that was injected, same length.
        dt: Time step.
        max_frequency: Everything above this is zeroed. The excitation has next to no energy there,
            so anything the division produces is the ratio of two very small numbers.
        regularisation: Floor on the excitation's power spectrum, relative to its peak. Guards
            the same division inside the band.
        n_fft: Length of the transforms, zeros being added to both signals. Default: theirs.
    """
    recorded = np.asarray(recorded, dtype=float)
    n_fft = recorded.shape[-1] if n_fft is None else n_fft
    spectrum = np.fft.rfft(recorded, n_fft, axis=-1)
    source = np.fft.rfft(np.asarray(excitation, dtype=float), n_fft)
    frequencies = np.fft.rfftfreq(n_fft, dt)

    power = np.abs(source) ** 2
    response = spectrum * np.conjugate(source) / (power + regularisation * power.max())
    response[..., frequencies > max_frequency] = 0.0
    return frequencies, response


def deconvolve(
    recorded: np.ndarray,
    excitation: np.ndarray,
    dt: float,
    max_frequency: float,
    regularisation: float = 1e-6,
) -> np.ndarray:
    """Divide the excitation back out, returning the impulse response.

    The arguments are those of :func:`transfer_function`. The response is flat up to nine tenths of
    ``max_frequency`` and fades to nothing there. For levels up to the very end of the band, or what
    happens before time zero, read the transfer function.
    """
    n_samples = np.shape(recorded)[-1]
    frequencies, response = transfer_function(
        recorded, excitation, dt, max_frequency, regularisation, n_fft=2 * n_samples
    )
    into_fade = np.clip((frequencies / max_frequency - 1.0) / _FADED_PART + 1.0, 0.0, 1.0)
    response *= 0.5 + 0.5 * np.cos(np.pi * into_fade)
    return np.fft.irfft(response, n=2 * n_samples, axis=-1)[..., :n_samples]
