"""The waveforms of a scene, sampled at the instants a solver needs."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .schema import GaussianPulse, Input, LogSweep, Samples, Sine

__all__ = ["input_end", "load_samples", "sample_input"]

#: Largest file of samples read, in bytes.
MAX_FILE_BYTES = 64 * 2**20

#: A pulse is over when it is below this part of its peak.
_PULSE_END = 1e-3


def load_samples(file: Path) -> np.ndarray:
    """One signal: a ``.npy`` array of one dimension, or a text with one number per line.

    Raises:
        ValueError: If it is not that, is too large, is empty or holds a value that is not finite.
    """
    try:
        if file.stat().st_size > MAX_FILE_BYTES:
            raise ValueError(f"{file.name} is larger than {MAX_FILE_BYTES // 2**20} MiB")
        if file.suffix == ".npy":
            # Never a pickle: loading one runs the code it holds.
            samples = np.load(file, allow_pickle=False)
        else:
            samples = np.loadtxt(file, ndmin=1)
    except (OSError, EOFError) as error:
        raise ValueError(f"cannot read {file.name}: {error}") from None
    if samples.ndim != 1 or samples.size == 0 or samples.dtype.kind not in "iuf":
        raise ValueError(f"{file.name} must hold one list of real numbers")
    samples = samples.astype(np.float64)
    if not np.all(np.isfinite(samples)):
        raise ValueError(f"{file.name} holds a value that is not finite")
    return samples


def _pulse_width(signal: GaussianPulse) -> float:
    """In seconds. As ac_fdtd.sources.gaussian_pulse: 40 dB down at f_max, centred at 4 widths."""
    return math.sqrt(math.log(100.0)) / (math.pi * signal.f_max_hz)


def input_end(signal: Input) -> float | None:
    """When the signal is over, in seconds; ``None`` for a sine, which never is.

    Zeros at the end of the samples do not count.

    Raises:
        ValueError: As :func:`load_samples`.
    """
    if isinstance(signal, Sine):
        return None
    if isinstance(signal, GaussianPulse):
        return (4.0 + math.sqrt(-math.log(_PULSE_END))) * _pulse_width(signal)
    if isinstance(signal, LogSweep):
        return signal.duration_s
    samples = signal.samples if signal.file is None else load_samples(signal.file)
    heard = np.flatnonzero(samples)
    return float(heard[-1]) / signal.sample_rate_hz if heard.size else 0.0


def sample_input(signal: Input, instants: np.ndarray) -> np.ndarray:
    """The signal at some instants in seconds. It starts at 0 and is zero before.

    Samples are joined by straight lines, and are zero after the last one.
    """
    t = np.asarray(instants, dtype=np.float64)
    if isinstance(signal, Sine):
        values = np.sin(2.0 * math.pi * signal.frequency_hz * t)
    elif isinstance(signal, GaussianPulse):
        width = _pulse_width(signal)
        values = np.exp(-(((t - 4.0 * width) / width) ** 2))
    elif isinstance(signal, LogSweep):
        # The phase is the integral of f_start * (f_end / f_start) ** (t / duration).
        rate = math.log(signal.f_end_hz / signal.f_start_hz) / signal.duration_s
        inside = np.clip(t, 0.0, signal.duration_s)
        phase = 2.0 * math.pi * signal.f_start_hz * np.expm1(rate * inside) / rate
        values = np.where(t <= signal.duration_s, np.sin(phase), 0.0)
    else:
        assert isinstance(signal, Samples)
        samples = signal.samples if signal.file is None else load_samples(signal.file)
        values = np.interp(t * signal.sample_rate_hz, np.arange(len(samples)), samples, right=0.0)
    return signal.amplitude * np.where(t >= 0.0, values, 0.0)
