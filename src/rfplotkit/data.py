"""Frequency traces and simulator-independent file adapters."""

import csv
import re
from collections.abc import Mapping
from dataclasses import InitVar, dataclass
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray


_FREQUENCY_SCALES = {"Hz": 1.0, "kHz": 1e3, "MHz": 1e6, "GHz": 1e9}


def frequency_scale(unit: str) -> float:
    """Return the number of hertz in one unit."""
    try:
        return _FREQUENCY_SCALES[unit]
    except KeyError:
        raise ValueError("frequency unit must be Hz, kHz, MHz, or GHz") from None


def _real_vector(values: ArrayLike) -> NDArray[np.float64]:
    if np.iscomplexobj(values):
        raise ValueError("frequency and trace values must be real")
    result = np.array(values, dtype=float, copy=True)
    if result.ndim != 1:
        raise ValueError("frequency and trace values must be one-dimensional")
    result.setflags(write=False)
    return result


def _frequencies(frequency_hz: ArrayLike) -> NDArray[np.float64]:
    frequencies = _real_vector(frequency_hz)
    if (
        len(frequencies) < 2
        or not np.isfinite(frequencies).all()
        or frequencies[0] < 0
        or np.any(np.diff(frequencies) <= 0)
    ):
        raise ValueError("frequency requires at least two finite, nonnegative, strictly increasing values")
    return frequencies


@dataclass(frozen=True, eq=False)
class Trace:
    """A real response on a nonnegative, strictly increasing frequency grid in Hz."""

    frequency_hz: ArrayLike
    values: ArrayLike
    label: str
    unit: str
    wrapped: bool = False
    _allow_undefined: InitVar[bool] = False

    def __post_init__(self, _allow_undefined: bool) -> None:
        frequencies = _frequencies(self.frequency_hz)
        values = _real_vector(self.values)
        if len(frequencies) != len(values):
            raise ValueError("frequency and trace values must have the same length")
        if not _allow_undefined and not np.isfinite(values).all():
            raise ValueError("trace values must be finite")
        if not isinstance(self.label, str) or not self.label.strip():
            raise ValueError("a nonempty trace label is required")
        if not isinstance(self.unit, str) or not self.unit.strip():
            raise ValueError("an explicit trace unit is required (use '1' for dimensionless values)")
        if self.wrapped:
            finite_values = values[np.isfinite(values)]
            if self.unit != "deg" or np.any((finite_values < -180) | (finite_values >= 180)):
                raise ValueError("wrapped phase values must be in [-180, 180) deg")
        object.__setattr__(self, "frequency_hz", frequencies)
        object.__setattr__(self, "values", values)


def _magnitude_db(scattering: NDArray[np.complex128]) -> NDArray[np.float64]:
    # Scaling first preserves finite dB for extreme finite complex components.
    scale = np.maximum(np.abs(scattering.real), np.abs(scattering.imag))
    normalized = np.zeros_like(scale)
    nonzero = scale > 0
    normalized[nonzero] = np.hypot(
        scattering.real[nonzero] / scale[nonzero], scattering.imag[nonzero] / scale[nonzero]
    )
    with np.errstate(divide="ignore"):
        return 20 * (np.log10(scale) + np.log10(normalized))


def _wrap_degrees(values: ArrayLike) -> NDArray[np.float64]:
    return (np.asarray(values, dtype=float) + 180) % 360 - 180


@dataclass(frozen=True, eq=False)
class Network:
    """Complex S[f, out, in] samples, supplied as a zero-indexed NumPy array."""

    frequency_hz: ArrayLike
    s: ArrayLike
    label: str = "Network"

    def __post_init__(self) -> None:
        frequencies = _frequencies(self.frequency_hz)
        values = np.array(self.s, dtype=complex, copy=True)
        if (
            values.ndim != 3 or values.shape[0] != len(frequencies)
            or values.shape[1] < 1 or values.shape[1] != values.shape[2]
        ):
            raise ValueError("S samples must have shape (frequencies, ports, ports)")
        if not np.isfinite(values).all():
            raise ValueError("complex S samples must be finite")
        if not isinstance(self.label, str) or not self.label.strip():
            raise ValueError("a nonempty network label is required")
        values.setflags(write=False)
        object.__setattr__(self, "frequency_hz", frequencies)
        object.__setattr__(self, "s", values)

    @property
    def nports(self) -> int:
        return self.s.shape[1]

    def parameter(self, out_port: int, in_port: int) -> NDArray[np.complex128]:
        """Return complex S(out_port, in_port) samples using one-based ports."""
        for port in (out_port, in_port):
            if (
                isinstance(port, (bool, np.bool_)) or not isinstance(port, (int, np.integer))
                or not 1 <= port <= self.nports
            ):
                raise ValueError(f"port indices must be integers between 1 and {self.nports}")
        return self.s[:, out_port - 1, in_port - 1]

    def s_db(self, out_port: int, in_port: int) -> Trace:
        """Return 20 log10(|S(out_port, in_port)|) in dB."""
        values = _magnitude_db(self.parameter(out_port, in_port))
        return Trace(self.frequency_hz, values, f"{self.label} S({out_port},{in_port})", "dB", _allow_undefined=True)

    def s_phase(self, out_port: int, in_port: int) -> Trace:
        """Return phase in [-180, 180) degrees, with NaN at a zero S parameter."""
        scattering = self.parameter(out_port, in_port)
        values = np.where(scattering != 0, _wrap_degrees(np.angle(scattering, deg=True)), np.nan)
        return Trace(
            self.frequency_hz, values, f"{self.label} S({out_port},{in_port})", "deg",
            wrapped=True, _allow_undefined=True,
        )

    def return_loss(self, port: int = 1) -> Trace:
        """Return -20 log10(|S(port, port)|) in dB."""
        values = -_magnitude_db(self.parameter(port, port))
        return Trace(self.frequency_hz, values, f"{self.label} return loss ({port})", "dB", _allow_undefined=True)


def load_touchstone(path: str | Path, *, label: str | None = None) -> Network:
    """Read a Touchstone file with scikit-rf using the file's declared units."""
    import skrf

    source = Path(path)
    if not re.fullmatch(r"\.s[1-9]\d*p|\.ts", source.suffix.lower()):
        raise ValueError("Touchstone files require a .sNp or .ts extension")
    network = skrf.Network()
    try:
        network.read_touchstone(str(source))
    except (ValueError, IndexError, TypeError, RuntimeError) as error:
        raise ValueError(f"invalid Touchstone data: {error}") from error
    return Network(network.f, network.s, source.stem if label is None else label)


def load_csv(
    path: str | Path,
    *,
    frequency_column: str,
    frequency_unit: str,
    columns: Mapping[str, str],
    label: str | None = None,
) -> dict[str, Trace]:
    """Read named numeric columns, converting only the frequency axis to Hz."""
    if not columns or frequency_column in columns:
        raise ValueError("select at least one response column distinct from the frequency column")
    scale = frequency_scale(frequency_unit)
    source = Path(path)
    if label is None:
        label = source.stem
    selected = [frequency_column, *columns]
    samples = {name: [] for name in selected}
    try:
        with source.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream, strict=True)
            header = next(reader, [])
            if len(set(header)) != len(header):
                raise ValueError("CSV header contains duplicate column names")
            missing = [name for name in selected if name not in header]
            if missing:
                raise ValueError(f"CSV columns missing: {', '.join(missing)}")
            indices = [header.index(name) for name in selected]
            for row in reader:
                if not row:
                    continue
                if len(row) != len(header):
                    raise ValueError(f"CSV row {reader.line_num} has a different field count from the header")
                for name, index in zip(selected, indices):
                    try:
                        samples[name].append(float(row[index]))
                    except ValueError:
                        raise ValueError(f"CSV row {reader.line_num} column {name!r} requires a number") from None
    except csv.Error as error:
        raise ValueError(f"invalid CSV: {error}") from error
    with np.errstate(over="ignore"):
        frequency_hz = np.asarray(samples[frequency_column], dtype=float) * scale
    return {name: Trace(frequency_hz, samples[name], f"{label} {name}", unit) for name, unit in columns.items()}
