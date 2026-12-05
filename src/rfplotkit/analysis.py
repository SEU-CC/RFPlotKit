"""Windowed statistics, threshold intervals, and quadrature metrics."""

from dataclasses import dataclass
from typing import Literal

import numpy as np

from .data import Network, Trace, _magnitude_db, _wrap_degrees


Window = tuple[float, float]
Edge = Literal["crossing", "sweep_limit", "window_limit"]
Relation = Literal["above", "below"]


@dataclass(frozen=True)
class CurveStats:
    label: str
    unit: str
    window_hz: Window
    minimum: float
    minimum_hz: float
    maximum: float
    maximum_hz: float
    mean: float
    ripple: float

    @property
    def ripple_unit(self) -> str:
        return "dB" if self.unit == "dBm" else self.unit


@dataclass(frozen=True)
class Band:
    start_hz: float
    stop_hz: float
    left_edge: Edge
    right_edge: Edge

    @property
    def width_hz(self) -> float:
        return self.stop_hz - self.start_hz

    @property
    def censored(self) -> bool:
        """Whether the observed width is a lower bound."""
        return self.left_edge != "crossing" or self.right_edge != "crossing"


@dataclass(frozen=True)
class Bandwidth:
    label: str
    unit: str
    window_hz: Window
    threshold: float
    relation: Relation
    bands: tuple[Band, ...]
    peak: float | None = None
    peak_hz: float | None = None
    drop_db: float | None = None


@dataclass(frozen=True)
class QuadratureBalance:
    amplitude_signed_db: Trace
    amplitude_absolute_db: Trace
    phase_difference_deg: Trace
    phase_error_deg: Trace
    input_port: int
    output_ports: tuple[int, int]
    target_phase_deg: float


def _windowed(trace: Trace, window_hz: Window | None) -> tuple[np.ndarray, np.ndarray]:
    xs = trace.frequency_hz
    start, stop = (xs[0], xs[-1]) if window_hz is None else window_hz
    if not np.isfinite([start, stop]).all() or not xs[0] <= start < stop <= xs[-1]:
        raise ValueError("analysis window must be finite, increasing, and within the sampled sweep")

    # Include the bracketing samples needed for interpolation at each boundary.
    left = np.searchsorted(xs, start, side="right") - 1
    right = np.searchsorted(xs, stop, side="left")
    xs = xs[left:right + 1]
    ys = trace.values[left:right + 1]
    if not np.isfinite(ys).all():
        raise ValueError("analysis window requires undefined or infinite values; choose a finite window")
    if trace.wrapped and np.any(np.abs(np.diff(ys)) > 180):
        raise ValueError("analysis window spans a wrapped phase discontinuity; choose a continuous window")

    interior = (start < xs) & (xs < stop)
    clipped_xs = np.concatenate(([start], xs[interior], [stop]))
    clipped_ys = np.interp(clipped_xs, xs, ys)
    if not np.isfinite(clipped_ys).all():
        raise ValueError("interpolated values exceed the floating-point range")
    return clipped_xs, clipped_ys


def summarize(trace: Trace, *, window_hz: Window | None = None) -> CurveStats:
    """Measure extrema, frequency-weighted mean, and peak-to-peak ripple."""
    xs, ys = _windowed(trace, window_hz)
    imin = int(np.argmin(ys))
    imax = int(np.argmax(ys))
    # Integrate the piecewise-linear curve, with weights summing to one.
    weights = np.diff(xs) / (xs[-1] - xs[0])
    average = float((ys[:-1] * 0.5 + ys[1:] * 0.5) @ weights)
    ripple = float(ys[imax]) - float(ys[imin])
    if not np.isfinite([average, ripple]).all():
        raise ValueError("statistics exceed the floating-point range")
    return CurveStats(
        trace.label, trace.unit, (float(xs[0]), float(xs[-1])),
        float(ys[imin]), float(xs[imin]), float(ys[imax]), float(xs[imax]), average, ripple,
    )


def _find_bands(
    trace: Trace, xs: np.ndarray, ys: np.ndarray, threshold: float, relation: Relation,
) -> tuple[Band, ...]:
    qualifies = ys >= threshold if relation == "above" else ys <= threshold
    intervals: list[tuple[float, float]] = []
    for i, (first, second) in enumerate(zip(qualifies, qualifies[1:])):
        if not first and not second:
            continue
        start, stop = float(xs[i]), float(xs[i + 1])
        if first != second:
            y_start, y_stop = float(ys[i]), float(ys[i + 1])
            # Preserve exact touches so that neighboring closed intervals meet.
            if threshold == y_start:
                crossing = start
            elif threshold == y_stop:
                crossing = stop
            else:
                delta = y_stop - y_start
                if np.isfinite(delta):
                    fraction = (threshold - y_start) / delta
                else:
                    fraction = (threshold * 0.5 - y_start * 0.5) / (y_stop * 0.5 - y_start * 0.5)
                crossing = start + fraction * (stop - start)
            if first:
                stop = crossing
            else:
                start = crossing
        if intervals and start == intervals[-1][1]:
            intervals[-1] = intervals[-1][0], stop
        else:
            intervals.append((start, stop))

    def edge(frequency: float, *, is_left: bool) -> Edge:
        index = 0 if is_left else -1
        if frequency != xs[index]:
            return "crossing"
        return "sweep_limit" if frequency == trace.frequency_hz[index] else "window_limit"

    return tuple(Band(start, stop, edge(start, is_left=True), edge(stop, is_left=False)) for start, stop in intervals)


def threshold_bandwidth(
    trace: Trace,
    threshold: float,
    *,
    relation: Relation = "above",
    window_hz: Window | None = None,
) -> Bandwidth:
    """Find every contiguous interval where the curve is >= or <= an absolute level."""
    threshold = float(threshold)
    if not np.isfinite(threshold):
        raise ValueError("threshold must be finite")
    if relation not in ("above", "below"):
        raise ValueError("relation must be 'above' or 'below'")
    xs, ys = _windowed(trace, window_hz)
    bands = _find_bands(trace, xs, ys, threshold, relation)
    return Bandwidth(trace.label, trace.unit, (float(xs[0]), float(xs[-1])), threshold, relation, bands)


def relative_bandwidth(
    trace: Trace, *, drop_db: float = 3.0, window_hz: Window | None = None,
) -> Bandwidth:
    """Find intervals at or above the in-window peak minus a positive dB drop."""
    drop_db = float(drop_db)
    if not np.isfinite(drop_db) or drop_db <= 0:
        raise ValueError("relative drop must be finite and positive")
    if trace.unit not in ("dB", "dBm"):
        raise ValueError("relative bandwidth needs a logarithmic dB or dBm trace")
    xs, ys = _windowed(trace, window_hz)
    peak_index = int(np.argmax(ys))
    peak = float(ys[peak_index])
    threshold = peak - drop_db
    if not np.isfinite(threshold):
        raise ValueError("relative threshold exceeds the floating-point range")
    bands = _find_bands(trace, xs, ys, threshold, "above")
    return Bandwidth(
        trace.label, trace.unit, (float(xs[0]), float(xs[-1])), threshold, "above",
        bands, peak, float(xs[peak_index]), drop_db,
    )


def quadrature_balance(
    network: Network,
    *,
    input_port: int = 1,
    output_ports: tuple[int, int] = (2, 3),
    target_phase_deg: float = 90,
) -> QuadratureBalance:
    """Measure B minus A amplitude in dB and wrapped phase error from the target."""
    a_port, b_port = output_ports
    a = network.parameter(a_port, input_port)
    b = network.parameter(b_port, input_port)
    if len({input_port, a_port, b_port}) != 3:
        raise ValueError("input and both output ports must be distinct")
    target_phase_deg = float(target_phase_deg)
    if not np.isfinite(target_phase_deg):
        raise ValueError("target phase must be finite")

    with np.errstate(invalid="ignore"):
        amplitude = _magnitude_db(b) - _magnitude_db(a)
    difference = _wrap_degrees(np.angle(b, deg=True) - np.angle(a, deg=True))
    difference[(a == 0) | (b == 0)] = np.nan
    error = _wrap_degrees(difference - _wrap_degrees(target_phase_deg))

    def response(values: np.ndarray, name: str, unit: str, *, wrapped: bool = False) -> Trace:
        return Trace(
            network.frequency_hz, values, f"{network.label} {name}", unit,
            wrapped=wrapped, _allow_undefined=True,
        )

    return QuadratureBalance(
        response(amplitude, "signed amplitude imbalance", "dB"),
        response(np.abs(amplitude), "absolute amplitude imbalance", "dB"),
        response(difference, "phase difference", "deg", wrapped=True),
        response(error, "phase error", "deg", wrapped=True),
        input_port, (a_port, b_port), target_phase_deg,
    )
