"""Matplotlib helpers for legible, reproducible RF figures."""

from collections.abc import Iterable
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from .analysis import QuadratureBalance
from .data import Trace, frequency_scale


_COLORS = ("#0072B2", "#D55E00", "#008A61", "#9C4583", "#6B531C", "#4D585D")
_LINESTYLES = ("-", "--", "-.", (0, (1.2, 1.8)), (0, (6, 2, 1, 2)), (0, (3, 1.8, 1, 1.8)))


def paper_style():
    """Return a scoped Matplotlib style suitable for single- or dual-column figures."""
    return mpl.rc_context({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "axes.linewidth": 0.7,
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.formatter.useoffset": False,
        "grid.color": "#DCE2E7",
        "grid.linewidth": 0.55,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.top": False,
        "ytick.right": False,
        "legend.fontsize": 8,
        "legend.frameon": False,
        "legend.handlelength": 2.6,
        "lines.linewidth": 1.5,
        "figure.figsize": (3.5, 2.55),
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def _display_samples(trace: Trace, scale: float) -> tuple[np.ndarray, np.ndarray]:
    frequency = trace.frequency_hz / scale
    values = np.where(np.isfinite(trace.values), trace.values, np.nan)
    if trace.wrapped:
        breaks = np.flatnonzero(np.abs(np.diff(values)) > 180)
        midpoints = frequency[breaks] + (frequency[breaks + 1] - frequency[breaks]) * 0.5
        frequency = np.insert(frequency, breaks + 1, midpoints)
        values = np.insert(values, breaks + 1, np.nan)
    return frequency, values


def plot_traces(
    traces: Iterable[Trace],
    *,
    ax: Axes | None = None,
    frequency_unit: str = "GHz",
    ylabel: str | None = None,
    title: str | None = None,
    legend: bool = True,
) -> Axes:
    """Overlay responses on their own grids in one set of axes."""
    curves = tuple(traces)
    if not curves or len({curve.unit for curve in curves}) != 1:
        raise ValueError("provide at least one trace and use the same ordinate unit for every trace")
    scale = frequency_scale(frequency_unit)
    if ax is None:
        _, ax = plt.subplots(layout="constrained")
    for index, trace in enumerate(curves):
        style_index = index % len(_LINESTYLES)
        color = _COLORS[(index + index // len(_COLORS)) % len(_COLORS)]
        frequency, values = _display_samples(trace, scale)
        ax.plot(frequency, values, label=trace.label, color=color, linestyle=_LINESTYLES[style_index])
        valid = np.isfinite(values)
        isolated = valid & ~(np.r_[False, valid[:-1]] | np.r_[valid[1:], False])
        if isolated.any():
            ax.plot(frequency[isolated], values[isolated], linestyle="none", marker="o", markersize=3, color=color)
    ax.set_xlabel(f"Frequency ({frequency_unit})")
    ax.set_ylabel(f"Response ({curves[0].unit})" if ylabel is None else ylabel)
    if title:
        ax.set_title(title)
    if legend:
        ax.legend()
    return ax


def plot_quadrature(
    balance: QuadratureBalance,
    *,
    frequency_unit: str = "GHz",
    signed: bool = False,
    title: str | None = None,
) -> tuple[Figure, tuple[Axes, Axes]]:
    """Plot amplitude imbalance and signed phase error on aligned frequency axes."""
    style_width = mpl.rcParams["figure.figsize"][0]
    fig, (amplitude_ax, phase_ax) = plt.subplots(
        2, 1, sharex=True, figsize=(style_width, 3.65), layout="constrained",
    )
    trace = balance.amplitude_signed_db if signed else balance.amplitude_absolute_db
    amplitude_label = "Signed imbalance (dB)" if signed else "|Imbalance| (dB)"
    plot_traces([trace], ax=amplitude_ax, frequency_unit=frequency_unit, ylabel=amplitude_label, legend=False)
    plot_traces(
        [balance.phase_error_deg], ax=phase_ax, frequency_unit=frequency_unit,
        ylabel="Phase error (deg)", legend=False,
    )
    amplitude_ax.set_xlabel("")
    if title:
        amplitude_ax.set_title(title)
    return fig, (amplitude_ax, phase_ax)


def save_figure(figure: Figure, *paths: str | Path, dpi: int = 300) -> None:
    """Save a figure as PNG, SVG or PDF at its defined canvas size."""
    targets = tuple(Path(path) for path in paths)
    if not targets or any(target.suffix.lower() not in {".png", ".svg", ".pdf"} for target in targets):
        raise ValueError("figure output must end with .png, .svg, or .pdf")
    if not np.isfinite(dpi) or dpi <= 0:
        raise ValueError("DPI must be finite and positive")
    with mpl.rc_context({"pdf.fonttype": 42, "svg.fonttype": "path", "savefig.bbox": None}):
        for target in targets:
            figure.savefig(target, dpi=dpi)
