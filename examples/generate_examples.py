"""Generate independent analytical and synthetic RFPlotKit examples."""

import argparse
import csv
import shutil
from pathlib import Path

import matplotlib
import numpy as np
import skrf

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rfplotkit import (
    load_csv,
    load_touchstone,
    quadrature_balance,
    relative_bandwidth,
    summarize,
    threshold_bandwidth,
    write_metrics,
)
from rfplotkit.plotting import paper_style, plot_quadrature, plot_traces, save_figure


def write_touchstone(path, f_ghz, s, description):
    network = skrf.Network(frequency=skrf.Frequency.from_f(f_ghz, unit="GHz"), s=s, z0=50)
    network.write_touchstone(filename=path.stem, dir=path.parent, form="ri", skrf_comment=False)
    text = path.read_text(encoding="ascii")
    path.write_text(f"! {description}\n" + text, encoding="ascii")


def low_pass_s(f_ghz, cutoff_ghz):
    """Lossless 50-ohm L–C–L ladder with low-pass prototype values 1, 2, 1."""
    w = np.asarray(f_ghz) / cutoff_ghz
    z = 1j * 50 * w
    y = 1j * 2 * w / 50
    # Cascade the series, shunt, and series elements in normalized frequency.
    a = d = 1 + z * y
    b = 2 * z + z * z * y
    c = y
    denominator = a + b / 50 + c * 50 + d
    reflection = (a + b / 50 - c * 50 - d) / denominator
    transmission = 2 / denominator
    s = np.empty((len(w), 2, 2), dtype=complex)
    s[:, 0, 0] = s[:, 1, 1] = reflection
    s[:, 0, 1] = s[:, 1, 0] = transmission
    return s


def filter_example(output):
    f_ghz = np.linspace(0.5, 19.5, 381)
    networks = []
    summary = []
    for cutoff in (9, 12):
        path = output / f"analytical_lpf_{cutoff}ghz.s2p"
        write_touchstone(path, f_ghz, low_pass_s(f_ghz, cutoff), f"Analytical example, ideal {cutoff} GHz L-C-L ladder")
        network = load_touchstone(path, label=f"{cutoff} GHz")
        networks.append(network)
        transmission = network.s_db(2, 1)
        reflection = network.s_db(1, 1)
        summary.extend([
            summarize(transmission, window_hz=(1e9, 7e9)),
            relative_bandwidth(transmission),
            threshold_bandwidth(reflection, -10, relation="below"),
        ])
    write_metrics(output / "filter_metrics.csv", *summary)
    fig, axes = plt.subplots(1, 2, sharex=True, figsize=(7.05, 2.74), layout="constrained")
    fig.suptitle("Analytical example · Ideal L–C–L low-pass filters", fontsize=11)
    plot_traces([n.s_db(2, 1) for n in networks], ax=axes[0], ylabel="$S_{21}$ (dB)", title="Forward transmission")
    plot_traces([n.s_db(1, 1) for n in networks], ax=axes[1], ylabel="$S_{11}$ (dB)", title="Input reflection")
    axes[0].set_ylim(-23, 2.5)
    axes[1].legend(loc="lower right")
    axes[0].legend(loc="lower left")
    return fig


def amplifier_example(output):
    source = output / "synthetic_amplifier.csv"
    f_ghz = np.linspace(4, 16, 241)
    dx = f_ghz - 10
    gain = 17.1 - 0.25 * dx**2 + 0.32 * np.cos(1.3 * dx)
    noise = 2.8 + 0.05 * dx**2 + 0.16 * np.sin(0.85 * dx)
    power = 10.4 - 0.13 * dx**2 + 0.30 * np.cos(dx + 0.5)
    efficiency = 27.5 - 0.42 * dx**2 + 1.1 * np.sin(0.92 * dx + 0.2)
    with source.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["frequency_GHz", "gain_dB", "noise_figure_dB", "output_power_dBm", "efficiency_pct"])
        writer.writerows(zip(*(np.round(values, 8) for values in (f_ghz, gain, noise, power, efficiency))))

    names = {
        "gain_dB": "dB", "noise_figure_dB": "dB", "output_power_dBm": "dBm", "efficiency_pct": "%",
    }
    traces = load_csv(source, frequency_column="frequency_GHz", frequency_unit="GHz", columns=names, label="Synthetic amplifier")
    gain_trace = traces["gain_dB"]
    bandwidth = relative_bandwidth(gain_trace)
    nominal_stats = summarize(gain_trace, window_hz=(8e9, 12e9))
    write_metrics(output / "amplifier_metrics.json", nominal_stats, bandwidth)
    band, = bandwidth.bands

    fig, axes = plt.subplots(2, 2, sharex=True, figsize=(7.05, 4.6), layout="constrained")
    fig.suptitle("Synthetic example · Broadband amplifier responses", fontsize=11)
    panels = [
        ("gain_dB", "Gain (dB)", "Small-signal gain"),
        ("noise_figure_dB", "Noise figure (dB)", "Noise figure"),
        ("output_power_dBm", "Output power (dBm)", "Output power"),
        ("efficiency_pct", "Efficiency (%)", "Efficiency"),
    ]
    for ax, (key, unit_label, title) in zip(axes.flat, panels):
        plot_traces([traces[key]], ax=ax, ylabel=unit_label, title=title, legend=False)
    gain_ax = axes[0, 0]
    gain_ax.axvspan(band.start_hz / 1e9, band.stop_hz / 1e9, color="#0072B2", alpha=0.12, linewidth=0)
    gain_ax.axhline(bandwidth.threshold, color="#625B54", linestyle="--", linewidth=1)
    gain_ax.plot(
        [band.start_hz / 1e9, band.stop_hz / 1e9], [bandwidth.threshold] * 2,
        linestyle="none", marker="o", color="#0072B2", markersize=3.2,
    )
    gain_ax.set_ylim(7.4, 18.1)
    gain_ax.text(
        0.5, 0.12,
        f"3 dB width  {band.width_hz / 1e9:.2f} GHz\n8–12 GHz ripple  {nominal_stats.ripple:.2f} dB",
        transform=gain_ax.transAxes, ha="center", va="bottom", fontsize=7.3, linespacing=1.45,
    )
    gain_ax.text(0.03, 0.67, "Peak − 3 dB", transform=gain_ax.transAxes, fontsize=7.4, color="#504A45")
    for ax in axes[0]:
        ax.set_xlabel("")
    return fig


def coupler_example(output):
    path = output / "synthetic_quadrature.s4p"
    f_ghz = np.linspace(6, 18, 241)
    u = (f_ghz - 12) / 6
    signed = 0.53 * np.sin(np.pi * u) + 0.13 * u
    phase_error = 3.6 * np.sin(0.8 * np.pi * u) - 1.15 * np.cos(2 * np.pi * u)
    common_phase = -80 - 130 * u
    a = 10 ** ((-3.8 - signed / 2) / 20) * np.exp(1j * np.deg2rad(common_phase))
    b = 10 ** ((-3.8 + signed / 2) / 20) * np.exp(1j * np.deg2rad(common_phase + 90 + phase_error))
    s = np.zeros((len(f_ghz), 4, 4), dtype=complex)
    s[:, 0, 1] = s[:, 1, 0] = s[:, 2, 3] = s[:, 3, 2] = a
    s[:, 0, 2] = s[:, 2, 0] = s[:, 1, 3] = s[:, 3, 1] = b
    write_touchstone(path, f_ghz, s, "Synthetic example, idealized four-port quadrature responses")
    balance = quadrature_balance(load_touchstone(path, label="Synthetic quadrature"))
    write_metrics(
        output / "coupler_metrics.csv",
        summarize(balance.amplitude_signed_db),
        summarize(balance.amplitude_absolute_db),
        summarize(balance.phase_error_deg),
    )
    fig, (_, phase_ax) = plot_quadrature(balance, title="Synthetic example · Quadrature coupler")
    phase_ax.axhline(0, color="#625B54", linestyle="--", linewidth=0.8)
    phase_ax.set_ylabel("Error from +90° (deg)")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("build/demo"))
    parser.add_argument("--preview-dir", type=Path, help="also write the preview PNGs here")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.preview_dir:
        args.preview_dir.mkdir(parents=True, exist_ok=True)

    with paper_style():
        for name, build in (
            ("filter_comparison", filter_example),
            ("bandwidth", amplifier_example),
            ("quadrature_balance", coupler_example),
        ):
            fig = build(args.output_dir)
            paths = [args.output_dir / f"{name}.{extension}" for extension in ("png", "svg", "pdf")]
            save_figure(fig, *paths)
            if args.preview_dir and args.preview_dir.resolve() != args.output_dir.resolve():
                shutil.copyfile(paths[0], args.preview_dir / paths[0].name)
            plt.close(fig)


if __name__ == "__main__":
    main()
