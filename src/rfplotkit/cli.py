"""Command-line entry point for RFPlotKit."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from .analysis import quadrature_balance, relative_bandwidth, summarize, threshold_bandwidth
from .data import Network, Trace, frequency_scale, load_csv, load_touchstone
from .export import write_metrics
from .plotting import paper_style, plot_quadrature, plot_traces, save_figure


_FREQUENCY_UNITS = ("Hz", "kHz", "MHz", "GHz")


def _network_trace(network: Network, ports: tuple[int, int], quantity: str) -> Trace:
    out_port, in_port = ports
    if quantity == "return-loss":
        if out_port != in_port:
            raise ValueError("return loss requires the same output and input port")
        return network.return_loss(out_port)
    if quantity == "phase":
        return network.s_phase(out_port, in_port)
    return network.s_db(out_port, in_port)


def _default_ports(quantity: str) -> tuple[int, int]:
    return (1, 1) if quantity == "return-loss" else (2, 1)


def _csv_trace(path: Path, args: argparse.Namespace) -> Trace:
    if None in (args.input_unit, args.column, args.unit):
        raise ValueError("CSV input requires --input-unit, --column, and --unit")
    return load_csv(
        path, frequency_column=args.frequency_column, frequency_unit=args.input_unit,
        columns={args.column: args.unit},
    )[args.column]


def _splot(args: argparse.Namespace) -> None:
    ports = args.s or [_default_ports(args.quantity)]
    networks = [load_touchstone(path) for path in args.inputs]
    traces = [_network_trace(network, pair, args.quantity) for network in networks for pair in ports]
    ylabels = {"db": "S-parameter magnitude (dB)", "phase": "Phase (deg)", "return-loss": "Return loss (dB)"}
    with paper_style():
        ax = plot_traces(traces, frequency_unit=args.frequency_unit, title=args.title, ylabel=ylabels[args.quantity])
        save_figure(ax.figure, args.output)
        plt.close(ax.figure)


def _csvplot(args: argparse.Namespace) -> None:
    traces = [_csv_trace(path, args) for path in args.inputs]
    with paper_style():
        ax = plot_traces(
            traces, frequency_unit=args.frequency_unit, ylabel=args.ylabel or f"{args.column} ({args.unit})",
            title=args.title,
        )
        save_figure(ax.figure, args.output)
        plt.close(ax.figure)


def _metrics(args: argparse.Namespace) -> None:
    if args.input.resolve() == args.output.resolve():
        raise ValueError("metric output must use a different path from the input data")
    if args.relation and args.threshold is None:
        raise ValueError("--relation requires --threshold")
    if args.input.suffix.lower() == ".csv":
        if args.s or args.quantity != "db":
            raise ValueError("port and S quantity options require Touchstone input")
        trace = _csv_trace(args.input, args)
    else:
        if any(option is not None for option in (args.input_unit, args.column, args.unit)):
            raise ValueError("CSV column and unit options require CSV input")
        trace = _network_trace(
            load_touchstone(args.input), args.s or _default_ports(args.quantity), args.quantity,
        )
    window = None
    if args.window is not None:
        scale = frequency_scale(args.frequency_unit)
        window = (args.window[0] * scale, args.window[1] * scale)
    stats = summarize(trace, window_hz=window)
    if args.threshold is not None:
        bands = threshold_bandwidth(
            trace, args.threshold, relation=args.relation or "above", window_hz=window,
        )
    elif args.relative_drop is not None:
        bands = relative_bandwidth(trace, drop_db=args.relative_drop, window_hz=window)
    else:
        bands = None
    if bands is None:
        write_metrics(args.output, stats)
    else:
        write_metrics(args.output, stats, bands)


def _coupler(args: argparse.Namespace) -> None:
    balance = quadrature_balance(
        load_touchstone(args.input), input_port=args.input_port,
        output_ports=tuple(args.outputs), target_phase_deg=args.target_phase,
    )
    signed = args.amplitude == "signed"
    if args.metrics:
        amplitude = balance.amplitude_signed_db if signed else balance.amplitude_absolute_db
        stats = (summarize(amplitude), summarize(balance.phase_error_deg))
        write_metrics(args.metrics, *stats)
    with paper_style():
        fig, _ = plot_quadrature(
            balance, frequency_unit=args.frequency_unit, signed=signed, title=args.title,
        )
        save_figure(fig, args.output)
        plt.close(fig)


def _network_options(parser: argparse.ArgumentParser, *, multiple: bool = False) -> None:
    parser.add_argument(
        "--s", nargs=2, type=int, metavar=("OUT", "IN"), action="append" if multiple else "store",
        help="one-based output and input ports (default: 2 1, or 1 1 for return loss)",
    )
    parser.add_argument("--quantity", choices=("db", "phase", "return-loss"), default="db")


def _csv_options(parser: argparse.ArgumentParser, *, required: bool = False) -> None:
    parser.add_argument("--frequency-column", default="frequency", help="CSV header (default: frequency)")
    parser.add_argument("--input-unit", choices=_FREQUENCY_UNITS, required=required, help="CSV frequency unit")
    parser.add_argument("--column", required=required, help="response column header")
    parser.add_argument("--unit", required=required, help="response unit, e.g. dB, dBm, or %")


def _frequency_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--frequency-unit", choices=_FREQUENCY_UNITS, default="GHz",
        help="plot axis or --window frequency unit (default: GHz)",
    )


def _figure_options(parser: argparse.ArgumentParser) -> None:
    _frequency_option(parser)
    parser.add_argument("--title")
    parser.add_argument("--output", type=Path, required=True, help=".png, .svg, or .pdf")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rfplotkit", description="Analyze and plot sampled RF data.")
    commands = parser.add_subparsers(required=True)
    splot = commands.add_parser("splot", help="overlay S parameters from Touchstone files")
    splot.add_argument("inputs", nargs="+", type=Path)
    _network_options(splot, multiple=True)
    _figure_options(splot)
    splot.set_defaults(run=_splot)

    csvplot = commands.add_parser("csvplot", help="overlay a performance curve from one or more CSV files")
    csvplot.add_argument("inputs", nargs="+", type=Path)
    _csv_options(csvplot, required=True)
    _figure_options(csvplot)
    csvplot.add_argument("--ylabel")
    csvplot.set_defaults(run=_csvplot)

    metrics = commands.add_parser("metrics", help="export window statistics and optional bandwidths")
    metrics.add_argument("input", type=Path)
    _network_options(metrics)
    _csv_options(metrics)
    _frequency_option(metrics)
    metrics.add_argument("--window", nargs=2, type=float, metavar=("START", "STOP"))
    level = metrics.add_mutually_exclusive_group()
    level.add_argument("--threshold", type=float, help="absolute threshold in the response unit")
    level.add_argument("--relative-drop", type=float, help="positive dB drop below the in-window peak")
    metrics.add_argument("--relation", choices=("above", "below"), help="absolute threshold direction (default: above)")
    metrics.add_argument("--output", type=Path, required=True, help=".csv or .json")
    metrics.set_defaults(run=_metrics)

    coupler = commands.add_parser("coupler", help="plot coupler amplitude imbalance and wrapped phase error")
    coupler.add_argument("input", type=Path)
    coupler.add_argument("--input-port", type=int, default=1)
    coupler.add_argument("--outputs", nargs=2, type=int, metavar=("A", "B"), default=(2, 3))
    coupler.add_argument("--target-phase", type=float, default=90, help="target B minus A phase in degrees")
    coupler.add_argument("--amplitude", choices=("absolute", "signed"), default="absolute")
    coupler.add_argument("--metrics", type=Path, help="optional .csv or .json statistics report")
    _figure_options(coupler)
    coupler.set_defaults(run=_coupler)

    args = parser.parse_args(argv)
    try:
        args.run(args)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
