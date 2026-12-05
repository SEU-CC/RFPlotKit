# RFPlotKit

[![CI](https://github.com/SEU-CC/RFPlotKit/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/SEU-CC/RFPlotKit/actions/workflows/ci.yml)
[![MIT License](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)

**Lightweight RF data analysis and scientific visualization.** RFPlotKit turns Touchstone networks and frequency-sweep CSV tables into comparable curves, explicit bandwidth intervals, and figures for technical papers.

[中文说明](README_zh.md)

## Features

- Load multiport Touchstone files with scikit-rf and plot S-parameter magnitude, phase, or return loss.
- Plot or overlay CSV response curves such as gain, noise figure, output power, and efficiency on their native frequency grids.
- Extract windowed extrema, mean, ripple, and all contiguous bands that satisfy an absolute threshold or a peak-relative drop.
- Analyze quadrature amplitude imbalance and phase error for user-selected ports and target phase.
- Export PNG, SVG, or PDF figures and CSV or JSON metrics.

## Installation

Use Python 3.11 or newer. From the repository root, in a virtual environment, run:

```sh
python -m pip install .
```

## Quick Start

Create the three examples and their figures in `build/demo`:

```sh
python examples/generate_examples.py
```

### Python API

```python
from rfplotkit import load_touchstone, relative_bandwidth, summarize, write_metrics
from rfplotkit.plotting import paper_style, plot_traces, save_figure

network = load_touchstone("build/demo/analytical_lpf_9ghz.s2p")
s21 = network.s_db(out_port=2, in_port=1)
stats = summarize(s21, window_hz=(1e9, 8e9))
bandwidth = relative_bandwidth(s21, drop_db=3)
write_metrics("build/demo/transmission.json", stats, bandwidth)

for band in bandwidth.bands:
    status = "lower bound" if band.censored else "both edges observed"
    print(f"{band.width_hz / 1e9:.2f} GHz ({status})")

with paper_style():
    axes = plot_traces([s21], ylabel="S21 (dB)")
    save_figure(axes.figure, "build/demo/transmission.pdf")
```

For a CSV file, supply the frequency header, its unit, and each response header and unit:

```python
from rfplotkit import load_csv

curves = load_csv(
    "build/demo/synthetic_amplifier.csv",
    frequency_column="frequency_GHz",
    frequency_unit="GHz",
    columns={"gain_dB": "dB", "output_power_dBm": "dBm", "efficiency_pct": "%"},
)
print(curves["efficiency_pct"].values[:3])
```

### Command line

```sh
rfplotkit splot build/demo/analytical_lpf_9ghz.s2p build/demo/analytical_lpf_12ghz.s2p --s 2 1 --output build/demo/s21_comparison.png
rfplotkit splot build/demo/analytical_lpf_9ghz.s2p --s 2 1 --quantity phase --output build/demo/s21_phase.svg
rfplotkit metrics build/demo/analytical_lpf_9ghz.s2p --s 1 1 --window 1 15 --threshold -10 --relation below --output build/demo/match_band.csv
rfplotkit metrics build/demo/analytical_lpf_9ghz.s2p --s 2 1 --relative-drop 3 --output build/demo/passband.json
rfplotkit csvplot build/demo/synthetic_amplifier.csv --frequency-column frequency_GHz --input-unit GHz --column noise_figure_dB --unit dB --ylabel "Noise figure (dB)" --output build/demo/noise.svg
rfplotkit coupler build/demo/synthetic_quadrature.s4p --input-port 1 --outputs 2 3 --target-phase 90 --output build/demo/coupler.pdf --metrics build/demo/coupler_summary.csv
```

Use `rfplotkit <command> --help` for arguments. S plots default to `S(2,1)`, or `S(1,1)` for `--quantity return-loss`. CLI plot axes and `--window` use GHz by default and accept `--frequency-unit`. Metric exports always use Hz for frequency coordinates and interval widths.

## Example figures

**Analytical low-pass filters.** Two lossless 50 Ω L–C–L ladders with 9 GHz and 12 GHz cutoffs. The generator cascades series, shunt, and series ABCD matrices, then converts the result to scattering parameters. [CERN Accelerator School ABCD definitions and conversion](https://indico.cern.ch/event/1380440/contributions/6176014/attachments/2964377/5214841/RFMeasurementTechniques_Theory_Spa.pdf#page=68).

![Forward transmission and input reflection of the two analytical L–C–L filters](assets/filter_comparison.png)

**Synthetic amplifier.** The gain plot marks the two interpolated peak-minus-3 dB crossings and reports ripple in the 8–12 GHz window. The other panels show noise figure, output power, and efficiency.

![Synthetic amplifier gain with bandwidth and ripple annotations, noise figure, output power, and efficiency](assets/bandwidth.png)

**Synthetic quadrature coupler.** A generated four-port network illustrates absolute amplitude imbalance and signed phase error from +90°.

![Synthetic quadrature coupler absolute amplitude imbalance and signed phase error versus frequency](assets/quadrature_balance.png)

The [example generator](examples/generate_examples.py) recreates the input data, metric reports, and all three image formats. All examples come from formulas in that script.

## Conventions and limits

- **Ports and logarithms.** `S(out, in)` uses one-based port numbers and describes the wave at the output port due to excitation at the input port. S magnitude in dB is `20 log10(|S|)`. Return loss is `-20 log10(|Sii|)`, so `S11 <= -10 dB` and return loss `>= 10 dB` are equivalent on finite samples. S values retain the parser's reference-impedance convention and port indexing. [Touchstone format reference](https://www.ibis.org/touchstone_ver2.1/), [scikit-rf Networks](https://scikit-rf.readthedocs.io/en/latest/tutorials/Networks.html).
- **CSV and units.** Use a comma-delimited UTF-8 file with headers. Supply `Hz`, `kHz`, `MHz`, or `GHz` for frequency. Response ordinates stay in their input scale, including dB, dBm, and percent. Each trace requires at least two finite numeric samples on a nonnegative, strictly increasing frequency grid. Use `1` for a dimensionless ordinate.
- **Statistics.** The window must lie within the actual sweep. Analysis treats finite responses as piecewise linear in the supplied ordinate scale and interpolates window boundaries. The earliest frequency wins an extrema tie. The mean is a frequency-weighted trapezoidal average in the input scale. Ripple is maximum minus minimum, expressed in dB for a dBm trace.
- **Bandwidth.** Absolute bandwidth applies the user level and inequality, including equality. Relative bandwidth defaults to the peak in the analysis window minus 3 dB on a dB or dBm trace, then evaluates at or above that threshold. Each connected interval has its own interpolated edges, and an isolated exact threshold touch has zero width. An edge reaching a `sweep_limit` or `window_limit` is censored and the reported width is a lower bound. The sampling grid limits crossing accuracy, and peaks and gaps between sampled frequencies remain unresolved.
- **Quadrature.** For output ports A and B, signed imbalance is `20 log10(|S(B,in)| / |S(A,in)|)`. Choose `amplitude_signed_db` to retain the direction or `amplitude_absolute_db` for its magnitude. Signed phase error wraps `phase(B) - phase(A) - target` into `[-180°, 180°)`. The default target is +90° with input 1 and outputs A=2, B=3.
- **Nulls and phase wraps.** Exact zero S gives `-inf` in S magnitude dB, `+inf` in return loss, and undefined phase. With exactly one zero output, the signed amplitude ratio has the corresponding infinity. With both outputs zero, the ratio is undefined. Figures show gaps at nonfinite samples and across wrapped phase jumps greater than 180°. Extraction requires a finite window with continuous phase when the trace is marked as wrapped. Select a finite continuous section to obtain statistics or bands.
- **Formats and scope.** Touchstone support follows the installed scikit-rf parser. The unit tests exercise RI-formatted two-port input, and the demonstrations also exercise four-port input. Overlaying different grids preserves each original sweep. RFPlotKit covers scalar sampled responses. SVG export outlines text to preserve appearance across renderers. PDF embeds the fonts.

## Dependencies and license

Runtime dependencies are NumPy, Matplotlib, and scikit-rf. CSV and JSON use the Python standard library. Run the tests with:

```sh
python -m pip install ".[test]"
python -m pytest -q
```

RFPlotKit is released under the [MIT License](LICENSE).
