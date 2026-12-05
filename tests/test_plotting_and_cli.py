import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from rfplotkit import Network, Trace
from rfplotkit.cli import main
from rfplotkit.plotting import paper_style, plot_traces, save_figure


def test_plot_masks_physical_nulls_and_keeps_both_samples_at_phase_wrap(tmp_path):
    values = np.exp(1j * np.deg2rad([170, -170, 0]))
    values[2] = 0
    network = Network([1, 2, 3], values[:, None, None])
    with paper_style():
        magnitude = plot_traces([network.s_db(1, 1)], frequency_unit="Hz")
        phase = plot_traces([network.s_phase(1, 1)], frequency_unit="Hz")
        assert np.isnan(magnitude.lines[0].get_ydata()[2])
        np.testing.assert_allclose(phase.lines[0].get_ydata(), [170, np.nan, -170, np.nan])
        targets = [tmp_path / f"phase.{suffix}" for suffix in ("png", "svg", "pdf")]
        save_figure(phase.figure, *targets)
        assert targets[0].read_bytes().startswith(b"\x89PNG")
        assert "<svg" in targets[1].read_text(encoding="utf-8")
        assert targets[2].read_bytes().startswith(b"%PDF")
    plt.close("all")


def test_plot_refuses_mixed_units():
    traces = [Trace([1, 2], [1, 2], "Gain", "dB"), Trace([1, 2], [1, 2], "Power", "dBm")]
    with pytest.raises(ValueError, match="same"):
        plot_traces(traces)


def test_cli_plots_and_exports_threshold_metrics(tmp_path):
    source = tmp_path / "amplifier.csv"
    source.write_text("f,gain\n1,8\n2,12\n3,8\n", encoding="utf-8")
    common = [str(source), "--frequency-column", "f", "--input-unit", "GHz", "--column", "gain", "--unit", "dB"]
    figure = tmp_path / "gain.svg"
    report = tmp_path / "gain.json"
    assert main(["csvplot", *common, "--output", str(figure)]) == 0
    assert main(["metrics", *common, "--window", "1", "3", "--relative-drop", "3", "--output", str(report)]) == 0
    assert "<svg" in figure.read_text(encoding="utf-8")
    interval = next(row for row in json.loads(report.read_text()) if row["metric"] == "bandwidth")
    assert interval["threshold"] == 9
    assert interval["interval_start_hz"] == 1.25e9
    assert interval["interval_stop_hz"] == 2.75e9


def test_cli_protects_input_table_from_metrics_overwrite(tmp_path):
    source = tmp_path / "amplifier.csv"
    contents = "frequency,gain\n1,8\n2,12\n"
    source.write_text(contents, encoding="utf-8")
    with pytest.raises(SystemExit) as error:
        main([
            "metrics", str(source), "--input-unit", "GHz", "--column", "gain", "--unit", "dB",
            "--output", str(source),
        ])
    assert error.value.code == 2
    assert source.read_text() == contents
