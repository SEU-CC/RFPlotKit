import csv
import json

import numpy as np
import pytest

from rfplotkit import (
    Network,
    load_csv,
    load_touchstone,
    quadrature_balance,
    summarize,
    threshold_bandwidth,
    write_metrics,
)


def test_touchstone_reads_hz_and_uses_one_based_output_input_order(tmp_path):
    source = tmp_path / "asymmetric.s2p"
    source.write_text(
        "! Analytical test fixture\n# GHz S RI R 50\n"
        "1 0.1 0 0 -0.5 0.25 0 0.2 0\n"
        "2 0.2 0 0 -0.4 0.3 0 0.3 0\n",
        encoding="utf-8",
    )
    network = load_touchstone(source)
    np.testing.assert_array_equal(network.frequency_hz, [1e9, 2e9])
    np.testing.assert_allclose(network.s_db(2, 1).values, 20 * np.log10([0.5, 0.4]))
    np.testing.assert_allclose(network.s_db(1, 2).values, 20 * np.log10([0.25, 0.3]))
    np.testing.assert_allclose(network.s_phase(2, 1).values, [-90, -90])
    np.testing.assert_allclose(network.return_loss(1).values, -network.s_db(1, 1).values)
    with pytest.raises(ValueError, match="port"):
        network.s_db(3, 1)


def test_exact_zero_has_physical_log_sign_and_undefined_phase():
    network = Network([1, 2, 3], [[[0]], [[0.1]], [[0.2]]])
    assert network.s_db(1, 1).values[0] == -np.inf
    assert network.return_loss(1).values[0] == np.inf
    assert np.isnan(network.s_phase(1, 1).values[0])
    with pytest.raises(ValueError, match="undefined or infinite"):
        summarize(network.s_db(1, 1))
    assert summarize(network.s_db(1, 1), window_hz=(2, 3)).minimum == -20


def test_csv_preserves_dbm_and_percent_values_and_converts_hz(tmp_path):
    source = tmp_path / "performance.csv"
    source.write_text("frequency,power,efficiency,name\n10,8.1,23.2,a\n11,9.2,25,b\n", encoding="utf-8-sig")
    curves = load_csv(
        source, frequency_column="frequency", frequency_unit="MHz",
        columns={"power": "dBm", "efficiency": "%"},
    )
    np.testing.assert_array_equal(curves["power"].frequency_hz, [10e6, 11e6])
    np.testing.assert_array_equal(curves["power"].values, [8.1, 9.2])
    np.testing.assert_array_equal(curves["efficiency"].values, [23.2, 25])
    assert curves["efficiency"].unit == "%"


@pytest.mark.parametrize(
    "contents", [
        "f,y,y\n1,3,2\n2,4,5\n",
        "f,x\n1,3\n2,4\n",
        "f,y\n2,3\n1,4\n",
        "f,y\n1,3\n1,4\n",
        "f,y\n1,3\n2,NaN\n",
        "f,y\n1,3\n2,inf\n",
        "f,y\n1,3\n2,\n",
        "f,y\n1,3\n2,4,5\n",
    ],
)
def test_csv_rejects_invalid_input(tmp_path, contents):
    source = tmp_path / "invalid.csv"
    source.write_text(contents, encoding="utf-8")
    with pytest.raises(ValueError):
        load_csv(source, frequency_column="f", frequency_unit="Hz", columns={"y": "dB"})


def test_wrapped_quadrature_with_custom_ports_and_target():
    s = np.zeros((2, 4, 4), dtype=complex)
    s[:, 1, 3] = 0.5 * np.exp(1j * np.deg2rad([175, 0]))
    s[:, 2, 3] = 0.4 * np.exp(1j * np.deg2rad([-175, 178]))
    balance = quadrature_balance(Network([1, 2], s), input_port=4, output_ports=(2, 3), target_phase_deg=-177)
    np.testing.assert_allclose(balance.amplitude_signed_db.values, 20 * np.log10(0.4 / 0.5))
    assert np.all(balance.amplitude_absolute_db.values > 0)
    np.testing.assert_allclose(balance.phase_error_deg.values, [-173, -5])
    with pytest.raises(ValueError, match="distinct"):
        quadrature_balance(Network([1, 2], s), input_port=4, output_ports=(2, 4))


def test_metrics_export_to_both_formats(tmp_path):
    network = Network([1, 2, 3], [[[0.5]], [[0.1]], [[0.2]]])
    response = network.return_loss(1)
    stats = summarize(response)
    bandwidth = threshold_bandwidth(response, 10)
    json_path = tmp_path / "metrics.json"
    csv_path = tmp_path / "metrics.csv"
    write_metrics(json_path, stats, bandwidth)
    write_metrics(csv_path, stats, bandwidth)

    metrics = json.loads(json_path.read_text())
    with csv_path.open(newline="") as stream:
        table = list(csv.DictReader(stream))
    assert len(metrics) == len(table)
    assert next(row for row in metrics if row["metric"] == "ripple")["unit"] == "dB"
    interval = next(row for row in metrics if row["metric"] == "bandwidth")
    assert interval["right_edge"] == "sweep_limit"
    assert interval["width_is_lower_bound"]
    assert interval["unit"] == "Hz"
