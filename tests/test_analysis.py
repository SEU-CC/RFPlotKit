from dataclasses import astuple

import numpy as np
import pytest

from rfplotkit import Trace, relative_bandwidth, summarize, threshold_bandwidth


def trace(x, y, unit="dB"):
    return Trace(x, y, "response", unit)


def test_statistics_interpolate_bounds_and_weight_by_frequency():
    stats = summarize(trace([0, 1, 4], [0, 4, 4]), window_hz=(0.5, 3))
    assert stats.minimum == 2
    assert stats.minimum_hz == 0.5
    assert stats.maximum == 4
    assert stats.maximum_hz == 1
    assert stats.mean == pytest.approx(3.8)
    assert stats.ripple == 2


def test_disconnected_passbands_use_interpolated_inner_edges():
    bands = threshold_bandwidth(trace([1, 2, 3, 4, 5], [-12, -8, -12, -8, -12]), -10)
    assert [astuple(band) for band in bands.bands] == [
        (1.5, 2.5, "crossing", "crossing"),
        (3.5, 4.5, "crossing", "crossing"),
    ]
    assert [band.width_hz for band in bands.bands] == [1, 1]
    assert not any(band.censored for band in bands.bands)


def test_absolute_reflection_and_relative_window_peak_have_distinct_thresholds():
    source = trace([1, 2, 3, 4], [-12, -6, -4, -8])
    absolute = threshold_bandwidth(source, -10, relation="below")
    relative = relative_bandwidth(source, window_hz=(1, 2.5))
    assert absolute.threshold == -10
    assert astuple(absolute.bands[0]) == (1, pytest.approx(4 / 3), "sweep_limit", "crossing")
    assert relative.peak == -5
    assert relative.peak_hz == 2.5
    assert relative.threshold == -8
    assert relative.bands[0].right_edge == "window_limit"
    assert relative.bands[0].censored


def test_flat_threshold_and_isolated_touch_are_inclusive():
    source = trace([0, 1, 2, 3, 4, 5, 6], [-2, 0, 0, -2, 0, -2, -2])
    result = threshold_bandwidth(source, 0)
    assert [(band.start_hz, band.stop_hz) for band in result.bands] == [(1, 2), (4, 4)]
    assert threshold_bandwidth(source, 1).bands == ()


def test_clipping_at_both_sweep_and_analysis_window_limits():
    source = trace([1, 2, 3], [1, 1, 1])
    full = threshold_bandwidth(source, 1)
    partial = threshold_bandwidth(source, 1, window_hz=(1, 2.5))
    assert astuple(full.bands[0]) == (1, 3, "sweep_limit", "sweep_limit")
    assert astuple(partial.bands[0]) == (1, 2.5, "sweep_limit", "window_limit")
    assert partial.bands[0].censored


@pytest.mark.parametrize("window", [(0, 2), (2, 4), (2, 2), (3, 1), (np.nan, 2)])
def test_invalid_window_and_extrapolation_are_rejected(window):
    with pytest.raises(ValueError, match="window"):
        summarize(trace([1, 2, 3], [1, 3, 4]), window_hz=window)


@pytest.mark.parametrize(
    ("x", "y"), [
        ([1, 1], [0, 1]), ([2, 1], [0, 1]), ([-1, 2], [0, 1]),
        ([1, np.inf], [0, 1]), ([1, 2], [0, np.nan]),
        ([1, 2], [0, np.inf]), ([1, 2], [0]), ([1], [0]),
    ],
)
def test_invalid_samples_are_rejected(x, y):
    with pytest.raises(ValueError):
        trace(x, y)


@pytest.mark.parametrize("drop", [0, -1, np.nan, np.inf])
def test_invalid_relative_drop_is_rejected(drop):
    with pytest.raises(ValueError, match="drop"):
        relative_bandwidth(trace([1, 2], [1, 2]), drop_db=drop)


def test_relative_peak_requires_logarithmic_unit():
    with pytest.raises(ValueError, match="dB"):
        relative_bandwidth(trace([1, 2], [50, 55], unit="%"))


@pytest.mark.parametrize("threshold", [np.inf, -np.inf, np.nan])
def test_absolute_threshold_requires_finite_input(threshold):
    with pytest.raises(ValueError, match="threshold"):
        threshold_bandwidth(trace([1, 2], [-8, -7]), threshold)
