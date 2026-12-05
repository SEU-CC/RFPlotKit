"""Flat, unit-bearing metric reports for JSON and CSV consumers."""

import csv
import json
from pathlib import Path

from .analysis import Bandwidth, CurveStats


def write_metrics(path: str | Path, *results: CurveStats | Bandwidth) -> None:
    """Write statistics and bandwidth records to a .csv or .json file."""
    if not results:
        raise ValueError("at least one statistics or bandwidth result is required")
    target = Path(path)
    extension = target.suffix.lower()
    if extension not in (".csv", ".json"):
        raise ValueError("metric output must end with .csv or .json")

    fields = (
        "label", "metric", "value", "unit", "frequency_hz", "window_start_hz", "window_stop_hz",
        "threshold", "threshold_unit", "relation", "peak", "peak_hz", "relative_drop_db",
        "interval_start_hz", "interval_stop_hz", "left_edge", "right_edge", "width_is_lower_bound",
    )
    rows = []
    for result in results:
        start, stop = result.window_hz
        common = dict(label=result.label, window_start_hz=start, window_stop_hz=stop)
        if isinstance(result, CurveStats):
            rows.extend([
                dict(common, metric="minimum", value=result.minimum, unit=result.unit, frequency_hz=result.minimum_hz),
                dict(common, metric="maximum", value=result.maximum, unit=result.unit, frequency_hz=result.maximum_hz),
                dict(common, metric="mean", value=result.mean, unit=result.unit),
                dict(common, metric="ripple", value=result.ripple, unit=result.ripple_unit),
            ])
            continue
        level = dict(
            common, threshold=result.threshold, threshold_unit=result.unit, relation=result.relation,
            peak=result.peak, peak_hz=result.peak_hz, relative_drop_db=result.drop_db,
        )
        rows.append(dict(level, metric="band_count", value=len(result.bands), unit="1"))
        for band in result.bands:
            rows.append(dict(
                level, metric="bandwidth", value=band.width_hz, unit="Hz", interval_start_hz=band.start_hz,
                interval_stop_hz=band.stop_hz, left_edge=band.left_edge, right_edge=band.right_edge,
                width_is_lower_bound=band.censored,
            ))
    with target.open("w", encoding="utf-8", newline="") as stream:
        if extension == ".json":
            json.dump(rows, stream, indent=2, allow_nan=False, ensure_ascii=False)
            stream.write("\n")
        else:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
