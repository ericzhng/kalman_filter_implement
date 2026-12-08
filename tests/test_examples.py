r"""Module: tests.test_examples

Description: Runs every application example and checks the comparisons the docs describe.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-07
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("matplotlib")

EXAMPLES_DIR = Path(__file__).parents[1] / "examples"


def run_example(name: str, output_dir: Path) -> dict[str, float]:
    spec = importlib.util.spec_from_file_location(name, EXAMPLES_DIR / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.OUTPUT_DIR = output_dir
    metrics = module.main()
    assert all(np.isfinite(value) for value in metrics.values()), metrics
    assert (output_dir / f"{name}.png").is_file()
    return metrics


def test_radar_tracking_smoothing(tmp_path: Path) -> None:
    m = run_example("radar_tracking_smoothing", tmp_path)
    assert m["RTS"] < m["KF"] < m["raw"]
    assert m["EnKF"] == pytest.approx(m["KF"], rel=0.1)


def test_finance_trend_hedging(tmp_path: Path) -> None:
    m = run_example("finance_trend_hedging", tmp_path)
    assert m["trend_RTS"] < m["trend_KF"] < m["trend_raw"]
    assert m["kf_mismatch"] == pytest.approx(0.0, abs=1e-9)
    assert m["beta_EnKF"] == pytest.approx(m["beta_KF"], rel=0.1)


def test_signal_forecast_assimilation(tmp_path: Path) -> None:
    m = run_example("signal_forecast_assimilation", tmp_path)
    assert m["signal_RTS"] < m["signal_KF"] < m["signal_raw"]
    assert m["innovations_white"] == 1.0
    assert m["field_KF"] < m["field_EnKF320"] < m["field_EnKF80"] < m["field_EnKF20"]
    assert m["field_LEnKF20"] < m["field_EnKF80"]


def test_navigation_fusion(tmp_path: Path) -> None:
    m = run_example("navigation_fusion", tmp_path)
    assert m["nav_RTS"] < m["nav_EKF"]
    assert m["att_IEKF"] < m["att_EKF"]
    assert m["att_UKF"] < m["att_EKF"]


def test_robotics_slip_slam(tmp_path: Path) -> None:
    m = run_example("robotics_slip_slam", tmp_path)
    for name in ("EKF", "UKF", "EnKF"):
        assert m[f"slip_{name}"] < 0.05
    assert m["slam_map_IEKF"] < m["slam_map_UKF"] < m["slam_map_EKF"]


def test_aerospace_tracking(tmp_path: Path) -> None:
    m = run_example("aerospace_tracking", tmp_path)
    assert m["radar_track_IEKF"] < m["radar_track_UKF"] < m["radar_track_EKF"]
    assert m["drone_RTS"] < m["drone_EKF"]
