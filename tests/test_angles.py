r"""Module: tests.test_angles

Description: Filters and the smoother must give the same answers when an angle state or
    angle measurement crosses the +/- pi branch cut.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-07
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from collections.abc import Callable

import numpy as np
import pytest

from kalman_filter import (
    AttitudeHeadingModel,
    BaseFilter,
    EKFSLAMModel,
    EnsembleKalmanFilter,
    ExtendedKalmanFilter,
    GPSIMUNavigationModel,
    IteratedExtendedKalmanFilter,
    NonlinearModel,
    UnscentedKalmanFilter,
    WheeledRobotSlipModel,
    rts_smooth,
    wrap_angle,
)
from kalman_filter.types import FloatArray

DT = 0.1


def _wrap_first(a: FloatArray, b: FloatArray) -> FloatArray:
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    diff[0] = wrap_angle(diff[0])
    return diff


def _heading_model() -> NonlinearModel:
    """State ``[heading, rate]``, wrapped heading measurement."""
    return NonlinearModel(
        f=lambda x, u: np.array([wrap_angle(x[0] + DT * x[1]), x[1]]),
        h=lambda x: np.array([wrap_angle(x[0])]),
        Q=np.diag([1e-3, 1e-3]),
        R=np.array([[0.04]]),
        residual_fn=_wrap_first,
        state_residual_fn=_wrap_first,
    )


def _make(
    cls: type[BaseFilter], model: NonlinearModel, x0: FloatArray, P0: FloatArray
) -> BaseFilter:
    if cls is EnsembleKalmanFilter:
        return EnsembleKalmanFilter(model, x0, P0, n_members=200, rng=np.random.default_rng(1))
    if cls is UnscentedKalmanFilter:
        return UnscentedKalmanFilter(model, x0, P0, alpha=1.0)
    return cls(model, x0, P0)


@pytest.mark.parametrize(
    "cls",
    [
        ExtendedKalmanFilter,
        IteratedExtendedKalmanFilter,
        UnscentedKalmanFilter,
        EnsembleKalmanFilter,
    ],
)
def test_estimates_are_invariant_to_rotation_across_branch_cut(cls: type[BaseFilter]) -> None:
    model = _heading_model()
    rng = np.random.default_rng(0)
    true_heading = -0.5 + 0.4 * DT * np.arange(1, 31)
    z = (true_heading + rng.normal(0.0, 0.2, 30))[:, None]
    x0, P0 = np.array([-0.5, 0.0]), np.diag([0.2, 0.2])

    def run(offset: float) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        shifted = np.asarray(wrap_angle(z + offset))
        start = np.array([wrap_angle(x0[0] + offset), x0[1]])
        result = _make(cls, model, start, P0).run(shifted)
        smoothed = rts_smooth(result, model)
        return (
            result.filtered_means,
            result.filtered_covs,
            smoothed.smoothed_means,
            smoothed.smoothed_covs,
        )

    reference = run(0.0)
    for offset in (np.pi, -np.pi + 0.3):
        rotated = run(offset)
        for index in (0, 2):  # means
            means = rotated[index]
            assert np.all(np.abs(means[:, 0]) <= np.pi)
            expected = reference[index] + np.array([offset, 0.0])
            error = np.array([_wrap_first(m, e) for m, e in zip(means, expected, strict=True)])
            np.testing.assert_allclose(error, 0.0, rtol=0.0, atol=1e-6)
        for index in (1, 3):  # covariances
            np.testing.assert_allclose(rotated[index], reference[index], rtol=0.0, atol=1e-6)


@pytest.mark.parametrize(
    ("factory", "angles"),
    [
        (lambda: GPSIMUNavigationModel(), [6]),
        (lambda: AttitudeHeadingModel(), [0, 2]),
        (lambda: WheeledRobotSlipModel(), [2]),
        (lambda: EKFSLAMModel(num_landmarks=2), [2]),
    ],
    ids=["gps_imu", "attitude", "wheel_slip", "slam"],
)
def test_application_state_jacobian_at_branch_cut(
    factory: Callable[[], NonlinearModel], angles: list[int]
) -> None:
    model = factory()
    for index in angles:
        x = np.zeros(model.state_dim)
        x[index] = np.pi
        jacobian = model.state_jacobian(x)
        assert np.max(np.abs(jacobian)) < 50.0
        assert jacobian[index, index] == pytest.approx(1.0, abs=1e-6)

        near, far = x.copy(), x.copy()
        near[index], far[index] = np.pi - 0.01, -np.pi + 0.01
        assert model.state_residual(far, near)[index] == pytest.approx(0.02, abs=1e-9)
