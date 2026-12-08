r"""Module: examples.navigation_fusion

Description: Navigation and sensor-fusion applications.
    - :class:`GPSIMUNavigationModel`: 50 Hz IMU with 1 Hz GPS and an outage; EKF, UKF and the
      RTS smoother.
    - :class:`AttitudeHeadingModel`: EKF, IEKF and UKF converging from a large attitude error.
    The models wrap angles but the UKF and RTS smoother average them linearly, so both
    trajectories keep every angle well inside ``(-pi, pi)``. See docs/examples.md.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-07
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from kalman_filter import (  # noqa: E402
    AttitudeHeadingModel,
    ExtendedKalmanFilter,
    GPSIMUNavigationModel,
    IteratedExtendedKalmanFilter,
    UnscentedKalmanFilter,
    rmse,
    rts_smooth,
    simulate,
)

logger = logging.getLogger(__name__)

OUTPUT_DIR = Path(__file__).parent / "output"


def main() -> dict[str, float]:
    r"""Runs the GPS/IMU and attitude estimation demos.

    Returns:
        GPS/IMU position RMSE [m] and attitude angle RMSE [rad] per estimator.
    """
    # 1. GPS/IMU: state [px, py, vx, vy, bax, bay, psi], control [ax, ay, yaw_rate].
    dt, steps = 0.02, 2000
    nav = GPSIMUNavigationModel(dt=dt)
    t = np.arange(steps) * dt
    controls = np.column_stack(
        [0.8 * np.sin(0.3 * t), 0.4 * np.cos(0.5 * t), 0.25 * np.sin(0.4 * t)]
    )
    x0 = np.array([0.0, 0.0, 8.0, 0.0, 0.3, -0.2, 0.0])
    states, z = simulate(nav, x0, steps, np.random.default_rng(7), controls=controls)
    truth = states[1:]

    # GPS reports at 1 Hz and is unavailable between 20 s and 28 s.
    keep = np.zeros(steps, dtype=bool)
    keep[49::50] = True
    keep[1000:1400] = False
    z[~keep] = np.nan

    x_init = np.array([2.0, -2.0, 7.0, 0.5, 0.0, 0.0, 0.2])
    P0 = np.diag([9.0, 9.0, 1.0, 1.0, 0.25, 0.25, 0.1])
    ekf = ExtendedKalmanFilter(nav, x_init, P0).run(z, controls=controls)
    ukf = UnscentedKalmanFilter(nav, x_init, P0).run(z, controls=controls)
    smoothed = rts_smooth(ekf, nav, controls=controls)

    nav_estimates = {
        "EKF": ekf.filtered_means,
        "UKF": ukf.filtered_means,
        "RTS": smoothed.smoothed_means,
    }
    metrics = {
        f"nav_{name}": float(np.mean(rmse(means[:, :2], truth[:, :2])))
        for name, means in nav_estimates.items()
    }

    # 2. Attitude: state [roll, pitch, yaw, bp, bq, br], control = gyro rates.
    att = AttitudeHeadingModel(dt=0.02)
    att_steps = 500
    ta = np.arange(att_steps) * att.dt
    gyro = np.column_stack([0.4 * np.sin(1.1 * ta), 0.3 * np.cos(0.9 * ta), 0.5 * np.sin(0.6 * ta)])
    a0 = np.array([0.3, -0.2, 0.5, 0.05, -0.04, 0.03])
    att_states, att_z = simulate(att, a0, att_steps, np.random.default_rng(8), controls=gyro)
    att_truth = att_states[1:]

    a_init = np.array([-0.8, 0.7, -1.2, 0.0, 0.0, 0.0])  # badly wrong start
    Pa = np.diag([1.0, 0.5, 2.0, 0.01, 0.01, 0.01])
    att_results = {
        "EKF": ExtendedKalmanFilter(att, a_init, Pa).run(att_z, controls=gyro),
        "IEKF": IteratedExtendedKalmanFilter(att, a_init, Pa).run(att_z, controls=gyro),
        "UKF": UnscentedKalmanFilter(att, a_init, Pa).run(att_z, controls=gyro),
    }
    for name, res in att_results.items():
        metrics[f"att_{name}"] = float(np.mean(rmse(res.filtered_means[:, :3], att_truth[:, :3])))
    for name, value in metrics.items():
        logger.info("%-9s RMSE %.4f", name, value)

    OUTPUT_DIR.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    fixes = z[keep]
    axes[0].plot(truth[:, 0], truth[:, 1], "k-", label="truth")
    axes[0].plot(fixes[:, 0], fixes[:, 1], "b.", label="GPS fixes")
    for (name, means), style in zip(nav_estimates.items(), ("r--", "m:", "g-"), strict=True):
        axes[0].plot(means[:, 0], means[:, 1], style, label=name)
        axes[1].plot(t, np.linalg.norm(means[:, :2] - truth[:, :2], axis=1), style, label=name)
    axes[0].set(xlabel="x [m]", ylabel="y [m]", title="GPS/IMU trajectory")
    axes[1].axvspan(20.0, 28.0, color="gray", alpha=0.2, label="GPS outage")
    axes[1].set(xlabel="time [s]", ylabel="position error [m]", title="GPS/IMU position error")

    for (name, res), style in zip(att_results.items(), ("r--", "g-", "m:"), strict=True):
        error = np.linalg.norm(res.filtered_means[:, :3] - att_truth[:, :3], axis=1)
        axes[2].semilogy(ta, error, style, label=name)
    axes[2].set(xlabel="time [s]", ylabel="angle error [rad]", title="Attitude convergence")
    for ax in axes:
        ax.legend()
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "navigation_fusion.png", dpi=120)
    plt.close(fig)
    logger.info("Saved %s", OUTPUT_DIR / "navigation_fusion.png")
    return metrics


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
