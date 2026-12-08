r"""Module: examples.robotics_slip_slam

Description: Robotics applications.
    - :class:`WheeledRobotSlipModel`: EKF, UKF and EnKF detecting a sudden left-wheel slip.
    - :class:`EKFSLAMModel`: EKF, IEKF and UKF SLAM with a field-of-view limited sensor.
    The models wrap angles but the UKF and EnKF average them linearly, so the robot weaves
    instead of circling and the sensor does not see directly behind. See docs/examples.md.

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
    EKFSLAMModel,
    EnsembleKalmanFilter,
    ExtendedKalmanFilter,
    IteratedExtendedKalmanFilter,
    UnscentedKalmanFilter,
    WheeledRobotSlipModel,
    rmse,
    simulate,
)

logger = logging.getLogger(__name__)

OUTPUT_DIR = Path(__file__).parent / "output"


def main() -> dict[str, float]:
    r"""Runs the wheel-slip and SLAM demos.

    Returns:
        Slip and position RMSE for the slip problem, and pose position and landmark
        RMSE [m] for the SLAM problem, per estimator.
    """
    # 1. Wheel slip: the left wheel hits a slippery patch at t = 10 s.
    rng = np.random.default_rng(11)
    robot = WheeledRobotSlipModel(
        wheelbase=0.5, dt=0.05, slip_drift_std=0.2, meas_pos_std=0.05, meas_heading_std=0.02
    )
    steps = 400
    t = np.arange(1, steps + 1) * robot.dt
    wheels = np.column_stack([1.0 - 0.2 * np.sin(0.6 * t), 1.0 + 0.2 * np.sin(0.6 * t)])

    truth = np.empty((steps, 5))
    x = np.zeros(5)
    for k in range(steps):
        x[3] = 0.3 if t[k] >= 10.0 else 0.0
        x = robot.propagate(x, wheels[k])
        truth[k] = x
    z = truth[:, :3] + rng.multivariate_normal(np.zeros(3), robot.R, size=steps)

    x_init, P0 = np.zeros(5), np.diag([0.01, 0.01, 0.01, 0.04, 0.04])
    slip_results = {
        "EKF": ExtendedKalmanFilter(robot, x_init, P0).run(z, controls=wheels),
        "UKF": UnscentedKalmanFilter(robot, x_init, P0).run(z, controls=wheels),
        "EnKF": EnsembleKalmanFilter(
            robot, x_init, P0, n_members=200, rng=np.random.default_rng(12)
        ).run(z, controls=wheels),
    }
    metrics: dict[str, float] = {}
    for name, res in slip_results.items():
        metrics[f"slip_{name}"] = float(np.mean(rmse(res.filtered_means[:, 3:], truth[:, 3:])))
        metrics[f"slip_pos_{name}"] = float(np.mean(rmse(res.filtered_means[:, :2], truth[:, :2])))

    # 2. SLAM: weave past landmarks that are only visible nearby and not directly behind.
    landmarks = np.array(
        [[3.0, 5.0], [6.0, -5.0], [11.0, 6.0], [15.0, -4.0], [20.0, 5.0], [24.0, -5.0]]
    )
    slam = EKFSLAMModel(num_landmarks=len(landmarks), dt=0.1)
    slam_steps = 250
    ts = np.arange(slam_steps) * slam.dt
    commands = np.column_stack([np.ones(slam_steps), 0.35 * np.cos(0.5 * ts)])
    s0 = np.concatenate([[0.0, 0.0, 0.0], landmarks.ravel()])
    states, zs = simulate(slam, s0, slam_steps, np.random.default_rng(13), controls=commands)
    slam_truth = states[1:]

    for k in range(slam_steps):
        ideal = slam.measure(slam_truth[k])
        visible = (ideal[0::2] < 12.0) & (np.abs(ideal[1::2]) < 2.2)
        zs[k, np.repeat(~visible, 2)] = np.nan

    s_init = s0.copy()
    s_init[3:] += np.random.default_rng(14).normal(0.0, 1.5, size=2 * len(landmarks))
    Ps = np.diag(np.concatenate([[0.01, 0.01, 0.001], np.full(2 * len(landmarks), 1.5**2)]))
    slam_results = {
        "EKF": ExtendedKalmanFilter(slam, s_init, Ps).run(zs, controls=commands),
        "IEKF": IteratedExtendedKalmanFilter(slam, s_init, Ps).run(zs, controls=commands),
        "UKF": UnscentedKalmanFilter(slam, s_init, Ps).run(zs, controls=commands),
    }
    for name, res in slam_results.items():
        metrics[f"slam_pose_{name}"] = float(
            np.mean(rmse(res.filtered_means[:, :2], slam_truth[:, :2]))
        )
        final_map = res.filtered_means[-1, 3:].reshape(-1, 2)
        metrics[f"slam_map_{name}"] = float(np.sqrt(np.mean((final_map - landmarks) ** 2)))
    for name, value in metrics.items():
        logger.info("%-15s RMSE %.4f", name, value)

    OUTPUT_DIR.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(t, truth[:, 3], "k-", label="true left slip")
    for (name, res), style in zip(slip_results.items(), ("r--", "g-", "b:"), strict=True):
        axes[0].plot(t, res.filtered_means[:, 3], style, label=name)
    axes[0].set(xlabel="time [s]", ylabel="slip factor", title="Left-wheel slip estimate")

    axes[1].plot(slam_truth[:, 0], slam_truth[:, 1], "k-", label="true path")
    axes[1].plot(*landmarks.T, "k*", ms=12, label="true landmarks")
    axes[1].plot(*s_init[3:].reshape(-1, 2).T, "o", color="gray", label="initial guess")
    for (name, res), style, marker in zip(
        slam_results.items(), ("r--", "g-", "m:"), ("rx", "g+", "m."), strict=True
    ):
        axes[1].plot(res.filtered_means[:, 0], res.filtered_means[:, 1], style, label=name)
        axes[1].plot(*res.filtered_means[-1, 3:].reshape(-1, 2).T, marker, ms=9)
    axes[1].set(xlabel="x [m]", ylabel="y [m]", title="SLAM path and map", aspect="equal")
    for ax in axes:
        ax.legend()
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "robotics_slip_slam.png", dpi=120)
    plt.close(fig)
    logger.info("Saved %s", OUTPUT_DIR / "robotics_slip_slam.png")
    return metrics


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
