r"""Module: examples.radar_tracking_smoothing

Description: 3D maneuvering-target tracking with the :func:`create_3d_radar_tracker` model.
    Compares the Kalman filter, a stochastic EnKF and the RTS smoother when the radar loses
    the target for several seconds. See docs/examples.md.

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
    EnsembleKalmanFilter,
    KalmanFilter,
    create_3d_radar_tracker,
    rmse,
    rts_smooth,
    simulate,
)

logger = logging.getLogger(__name__)

OUTPUT_DIR = Path(__file__).parent / "output"


def main() -> dict[str, float]:
    r"""Runs the 3D radar tracking demo.

    Returns:
        Mean 3D position RMSE [m] for the raw detections and each estimator.
    """
    dt, steps = 0.1, 300
    model = create_3d_radar_tracker(dt=dt, pos_std=10.0, vel_std=1.0, jerk_std=0.5)
    x0 = np.array([0.0, 0.0, 1000.0, 80.0, 40.0, 5.0, 0.0, 0.0, 0.0])
    states, z = simulate(model, x0, steps, np.random.default_rng(0))
    truth = states[1:]

    # The target is lost completely between 12 s and 18 s.
    outage = slice(120, 180)
    z[outage] = np.nan

    x_init = np.zeros(9)
    x_init[:6] = [50.0, -50.0, 950.0, 60.0, 60.0, 0.0]
    P0 = np.diag([100.0**2] * 3 + [30.0**2] * 3 + [5.0**2] * 3)

    kf = KalmanFilter(model, x_init, P0).run(z)
    enkf = EnsembleKalmanFilter(model, x_init, P0, n_members=300, rng=np.random.default_rng(1)).run(
        z
    )
    smoothed = rts_smooth(kf, model)

    estimates = {
        "KF": kf.filtered_means,
        "EnKF": enkf.filtered_means,
        "RTS": smoothed.smoothed_means,
    }
    metrics = {"raw": float(np.mean(rmse(z[:, :3], truth[:, :3])))}
    for name, means in estimates.items():
        metrics[name] = float(np.mean(rmse(means[:, :3], truth[:, :3])))
    for name, value in metrics.items():
        logger.info("%-4s mean position RMSE: %7.3f m", name, value)

    OUTPUT_DIR.mkdir(exist_ok=True)
    times = np.arange(1, steps + 1) * dt
    fig = plt.figure(figsize=(12, 5))
    ax3d = fig.add_subplot(1, 2, 1, projection="3d")
    ax3d.plot(*truth[:, :3].T, "k-", label="truth")
    ax3d.plot(*kf.filtered_means[:, :3].T, "r--", label="KF")
    ax3d.plot(*smoothed.smoothed_means[:, :3].T, "g-", label="RTS")
    ax3d.set(xlabel="x [m]", ylabel="y [m]", zlabel="z [m]", title="3D trajectory")
    ax3d.legend()

    ax = fig.add_subplot(1, 2, 2)
    for (name, means), style in zip(estimates.items(), ("r--", "b:", "g-"), strict=True):
        ax.semilogy(times, np.linalg.norm(means[:, :3] - truth[:, :3], axis=1), style, label=name)
    ax.axvspan(times[outage.start], times[outage.stop - 1], color="gray", alpha=0.2, label="outage")
    ax.set(xlabel="time [s]", ylabel="position error [m]", title="Error through radar outage")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "radar_tracking_smoothing.png", dpi=120)
    plt.close(fig)
    logger.info("Saved %s", OUTPUT_DIR / "radar_tracking_smoothing.png")
    return metrics


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
