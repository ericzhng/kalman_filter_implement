r"""Module: examples.aerospace_tracking

Description: Aerospace applications.
    - :class:`SphericalRadarTrackingModel`: Monte-Carlo comparison of EKF, IEKF and UKF
      acquiring a close target from a very uncertain prior.
    - :class:`DroneFlightModel`: EKF, UKF, EnKF and RTS smoother on a maneuvering drone with
      intermittent position fixes.
    See docs/examples.md.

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
    DroneFlightModel,
    EnsembleKalmanFilter,
    ExtendedKalmanFilter,
    IteratedExtendedKalmanFilter,
    SphericalRadarTrackingModel,
    UnscentedKalmanFilter,
    rmse,
    rts_smooth,
    simulate,
)

logger = logging.getLogger(__name__)

OUTPUT_DIR = Path(__file__).parent / "output"


def main() -> dict[str, float]:
    r"""Runs the spherical radar and drone flight demos.

    Returns:
        Median-over-trials radar position error [m] on the first update and over the
        whole track, and drone position RMSE [m], per estimator.
    """
    # 1. Radar acquisition: precise measurements, very uncertain prior.
    radar = SphericalRadarTrackingModel(
        dt=0.1, range_std=1.0, azimuth_std=0.002, elevation_std=0.002, doppler_std=0.2
    )
    steps, trials = 50, 30
    x0 = np.array([300.0, 200.0, 150.0, -30.0, 15.0, -5.0])
    P0 = np.diag([150.0**2] * 3 + [20.0**2] * 3)
    filters = {
        "EKF": ExtendedKalmanFilter,
        "IEKF": IteratedExtendedKalmanFilter,
        "UKF": UnscentedKalmanFilter,
    }
    errors = {name: np.empty((trials, steps)) for name in filters}
    rng = np.random.default_rng(21)
    for trial in range(trials):
        states, z = simulate(radar, x0, steps, rng)
        x_init = rng.multivariate_normal(x0, P0)
        for name, cls in filters.items():
            result = cls(radar, x_init, P0).run(z)
            errors[name][trial] = np.linalg.norm(
                result.filtered_means[:, :3] - states[1:, :3], axis=1
            )

    metrics: dict[str, float] = {}
    for name, err in errors.items():
        metrics[f"radar_first_{name}"] = float(np.median(err[:, 0]))
        metrics[f"radar_track_{name}"] = float(np.median(np.sqrt(np.mean(err**2, axis=1))))

    # 2. Drone: climbing figure flown with known thrust commands.
    drone = DroneFlightModel(dt=0.05, drag_coeff=0.05, pos_noise_std=0.5, process_std=0.05)
    n_steps = 400
    t = np.arange(n_steps) * drone.dt
    thrust = np.column_stack(
        [3.0 * np.cos(0.8 * t), 3.0 * np.sin(0.5 * t), 9.81 + 0.4 * np.cos(0.4 * t)]
    )
    d0 = np.array([0.0, 0.0, 20.0, 0.0, 2.0, 0.0])
    states, z = simulate(
        drone, d0, n_steps, np.random.default_rng(22), controls=thrust, dropout=np.full(3, 0.3)
    )
    z[200:260] = np.nan  # 3 s without any fix
    truth = states[1:]

    d_init, Pd = np.array([2.0, -2.0, 18.0, 0.0, 0.0, 0.0]), np.diag([4.0] * 6)
    ekf = ExtendedKalmanFilter(drone, d_init, Pd).run(z, controls=thrust)
    drone_estimates = {
        "EKF": ekf.filtered_means,
        "UKF": UnscentedKalmanFilter(drone, d_init, Pd).run(z, controls=thrust).filtered_means,
        "EnKF": EnsembleKalmanFilter(
            drone, d_init, Pd, n_members=200, rng=np.random.default_rng(23)
        )
        .run(z, controls=thrust)
        .filtered_means,
        "RTS": rts_smooth(ekf, drone, controls=thrust).smoothed_means,
    }
    for name, means in drone_estimates.items():
        metrics[f"drone_{name}"] = float(np.mean(rmse(means[:, :3], truth[:, :3])))
    for name, value in metrics.items():
        logger.info("%-17s %.4f m", name, value)

    OUTPUT_DIR.mkdir(exist_ok=True)
    fig = plt.figure(figsize=(13, 5))
    ax = fig.add_subplot(1, 2, 1)
    radar_t = np.arange(1, steps + 1) * radar.dt
    for (name, err), style in zip(errors.items(), ("r--", "g-", "m:"), strict=True):
        ax.semilogy(radar_t, np.median(err, axis=0), style, label=name)
    ax.set(
        xlabel="time [s]",
        ylabel="median position error [m]",
        title=f"Radar acquisition ({trials} trials)",
    )
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax3d = fig.add_subplot(1, 2, 2, projection="3d")
    ax3d.plot(*truth[:, :3].T, "k-", label="truth")
    ax3d.plot(*ekf.filtered_means[:, :3].T, "r--", label="EKF")
    ax3d.plot(*drone_estimates["RTS"][:, :3].T, "g-", label="RTS")
    ax3d.set(xlabel="x [m]", ylabel="y [m]", zlabel="z [m]", title="Drone trajectory")
    ax3d.legend()

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "aerospace_tracking.png", dpi=120)
    plt.close(fig)
    logger.info("Saved %s", OUTPUT_DIR / "aerospace_tracking.png")
    return metrics


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
