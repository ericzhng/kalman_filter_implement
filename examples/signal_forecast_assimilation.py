r"""Module: examples.signal_forecast_assimilation

Description: Linear signal-processing and meteorology applications.
    - :class:`HarmonicSignalModel`: Kalman filter and RTS smoother denoising a sinusoid, with
      an innovation whiteness test.
    - :class:`LinearForecastAssimilationModel`: exact Kalman filter as the reference for
      EnKFs of increasing ensemble size and a small Gaspari-Cohn localized EnKF.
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
    BaseFilter,
    EnsembleKalmanFilter,
    HarmonicSignalModel,
    KalmanFilter,
    LinearForecastAssimilationModel,
    gaspari_cohn,
    rts_smooth,
    simulate,
    whiteness_test,
)

logger = logging.getLogger(__name__)

OUTPUT_DIR = Path(__file__).parent / "output"
ENSEMBLE_SIZES = (20, 80, 320)


def main() -> dict[str, float]:
    r"""Runs the harmonic denoising and forecast assimilation demos.

    Returns:
        Signal and field RMSE per estimator, and ``innovations_white`` (1.0 if the
        harmonic filter innovations pass the whiteness test).
    """
    rng = np.random.default_rng(5)

    # 1. Harmonic signal: 5 Hz carrier sampled at 100 Hz.
    harmonic = HarmonicSignalModel(freq_hz=5.0, dt=0.01, q_std=0.02, r_std=0.5)
    states, z = simulate(harmonic, np.array([1.0, 0.0]), 400, rng)
    signal = states[1:, 0]
    kf = KalmanFilter(harmonic, np.zeros(2), np.eye(2)).run(z)
    rts = rts_smooth(kf, harmonic)
    # Skip the first 50 samples, where the gain is still settling.
    is_white, _ = whiteness_test(kf.innovations[50:, 0], max_lag=5)

    # 2. Advection-diffusion field: 80 cells observed by 40 stations.
    num_grid = 80
    field = LinearForecastAssimilationModel(
        num_grid=num_grid,
        dt=0.5,
        advection_velocity=0.5,
        diffusion_coeff=0.2,
        process_std=0.1,
        obs_std=0.3,
    )
    cells = np.arange(num_grid)
    x0 = 3.0 * np.exp(-0.5 * ((cells - 20) / 5.0) ** 2) + np.sin(4 * np.pi * cells / num_grid)
    truth_states, obs = simulate(field, x0, 150, rng)
    truth = truth_states[1:]

    start, P0 = np.zeros(num_grid), np.eye(num_grid)
    runs: dict[str, BaseFilter] = {"KF": KalmanFilter(field, start, P0)}
    for size in ENSEMBLE_SIZES:
        runs[f"EnKF{size}"] = EnsembleKalmanFilter(
            field, start, P0, n_members=size, rng=np.random.default_rng(6)
        )
    gap = np.abs(cells[:, None] - field.obs_idx[None, :])
    taper = gaspari_cohn(np.minimum(gap, num_grid - gap), cutoff=6.0)  # periodic domain
    runs["LEnKF20"] = EnsembleKalmanFilter(
        field,
        start,
        P0,
        n_members=20,
        rng=np.random.default_rng(6),
        localization_matrix=taper,
    )
    results = {name: estimator.run(obs) for name, estimator in runs.items()}
    errors = {
        name: np.sqrt(np.mean((res.filtered_means - truth) ** 2, axis=1))
        for name, res in results.items()
    }

    metrics = {
        "signal_raw": float(np.sqrt(np.mean((z[:, 0] - signal) ** 2))),
        "signal_KF": float(np.sqrt(np.mean((kf.filtered_means[:, 0] - signal) ** 2))),
        "signal_RTS": float(np.sqrt(np.mean((rts.smoothed_means[:, 0] - signal) ** 2))),
        "innovations_white": float(is_white),
    }
    for name, series in errors.items():
        metrics[f"field_{name}"] = float(series[20:].mean())
    for name, value in metrics.items():
        logger.info("%-17s %.4f", name, value)

    OUTPUT_DIR.mkdir(exist_ok=True)
    fig, axes = plt.subplots(3, 1, figsize=(11, 10))
    t = np.arange(1, 401) * 0.01
    axes[0].plot(t, z[:, 0], ".", color="gray", ms=3, label="noisy")
    axes[0].plot(t, signal, "k-", label="truth")
    axes[0].plot(t, kf.filtered_means[:, 0], "r--", label="KF")
    axes[0].plot(t, rts.smoothed_means[:, 0], "g-", label="RTS")
    axes[0].set(xlabel="time [s]", ylabel="amplitude", title="Harmonic signal denoising")
    axes[0].legend(ncol=4)

    axes[1].plot(cells, truth[-1], "k-", label="truth")
    axes[1].plot(field.obs_idx, obs[-1], "k.", label="stations")
    for name, style in zip(results, ("g-", "r:", "b--", "m-.", "c-"), strict=True):
        axes[1].plot(cells, results[name].filtered_means[-1], style, label=name)
        axes[2].plot(errors[name], style, label=name)
    axes[1].set(xlabel="grid cell", ylabel="field", title="Final analysis")
    axes[1].legend(ncol=6)
    axes[2].set(xlabel="step", ylabel="RMSE", title="Field error by ensemble size and localization")
    axes[2].legend()
    for ax in axes:
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "signal_forecast_assimilation.png", dpi=120)
    plt.close(fig)
    logger.info("Saved %s", OUTPUT_DIR / "signal_forecast_assimilation.png")
    return metrics


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
