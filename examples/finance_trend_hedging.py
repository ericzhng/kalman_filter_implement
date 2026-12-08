r"""Module: examples.finance_trend_hedging

Description: Quantitative-finance estimation on synthetic data.
    - :class:`LocalLinearTrendModel`: Kalman filter and RTS smoother for level/slope extraction.
    - :class:`DynamicHedgeRatioFilter`: online hedge ratio, cross-checked against a generic
      :class:`KalmanFilter` with a time-varying ``H``, then smoothed and compared with an EnKF.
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
    DynamicHedgeRatioFilter,
    EnsembleKalmanFilter,
    FilterResult,
    KalmanFilter,
    LinearModel,
    LocalLinearTrendModel,
    rmse,
    rts_smooth,
    simulate,
)
from kalman_filter.types import FloatArray  # noqa: E402

logger = logging.getLogger(__name__)

OUTPUT_DIR = Path(__file__).parent / "output"
DELTA = 1e-4
OBS_VAR = 0.25


def run_time_varying_regression(
    estimator: BaseFilter, model: LinearModel, y: FloatArray, x: FloatArray
) -> FilterResult:
    r"""Filters ``y_t = alpha_t + beta_t x_t`` by rewriting ``H`` before every update.

    Args:
        estimator: Filter built on ``model``.
        model: Random-walk model whose ``H`` is overwritten in place.
        y: Dependent prices, shape ``(T,)``.
        x: Independent prices, shape ``(T,)``.

    Returns:
        The forward filtering history, usable with :func:`rts_smooth`.
    """
    T = len(y)
    pm, pP = np.empty((T, 2)), np.empty((T, 2, 2))
    fm, fP = np.empty((T, 2)), np.empty((T, 2, 2))
    innov, nis = np.empty((T, 1)), np.empty(T)
    for k in range(T):
        pred = estimator.predict()
        pm[k], pP[k] = pred.mean, pred.cov
        model.H = np.array([[1.0, x[k]]])
        post = estimator.update(y[k : k + 1])
        fm[k], fP[k] = post.mean, post.cov
        innov[k] = estimator.last_innovation
        nis[k] = estimator.last_nis
    return FilterResult(pm, pP, fm, fP, innov, nis, np.ones(T, dtype=int))


def main() -> dict[str, float]:
    r"""Runs the trend extraction and pairs-trading demos.

    Returns:
        Trend level RMSE, hedge-ratio RMSE per estimator, and the largest difference
        between :class:`DynamicHedgeRatioFilter` and the generic Kalman filter.
    """
    rng = np.random.default_rng(3)
    T = 400

    # 1. Local linear trend: separate a drifting level from noisy prices.
    trend = LocalLinearTrendModel(level_var=0.05, slope_var=1e-3, obs_var=4.0)
    states, prices = simulate(trend, np.array([100.0, 0.2]), T, rng)
    level = states[1:, 0]
    trend_kf = KalmanFilter(trend, np.array([prices[0, 0], 0.0]), np.diag([4.0, 0.1])).run(prices)
    trend_rts = rts_smooth(trend_kf, trend)

    # 2. Pairs trading: the true hedge ratio drifts and jumps half-way (regime change).
    # Prices stay far from zero, so intercept and slope are nearly collinear and the
    # hedge ratio keeps an offset although the spread is small.
    x = 50.0 + np.cumsum(rng.normal(0.0, 0.5, T))
    beta_true = 1.5 + np.cumsum(rng.normal(0.0, 0.002, T))
    beta_true[T // 2 :] += 0.3
    y = 5.0 + beta_true * x + rng.normal(0.0, np.sqrt(OBS_VAR), T)

    hedge = DynamicHedgeRatioFilter(delta=DELTA, obs_noise_var=OBS_VAR, initial_beta=1.0)
    _, betas, spreads = hedge.run(y, x)

    walk = LinearModel(F=np.eye(2), H=np.ones((1, 2)), Q=DELTA * np.eye(2), R=[[OBS_VAR]])
    theta0, P0 = np.array([0.0, 1.0]), np.eye(2)
    generic = run_time_varying_regression(KalmanFilter(walk, theta0, P0), walk, y, x)
    smoothed = rts_smooth(generic, walk)
    enkf = run_time_varying_regression(
        EnsembleKalmanFilter(walk, theta0, P0, n_members=500, rng=np.random.default_rng(4)),
        walk,
        y,
        x,
    )

    metrics = {
        "trend_raw": float(rmse(prices, level[:, None])[0]),
        "trend_KF": float(rmse(trend_kf.filtered_means[:, :1], level[:, None])[0]),
        "trend_RTS": float(rmse(trend_rts.smoothed_means[:, :1], level[:, None])[0]),
        "beta_KF": float(rmse(betas[:, None], beta_true[:, None])[0]),
        "beta_EnKF": float(rmse(enkf.filtered_means[:, 1:], beta_true[:, None])[0]),
        "beta_RTS": float(rmse(smoothed.smoothed_means[:, 1:], beta_true[:, None])[0]),
        "kf_mismatch": float(np.max(np.abs(generic.filtered_means[:, 1] - betas))),
    }
    for name, value in metrics.items():
        logger.info("%-11s %.4g", name, value)

    OUTPUT_DIR.mkdir(exist_ok=True)
    fig, axes = plt.subplots(3, 1, figsize=(11, 10), sharex=True)
    axes[0].plot(prices[:, 0], ".", color="gray", ms=3, label="observed price")
    axes[0].plot(level, "k-", label="true level")
    axes[0].plot(trend_kf.filtered_means[:, 0], "r--", label="KF")
    axes[0].plot(trend_rts.smoothed_means[:, 0], "g-", label="RTS")
    axes[0].set(ylabel="price", title="Local linear trend")
    axes[0].legend()

    axes[1].plot(beta_true, "k-", label="true beta")
    axes[1].plot(betas, "r--", label="KF")
    axes[1].plot(enkf.filtered_means[:, 1], "b:", label="EnKF")
    axes[1].plot(smoothed.smoothed_means[:, 1], "g-", label="RTS")
    axes[1].set(ylabel="hedge ratio", title="Dynamic hedge ratio with a regime change")
    axes[1].legend()

    axes[2].plot(spreads, "m-", lw=0.8)
    axes[2].set(xlabel="step", ylabel="spread", title="One-step-ahead spread")
    for ax in axes:
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "finance_trend_hedging.png", dpi=120)
    plt.close(fig)
    logger.info("Saved %s", OUTPUT_DIR / "finance_trend_hedging.png")
    return metrics


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
