# Implementation

## Layout

```
src/kalman_filter/
├── types.py            GaussianState, FilterResult, SmootherResult (data containers)
├── localization.py     gaspari_cohn correlation tapering function
├── jacobian.py         numerical_jacobian (central differences)
├── applications/
│   ├── radar_tracking.py     RadarTrackingModel, create_3d_radar_tracker
│   ├── finance.py            LocalLinearTrendModel, DynamicHedgeRatioFilter
│   ├── signal_processing.py  LinearForecastAssimilationModel, HarmonicSignalModel
│   ├── navigation.py         GPSIMUNavigationModel, AttitudeHeadingModel
│   ├── robotics.py           WheeledRobotSlipModel, EKFSLAMModel
│   └── aerospace.py          SphericalRadarTrackingModel, DroneFlightModel
├── models/
│   ├── base.py         StateSpaceModel protocol
│   ├── linear.py       LinearModel, constant_velocity_model
│   ├── kinematic.py    constant_acceleration_model, coordinated_turn_model, random_walk_model
│   ├── assimilation.py Lorenz96Model, Lorenz63Model (geophysical data assimilation)
│   ├── sensors.py      SensorStream, merge_sensor_streams, wrap_angle, bearing_residual
│   └── nonlinear.py    NonlinearModel (f, h, optional Jacobians, residual wrapping)
├── filters/
│   ├── base.py         BaseFilter: predict / update / step / run
│   ├── kalman.py       KalmanFilter (linear-Gaussian optimal filter)
│   ├── extended.py     ExtendedKalmanFilter (1st-order Jacobian linearization)
│   ├── iterated.py     IteratedExtendedKalmanFilter (local Gauss-Newton MAP update)
│   ├── unscented.py    UnscentedKalmanFilter (Scaled Unscented Transform)
│   ├── ensemble.py     EnsembleKalmanFilter (Monte-Carlo EnKF with spatial localization)
│   └── smoother.py     rts_smooth (Rauch-Tung-Striebel fixed-interval backward smoother)
├── simulation.py       simulate(): ground truth + noisy measurements with channel dropouts
└── metrics.py          rmse, mae, nees, chi2_consistency_test, autocorrelation, whiteness_test
examples/               runnable multi-sensor, tracking, and data assimilation benchmarks
tests/                  comprehensive pytest test suite
```

## Design Architecture

### 1. Separation of Models and Filters

A state-space model defines the physical problem:

- `propagate(x, u)`: state transition $f(x, u)$.
- `measure(x)`: observation mapping $h(x)$.
- `Q`: process noise covariance matrix $(n \times n)$.
- `R`: measurement noise covariance matrix $(m \times m)$.
- `residual(z, z_pred)`: innovation calculation with optional angular wrapping.
- Optional Jacobians: `state_jacobian(x, u)` and `measurement_jacobian(x)`.

Filters consume only the `StateSpaceModel` protocol. Any custom simulation, differential equation solver, or physical apparatus implementing this protocol operates seamlessly with all filters.

### 2. Multi-Channel Sensor Fusion & Missing Data (NaNs)

Multi-sensor systems frequently operate with asynchronous clocks, varying sample rates, and transmission dropouts.
In `kalman_filter`:

- Measurements are vectors of shape `(m,)` or sequences of shape `(T, m)`.
- A channel that failed to report at time step `k` is indicated by `NaN`.
- In `BaseFilter.update()`, `UnscentedKalmanFilter.update()`, and `EnsembleKalmanFilter.update()`:
  - Active indices `observed = np.flatnonzero(~np.isnan(z))` are isolated.
  - Submatrices $H_{\text{obs}}$, $R_{\text{obs}}$, and $\nu_{\text{obs}}$ are extracted.
  - The Kalman gain and belief updates proceed cleanly without matrix resizing or error.
  - If all channels are missing at step `k`, the filter propagates the prior without updating.

### 3. Estimator Taxonomy

| Filter       | Class                            | Propagation                  | Update Mechanism                         | Computational Cost                 |
| ------------ | -------------------------------- | ---------------------------- | ---------------------------------------- | ---------------------------------- |
| Linear KF    | `KalmanFilter`                 | $F x + B u$                | Exact linear Kalman gain                 | $O(n^3 + m^3)$                   |
| Extended KF  | `ExtendedKalmanFilter`         | $f(x, u)$                  | 1st-order Jacobian linearization         | $O(n^3 + m^3)$ + Jacobians       |
| Iterated EKF | `IteratedExtendedKalmanFilter` | $f(x, u)$                  | Gauss-Newton iteration on $h(x)$         | $O(K \cdot m^3)$                 |
| Unscented KF | `UnscentedKalmanFilter`        | $2n+1$ sigma points        | Statistical covariance matching          | $O(n^3 + m^3)$                   |
| Ensemble KF  | `EnsembleKalmanFilter`         | $N$ ensemble members       | Sample covariance + Gaspari-Cohn         | $O(N \cdot n + m^3)$             |
| RTS Smoother | `rts_smooth`                   | Backward recursion         | Backward gain $C_k$                      | $O(T \cdot n^3)$                 |

### 4. Covariance Localization for Data Assimilation

In large spatial models (e.g., weather or oceanography where $n \ge 40$ to $10^6$), finite ensemble sizes ($N \ll n$) introduce spurious cross-correlations at long physical distances.
`kalman_filter.localization.gaspari_cohn` provides the standard 5th-order Gaspari-Cohn (1999) compact polynomial tapering function:

$$
\rho_{xy}(r) = \begin{cases}
1 - \frac{5}{3} r^2 + \frac{5}{8} r^3 + \frac{1}{2} r^4 - \frac{1}{4} r^5, & 0 \le r \le 1 \\
4 - 5r + \frac{5}{3} r^2 + \frac{5}{8} r^3 - \frac{1}{2} r^4 + \frac{1}{12} r^5 - \frac{2}{3r}, & 1 < r \le 2 \\
0, & r > 2
\end{cases}
$$

Applying this via Schur product $P_{xy} \leftarrow P_{xy} \odot L_{xy}$ eliminates long-distance noise and prevents filter divergence.

`EnsembleKalmanFilter` applies the taper channel by channel (serial assimilation), so it needs a
diagonal $R$ and calls `measure` $N \cdot m$ times per update. Without localization the channels
are assimilated jointly.

### 5. Angle States and Measurements

Angles are declared through two subtraction functions on `NonlinearModel`:

- `residual_fn(z, z_pred)` for angle measurements (bearing, azimuth).
- `state_residual_fn(a, b)` for angle states (heading, attitude).

```python
from functools import partial

model = NonlinearModel(f, h, Q, R, state_residual_fn=partial(bearing_residual, angle_indices=[2]))
```

The filters, the RTS smoother and the numerical Jacobians use these for every difference, and the
UKF and EnKF align sigma points or members to a common branch before averaging. This assumes the
spread stays within half a turn. A custom `StateSpaceModel` may omit `state_residual`, in which
case states are subtracted plainly.

## Testing & Quality Assurance

Run the test suite:

```bash
pytest
```

Run code formatting and linting:

```bash
ruff check .
```

All code strictly follows Google Python docstring conventions, strict static typing, and PEP-8 line limits.
