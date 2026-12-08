# Theory

## 1. Problem setting

A hidden state $x_k \in \mathbb{R}^n$ evolves over time and is observed through noisy sensors. Each
sensor contributes one or more **channels**; stacking all channels gives the measurement vector
$z_k \in \mathbb{R}^m$. Given an optional control input $u_k \in \mathbb{R}^p$:

$$
\begin{aligned}
x_k &= f(x_{k-1}, u_k) + w_k, & w_k &\sim \mathcal{N}(0, Q) && \text{(process model)} \\
z_k &= h(x_k) + v_k,          & v_k &\sim \mathcal{N}(0, R) && \text{(measurement model)}
\end{aligned}
$$

where $f$ is the state-transition function, $h$ is the measurement function, and $w_k, v_k$ are
independent zero-mean Gaussian process and measurement noises with covariances
$Q \in \mathbb{R}^{n \times n}$ and $R \in \mathbb{R}^{m \times m}$.

The filter maintains a Gaussian posterior belief over the state given all measurements up to step $k$:

$$
x_k \mid z_{1:k} \sim \mathcal{N}(\hat{x}_k, P_k)
$$

where $\hat{x}_k \in \mathbb{R}^n$ is the **a posteriori** state estimate (mean) and
$P_k \in \mathbb{R}^{n \times n}$ is its error covariance. Throughout this document, a superscript
minus ($^-$) denotes an **a priori** (predicted) quantity conditioned only on $z_{1:k-1}$, i.e.
$\hat{x}_k^- \equiv \hat{x}_{k \mid k-1}$ and $P_k^- \equiv P_{k \mid k-1}$, before incorporating $z_k$.

---

## 2. Linear Kalman filter

For linear models, $f(x, u) = F x + B u$ and $h(x) = H x$—where $F$ is the state-transition matrix,
$B$ is the control-input matrix, and $H$ is the observation matrix—the Gaussian belief is propagated
**exactly**, making the filter the minimum-variance unbiased estimator.

**Predict** (propagate belief from $k-1$ to $k$):

$$
\begin{aligned}
\hat{x}^- &= F \hat{x} + B u \\
P^- &= F P F^\top + Q
\end{aligned}
$$

**Update** (assimilate measurement $z$):

$$
\begin{aligned}
\nu &= z - H \hat{x}^- && \text{(innovation / measurement residual)} \\
S &= H P^- H^\top + R && \text{(innovation covariance)} \\
K &= P^- H^\top S^{-1} && \text{(Kalman gain)} \\
\hat{x} &= \hat{x}^- + K \nu && \text{(a posteriori state estimate)} \\
P &= (I - K H) P^- (I - K H)^\top + K R K^\top && \text{(a posteriori covariance, Joseph form)}
\end{aligned}
$$

Here $I$ is the $n \times n$ identity matrix. The Joseph form is algebraically equivalent to
$(I - K H) P^-$ but guarantees symmetry and positive semi-definiteness under floating-point arithmetic.

---

## 3. Multiple channels and dropouts

Multi-sensor fusion stacks the per-sensor measurement vectors $z_i$, observation matrices $H_i$, and
noise covariances $R_i$ for sensors $A, B, C, \dots$:

$$
z = \begin{bmatrix} z_A \\ z_B \\ z_C \end{bmatrix}, \qquad
H = \begin{bmatrix} H_A \\ H_B \\ H_C \end{bmatrix}, \qquad
R = \operatorname{blockdiag}(R_A, R_B, R_C)
$$

When sensor errors are mutually independent, $R$ is block diagonal. **Missing channels** (dropouts,
asynchronous sensors) are marked with `NaN` and handled by isolating the index set $o$ of observed
(finite) channels at step $k$, restricting the update to $H_o$, $R_{oo}$, and $z_o$. If $o = \emptyset$,
the update step is skipped and the prior belief $(\hat{x}^-, P^-)$ is retained.

---

## 4. Nonlinear Estimators

### 4a. Extended Kalman Filter (EKF)

Linearizes $f$ and $h$ around the current estimate using first-order Taylor expansions (Jacobians):

$$
F_k = \left. \frac{\partial f}{\partial x} \right|_{\hat{x}_{k-1}, u_k}, \qquad
H_k = \left. \frac{\partial h}{\partial x} \right|_{\hat{x}_k^-}
$$

**Predict**

$$
\begin{aligned}
\hat{x}_k^- &= f(\hat{x}_{k-1}, u_k) \\
P_k^- &= F_k P_{k-1} F_k^\top + Q
\end{aligned}
$$

**Update**

$$
\begin{aligned}
\nu_k &= z_k - h(\hat{x}_k^-) \\
S_k &= H_k P_k^- H_k^\top + R \\
K_k &= P_k^- H_k^\top S_k^{-1}
\end{aligned}
$$

followed by the same state and Joseph-form covariance update as the linear filter.

### 4b. Iterated Extended Kalman Filter (IEKF)

When $h(x)$ has strong curvature or severe observation geometry (e.g. radar close to target),
standard EKF linearization error degrades accuracy. IEKF formulates the update as a local
Gauss-Newton maximum a posteriori (MAP) optimization, initialized at $\eta_0 = \hat{x}^-$:

$$
\eta_{j+1} = \hat{x}^- + K_j \bigl(z - h(\eta_j) - H_j (\hat{x}^- - \eta_j)\bigr)
$$

where $\eta_j$ is the $j$-th state iterate, $H_j = \left.\frac{\partial h}{\partial x}\right|_{\eta_j}$
is the measurement Jacobian evaluated at $\eta_j$, and
$K_j = P^- H_j^\top (H_j P^- H_j^\top + R)^{-1}$ is the corresponding Kalman gain. Iteration continues
until $\|\eta_{j+1} - \eta_j\| < \mathrm{tol}$ (convergence tolerance) or a maximum iteration count is reached.

### 4c. Unscented Kalman Filter (UKF)

Uses the Scaled Unscented Transform (Julier & Uhlmann; Wan & van der Merwe) to propagate
$2n + 1$ deterministic sigma points $\mathcal{X}_i \in \mathbb{R}^n$ through the exact nonlinear
functions:

$$
\begin{aligned}
\lambda &= \alpha^2 (n + \kappa) - n, \qquad \gamma = \sqrt{n + \lambda} \\
\mathcal{X}_0 &= \hat{x}, \qquad
\mathcal{X}_i = \hat{x} + \bigl(\gamma \sqrt{P}\bigr)_i, \qquad
\mathcal{X}_{n+i} = \hat{x} - \bigl(\gamma \sqrt{P}\bigr)_i \quad (i = 1, \dots, n)
\end{aligned}
$$

where:

- $\alpha \in (0, 1]$ controls the spread of the sigma points around $\hat{x}$,
- $\kappa \ge 0$ is a secondary scaling parameter (commonly $0$ or $3 - n$),
- $\lambda$ and $\gamma$ are composite scaling factors, and
- $(\gamma \sqrt{P})_i$ denotes the $i$-th column of the scaled matrix square root (Cholesky factor $L$ with $P = L L^\top$).

Weights for the mean $W_i^{(m)}$ and covariance $W_i^{(c)}$ (which also incorporates a distribution
parameter $\beta \ge 0$, with $\beta = 2$ optimal for Gaussians) capture the transformed mean and
covariance to 3rd-order accuracy for Gaussian inputs without requiring any Jacobian evaluations.

### 4d. Stochastic Ensemble Kalman Filter (EnKF)

Represents the belief by a Monte Carlo ensemble $\{x_i\}_{i=1}^N$ of $N$ state realizations:

- **Predict**: each member $x_i$ is integrated forward with independent process noise $w_i \sim \mathcal{N}(0, Q)$.
- **Update**: measurements are perturbed as $z_i = z + v_i$ with $v_i \sim \mathcal{N}(0, R)$, and each
  member is updated using the ensemble Kalman gain $K = P_{xy} (P_{yy} + R)^{-1}$, where $P_{xy}$ is the
  sample cross-covariance between the state ensemble and predicted measurements, and $P_{yy}$ is the
  sample covariance of the predicted measurements.

### 4e. Spatial Covariance Localization

In high-dimensional systems ($n \gg N$), finite-ensemble sampling error produces spurious long-range
correlations. The 5th-order Gaspari-Cohn (1999) tapering function modulates the cross-covariance:

$$
\tilde{P}_{xy} = P_{xy} \odot \rho_{xy}
$$

where $\odot$ is the Hadamard (elementwise) product and $\rho_{xy}(r)$ is the distance-dependent
tapering weight that transitions smoothly from $1$ at spatial distance $r = 0$ to exactly $0$ at
$r \ge 2c$ ($c$ is the localization half-width), preventing filter divergence in spatial data assimilation.

Tapering $P_{xy}$ alone is inconsistent with an untapered $P_{yy} + R$ and can diverge when $m > N$.
The localized update therefore assimilates the channels serially (Houtekamer & Mitchell 2001), which
requires a diagonal $R$. For each channel $j$ the innovation variance is a scalar:

$$
K_j = \rho_{xy,j} \odot \frac{P_{x y_j}}{P_{y_j y_j} + R_{jj}}
$$

---

## 5. Rauch-Tung-Striebel (RTS) Smoothing

Given forward-filtering posteriors $\{\hat{x}_{k \mid k}, P_{k \mid k}\}$ and one-step predictions
$\{\hat{x}_{k+1 \mid k}, P_{k+1 \mid k}\}$ over a trajectory of length $T$, the RTS backward recursion
runs from $k = T - 2$ down to $0$:

$$
\begin{aligned}
C_k &= P_{k \mid k} F_k^\top P_{k+1 \mid k}^{-1} && \text{(smoother gain)} \\
\hat{x}_{k \mid T}^s &= \hat{x}_{k \mid k} + C_k (\hat{x}_{k+1 \mid T}^s - \hat{x}_{k+1 \mid k}) && \text{(smoothed state)} \\
P_{k \mid T}^s &= P_{k \mid k} + C_k (P_{k+1 \mid T}^s - P_{k+1 \mid k}) C_k^\top && \text{(smoothed covariance)}
\end{aligned}
$$

where $\hat{x}_{k \mid T}^s$ and $P_{k \mid T}^s$ are the smoothed mean and covariance conditioned on
all observations $z_{1:T}$. Because it incorporates both past and future observations,
$P_{k \mid T}^s \preceq P_{k \mid k}$ (in the Loewner positive semi-definite order) across all interior
steps, yielding minimum-variance trajectory reconstructions.

---

## 6. Statistical Consistency Diagnostics

A Kalman filter is consistent if its state errors and innovations match its reported uncertainty:

1. **NEES (Normalized Estimation Error Squared)**:

   $$
   \epsilon_k^x = (x_k - \hat{x}_k)^\top P_k^{-1} (x_k - \hat{x}_k)
   $$

   For a consistent filter, $\mathbb{E}[\epsilon_k^x] = n$ (state dimension).
2. **NIS (Normalized Innovation Squared)**:

   $$
   \epsilon_k^z = \nu_k^\top S_k^{-1} \nu_k
   $$

   where $\nu_k$ and $S_k$ are the innovation and innovation covariance at step $k$, with
   $\mathbb{E}[\epsilon_k^z] = m_k$ (number of observed channels at step $k$).
3. **Chi-Square Consistency Hypothesis Test**:
   Over $K$ time steps, the time-averaged statistic $\bar{\epsilon}$ satisfies
   $K \bar{\epsilon} \sim \chi^2(K \cdot \mathrm{dof})$, where $\mathrm{dof}$ is the degrees of
   freedom ($n$ for NEES, $m$ for NIS). `chi2_consistency_test` computes the theoretical two-sided
   95% confidence interval and checks whether the filter is correctly calibrated (neither
   overconfident nor conservative).
4. **Whiteness Test**:
   Optimal Kalman innovations must be uncorrelated white noise across time. `whiteness_test` checks
   sample autocorrelations against the 95% Bartlett bounds $\pm 1.96 / \sqrt{N}$, where $N$ is the
   number of innovation samples.

---

## 7. Derivation of the Linear Kalman Filter

At step $k-1$, assume the posterior belief is $x_{k-1} \mid z_{1:k-1} \sim \mathcal{N}(\hat{x}_{k-1}, P_{k-1})$
and the system evolves linearly with independent zero-mean Gaussian noises $w_k \sim \mathcal{N}(0, Q)$
and $v_k \sim \mathcal{N}(0, R)$:

$$
\begin{aligned}
x_k &= F x_{k-1} + B u_k + w_k \\
z_k &= H x_k + v_k
\end{aligned}
$$

Because an affine transformation of Gaussian variables (plus independent Gaussian noise) remains
Gaussian, the predictive and posterior distributions are completely characterized by their mean
and covariance.

### 7a. Predict step

- **Predicted mean ($\hat{x}^-$):** Taking the conditional expectation $\mathbb{E}[\cdot \mid z_{1:k-1}]$,
  with $u_k$ deterministic and $\mathbb{E}[w_k] = 0$:

  $$
  \hat{x}^- = \mathbb{E}[F x_{k-1} + B u_k + w_k \mid z_{1:k-1}] = F \hat{x}_{k-1} + B u_k
  $$
- **Predicted covariance ($P^-$):** Let $e_{k-1} = x_{k-1} - \hat{x}_{k-1}$ be the prior estimation
  error. Then $x_k - \hat{x}^- = F e_{k-1} + w_k$. Since $e_{k-1}$ and $w_k$ are independent with
  $\mathbb{E}[e_{k-1} e_{k-1}^\top] = P_{k-1}$ and $\mathbb{E}[w_k w_k^\top] = Q$:

  $$
  P^- = \mathbb{E}\bigl[(F e_{k-1} + w_k)(F e_{k-1} + w_k)^\top\bigr] = F P_{k-1} F^\top + Q
  $$

### 7b. Update step

We seek a linear unbiased estimator combining the prior $\hat{x}^-$ and the measurement $z$:

$$
\hat{x} = \hat{x}^- + K \nu, \qquad \nu = z - H \hat{x}^-
$$

where $\nu$ is the innovation.

1. **Error covariance for any gain $K$ (Joseph form):** Substituting $z = H x_k + v_k$ into the
   a posteriori estimation error yields:

   $$
   \begin{aligned}
   x_k - \hat{x} &= x_k - \hat{x}^- - K(H x_k + v_k - H \hat{x}^-) \\
   &= (I - K H)(x_k - \hat{x}^-) - K v_k
   \end{aligned}
   $$

   Since the prior error $x_k - \hat{x}^-$ (covariance $P^-$) and measurement noise $v_k$
   (covariance $R$) are independent, the posterior covariance for any gain $K$ is:

   $$
   P(K) = \mathbb{E}\bigl[(x_k - \hat{x})(x_k - \hat{x})^\top\bigr]
   = (I - K H) P^- (I - K H)^\top + K R K^\top
   $$

   This is the **Joseph form**, which holds for any $K$ and preserves symmetry and positive
   semi-definiteness under floating-point arithmetic.
2. **Optimal Kalman gain $K$:** Let $S = H P^- H^\top + R$ denote the innovation covariance
   (since $\nu = H(x_k - \hat{x}^-) + v_k$). Expanding $P(K)$ gives:

   $$
   P(K) = P^- - K H P^- - P^- H^\top K^\top + K S K^\top
   $$

   Minimizing the total posterior variance $\operatorname{tr}(P(K))$ with respect to $K$ by
   setting its matrix derivative to zero:

   $$
   \frac{\partial \operatorname{tr}(P(K))}{\partial K} = -2 P^- H^\top + 2 K S = 0
   \implies K = P^- H^\top S^{-1}
   $$

   *(Equivalently, applying Bayes' rule to the Gaussian prior $\mathcal{N}(\hat{x}^-, P^-)$ and
   Gaussian likelihood $\mathcal{N}(H x_k, R)$ and completing the square yields the same $\hat{x}$
   and $P$.)*
3. **Simplified vs. Joseph-form covariance:** Substituting $K = P^- H^\top S^{-1}$ into $P(K)$
   reduces algebraically to $P = (I - K H) P^-$. In numerical implementations, keeping the full
   Joseph form avoids loss of symmetry or negative eigenvalues caused by floating-point
   cancellation.
