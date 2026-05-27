# Mathematical Derivation

## 1. Problem Statement

A vehicle moves in 2D. Two sensors are available:

- **IMU** (accelerometer): measures body-frame acceleration at 10 Hz, corrupted by white noise and a slowly drifting bias.
- **GPS**: measures position at 1 Hz, corrupted by white Gaussian noise. May be unavailable (spoofed or denied).

Goal: compute the minimum-mean-square-error (MMSE) estimate of position and velocity at every IMU timestep.

---

## 2. State Vector

$$\mathbf{x} = \begin{bmatrix} p_x \\ p_y \\ v_x \\ v_y \end{bmatrix}$$

All filter operations are linear in this state. Attitude and accelerometer bias are not modelled here (4-state filter); adding them yields the 6-state and 9-state variants used in real INS.

---

## 3. Continuous-Time Dynamics

Newton's equations for a point mass in 2D (body frame = navigation frame):

$$\dot{\mathbf{x}} = F_c \mathbf{x} + B_c \mathbf{u} + G \mathbf{w}(t)$$

$$F_c = \begin{bmatrix} 0 & 0 & 1 & 0 \\ 0 & 0 & 0 & 1 \\ 0 & 0 & 0 & 0 \\ 0 & 0 & 0 & 0 \end{bmatrix}, \quad B_c = G = \begin{bmatrix} 0 & 0 \\ 0 & 0 \\ 1 & 0 \\ 0 & 1 \end{bmatrix}$$

$\mathbf{u} = [a_x, a_y]^T$ is the known (IMU-measured) acceleration. $\mathbf{w}(t)$ is zero-mean white Gaussian noise with power spectral density $q$ (m²/s⁵), representing unmodelled accelerations (manoeuvres, vibration).

---

## 4. Discretisation — State Transition Matrix F

The exact solution is $\mathbf{x}(t + \Delta t) = e^{F_c \Delta t} \mathbf{x}(t) + \ldots$

For the double integrator $F_c^2 = 0$, so the matrix exponential terminates after the first-order term:

$$e^{F_c \Delta t} = I + F_c \Delta t = \begin{bmatrix} 1 & 0 & \Delta t & 0 \\ 0 & 1 & 0 & \Delta t \\ 0 & 0 & 1 & 0 \\ 0 & 0 & 0 & 1 \end{bmatrix} \equiv F$$

---

## 5. Discretisation — Control Input Matrix B

The acceleration contribution to the state over $[t, t+\Delta t]$ is:

$$\int_0^{\Delta t} e^{F_c \tau} B_c \, d\tau = \int_0^{\Delta t} \begin{bmatrix} \tau \\ \tau \\ 1 \\ 1 \end{bmatrix}_{\text{block}} d\tau = \begin{bmatrix} \tfrac{1}{2}\Delta t^2 & 0 \\ 0 & \tfrac{1}{2}\Delta t^2 \\ \Delta t & 0 \\ 0 & \Delta t \end{bmatrix} \equiv B$$

The discrete model is therefore:

$$\mathbf{x}_{k+1} = F\mathbf{x}_k + B\mathbf{u}_k + \mathbf{w}_k$$

---

## 6. Process Noise Covariance Q

### Derivation

White noise $\mathbf{w}(t)$ enters through $G$. The discrete covariance is:

$$Q = \int_0^{\Delta t} e^{F_c \tau} G \cdot q I \cdot G^T e^{F_c^T \tau} \, d\tau$$

Computing $e^{F_c \tau} G$ for the 1D sub-problem $[p, v]$ with noise on acceleration:

$$e^{F_c \tau} G \big|_{1D} = \begin{bmatrix} \tau \\ 1 \end{bmatrix}$$

So the 1D integrand is $q \begin{bmatrix} \tau^2 & \tau \\ \tau & 1 \end{bmatrix}$, giving:

$$Q_{1D} = q \begin{bmatrix} \Delta t^3/3 & \Delta t^2/2 \\ \Delta t^2/2 & \Delta t \end{bmatrix}$$

### Why the implementation uses a different form

The filter uses a **higher-order noise model** derived from a 3-state system $[p, v, a]$ with white noise on *jerk* (rate of change of acceleration). The noise input column becomes $e^{F_c \tau}G\big|_{3\text{-state}} = [\tau^2/2,\; \tau,\; 1]^T$, and integrating $q[\tau^2/2,\; \tau,\; 1]^T[\cdots]$ over $[0, \Delta t]$ yields:

$$Q_{3D}^{[p,v]} = q \begin{bmatrix} \Delta t^5/20 & \Delta t^4/8 \\ \Delta t^4/8 & \Delta t^3/3 \end{bmatrix}$$

Extending to 2D (x and y are decoupled):

$$\boxed{Q = q \begin{bmatrix} \Delta t^5/20 & 0 & \Delta t^4/8 & 0 \\ 0 & \Delta t^5/20 & 0 & \Delta t^4/8 \\ \Delta t^4/8 & 0 & \Delta t^3/3 & 0 \\ 0 & \Delta t^4/8 & 0 & \Delta t^3/3 \end{bmatrix}}$$

This model is preferred because it couples position and velocity noise in a physically correct way (acceleration noise that persists between timesteps affects position more than velocity), producing better-behaved covariances for manoeuvring targets.

---

## 7. The Kalman Filter as Bayesian Inference

At each step, the filter maintains a Gaussian belief:

$$p(\mathbf{x}_k \mid \mathbf{z}_{1:k}) = \mathcal{N}(\hat{\mathbf{x}}_{k|k},\; P_{k|k})$$

**Predict** propagates the prior through the dynamics:

$$p(\mathbf{x}_{k+1} \mid \mathbf{z}_{1:k}) = \mathcal{N}(\hat{\mathbf{x}}_{k+1|k},\; P_{k+1|k})$$

$$\hat{\mathbf{x}}_{k+1|k} = F\hat{\mathbf{x}}_{k|k} + B\mathbf{u}_k$$

$$P_{k+1|k} = FP_{k|k}F^T + Q$$

**Update** multiplies the prior by the Gaussian likelihood $p(\mathbf{z} \mid \mathbf{x}) = \mathcal{N}(H\mathbf{x}, R)$ and renormalises. For linear-Gaussian systems this is exact (no approximation), and the result is the formulas in Section 8.

---

## 8. Kalman Update — Derivation of the Gain

The measurement model is:

$$\mathbf{z}_k = H\mathbf{x}_k + \mathbf{v}_k, \quad \mathbf{v}_k \sim \mathcal{N}(0, R)$$

$$H = \begin{bmatrix} 1 & 0 & 0 & 0 \\ 0 & 1 & 0 & 0 \end{bmatrix}, \quad R = \begin{bmatrix} \sigma_\text{GPS}^2 & 0 \\ 0 & \sigma_\text{GPS}^2 \end{bmatrix}$$

The updated estimate is assumed linear: $\hat{\mathbf{x}}_{k+1|k+1} = \hat{\mathbf{x}}_{k+1|k} + K\mathbf{y}$, where $\mathbf{y} = \mathbf{z} - H\hat{\mathbf{x}}_{k+1|k}$ is the **innovation**.

The updated covariance is:

$$P = (I - KH)P_\text{pred}(I - KH)^T + KRK^T$$

To minimise the mean-square error $\text{tr}(P)$, take $\partial\,\text{tr}(P)/\partial K = 0$:

$$-2(I - KH)P_\text{pred}H^T + 2KR = 0$$

$$K(HP_\text{pred}H^T + R) = P_\text{pred}H^T$$

$$\boxed{K = P_\text{pred}H^T S^{-1}, \qquad S = HP_\text{pred}H^T + R}$$

$S$ is the **innovation covariance**. Substituting the optimal $K$ back gives the standard update equations.

---

## 9. Joseph Form — Numerical Stability

Substituting the optimal $K$ into the covariance update yields the algebraically simpler form:

$$P = (I - KH)P_\text{pred}$$

This is the form most textbooks present. In exact arithmetic it is correct. In floating-point arithmetic, accumulated rounding errors cause $P$ to lose symmetry and eventually lose positive-definiteness, making $\sqrt{P_{ii}}$ undefined and the filter diverge.

The **Joseph form** is algebraically identical at the optimal $K$ but is self-adjoint by construction:

$$\boxed{P = (I - KH)\,P_\text{pred}\,(I - KH)^T + KRK^T}$$

*Proof of equivalence:* Expand and use $KS = P_\text{pred}H^T$:

$$\begin{align}
(I-KH)P(I-KH)^T + KRK^T &= P - KHP - P H^T K^T + KHPH^TK^T + KRK^T \\
&= P - KHP - (KHP)^T + K(HPH^T + R)K^T \\
&= P - KHP - P_\text{pred}H^TK^T + KSK^T \\
&= P - KHP
\end{align}$$

The Joseph form costs four additional matrix multiplications per update — negligible for 4×4 matrices and essential for numerical safety.

---

## 10. Chi-Squared Innovation Test

Under correct sensor and motion models, the Normalised Innovation Squared (NIS) follows a chi-squared distribution:

$$\Lambda_k = \mathbf{y}_k^T S_k^{-1} \mathbf{y}_k \sim \chi^2(\text{dof})$$

where $\text{dof} = \dim(\mathbf{z}) = 2$ for GPS position.

| Threshold | Probability | Meaning |
|---|---|---|
| $\Lambda > 5.991$ | 95 % | Measurement is a 1-in-20 outlier |
| $\Lambda > 9.210$ | 99 % | Measurement is a 1-in-100 outlier |
| $\Lambda > 13.816$ | 99.9 % | Likely spoofed or faulty |

The implementation uses 13.816 as the rejection threshold (`KalmanFilter::chi2_threshold_99_9`). When a GPS fix triggers `isSuspicious()`, `tryUpdate()` silently skips the state update, preserving the last-good estimate.

---

## References

1. R. Labbe, *Kalman and Bayesian Filters in Python*, 2020.
2. P. D. Groves, *Principles of GNSS, Inertial, and Multisensor Navigation Systems*, 2nd ed., Artech House, 2013.
3. Y. Bar-Shalom, X. R. Li, T. Kirubarajan, *Estimation with Applications to Tracking and Navigation*, Wiley, 2001. §6.2 (discrete process noise), §5.4 (Joseph form).
