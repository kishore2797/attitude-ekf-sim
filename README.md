# attitude-ekf-sim

[![CI](https://github.com/kishore2797/attitude-ekf-sim/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Zero-dependency **Python 3** spacecraft quaternion kinematics and 6-state Multiplicative Extended Kalman Filter (MEKF) simulator fusing noisy 3-axis gyroscope rates with vector star-tracker observations to jointly estimate attitude and gyro bias.

---

## Architecture

```mermaid
flowchart LR
  Gyro["Noisy 3-Axis Gyro<br/>(ARW + Bias + RRW)"] --> Predict["MEKF Predict<br/>q_hat * exp(0.5 * omega_hat * dt)<br/>P = Phi P Phi^T + Qd"]
  Stars["Dual Star-Tracker Vectors<br/>(r_inertial -> z_body)"] --> Update["MEKF Joseph Update<br/>H = [skew(b_hat) | 0]<br/>dq, db_g + P_joseph"]
  Predict --> Update
  Update --> Est["Estimated Quaternion & Gyro Bias<br/>(3-Sigma Covariance Bound)"]
```

---

## Filter Formulation

- **Hamilton Scalar-First Quaternion ($q = [q_w, q_x, q_y, q_z]$)**: Body-to-Inertial representation with multiplicative body-frame error injection $q_{\text{true}} = \hat{q} \otimes \delta q(\delta\boldsymbol{\theta})$.
- **6-State Error Vector**: $\delta\mathbf{x} = [\delta\boldsymbol{\theta}^T, \; \delta\mathbf{b}_g^T]^T \in \mathbb{R}^6$
- **Continuous Error Dynamics**:
  $$F = \begin{bmatrix} -[\hat{\boldsymbol{\omega}}]_\times & -I_3 \\ 0_3 & 0_3 \end{bmatrix}$$
- **Joseph-Form Covariance Update**: Preserves symmetry and positive semi-definiteness across sequential star-vector updates.

---

## Usage

### Python API

```python
from src.mekf import run_simulation

sim = run_simulation(duration_s=60.0, dt_s=0.2, seed=42)
print(f"Initial err: {sim.initial_error_deg:.2f} deg -> Final err: {sim.final_error_deg:.4f} deg")
print(f"Bias err norm: {sim.final_bias_error_norm_rad_s:.6f} rad/s")
```

### CLI Convergence Table

```bash
python3 -m src.cli
python3 -m src.cli --format json --out sim_report.json
```

### Monte Carlo NEES Covariance Realism & Star-Tracker Outage Benchmark

```bash
python3 -m src.cli --mode nees --runs 40 --duration-s 60
python3 -m src.cli --mode outage --runs 40 --duration-s 60 --outage-start 20 --outage-end 35
python3 -m src.cli --mode nees --runs 25 --q-scale 0.01 --format json --out nees_overconfident.json
```

The `src.nees` module implements exact regularized incomplete-gamma chi-square acceptance bounds, Cholesky-based NEES computation (`e^T P^-1 e`), correlated discrete gyro ARW/RRW stochastic truth sampling matching `Qd`, and star-tracker blackout recovery metrics.

---

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```

---

## License

[MIT](./LICENSE)
