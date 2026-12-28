# 2D Unsteady Taylor-Green Vortex PINN: Loss Weighting and Sampling Budget Ablation

This repository contains a PyTorch physics-informed neural network (PINN) solver for the two-dimensional unsteady Taylor-Green vortex at Re = 100. It reports an ablation study over 4 loss-weighting schemes and 3 sampling budgets (12 runs in total), paired with GradNorm-style gradient-norm and relative-loss-ratio diagnostics on Kaggle GPU T4 x2 (single-card execution).


## 1. Governing Equations and Analytical Solution

On the spatiotemporal domain (x, y, t) in [0, 1]^2 x [0, 1], the incompressible Navier-Stokes equations with kinematic viscosity nu = 1 / Re = 0.01 are:

```text
u_x + v_y = 0
u_t + u u_x + v u_y + p_x - nu (u_xx + u_yy) = 0
v_t + u v_x + v v_y + p_y - nu (v_xx + v_yy) = 0
```

The analytical solution is:

```text
u(x, y, t) = sin(pi x) cos(pi y) exp(-2 pi^2 nu t)
v(x, y, t) = -cos(pi x) sin(pi y) exp(-2 pi^2 nu t)
p(x, y, t) = 1/4 (cos(2 pi x) + cos(2 pi y)) exp(-4 pi^2 nu t)
```


## 2. Experimental Setup

All 12 runs were executed on Kaggle GPU T4 x2 (single T4 active) under a fixed architecture and training schedule:

```text
Network: 3 hidden layers, 64 units per layer, Tanh activations, mapping (x, y, t) to (u, v, p).

Optimizer and schedule: Adam (initial learning rate 1e-3) with CosineAnnealingLR (T_max = 10000, eta_min = 1e-5), seed 42, 10000 epochs.

Weighting modes:
  gradnorm: GradNorm-style adaptive gradient-norm balancing (restore_alpha = 0.5, ema = 0.85, update_every = 200, warmup = 500, min_w = 0.2, max_w = 5.0).
  fixed_1_1_1: uniform weights (1, 1, 1) for (PDE, BC, IC).
  fixed_10_1_1: interior-heavy weights (10, 1, 1).
  fixed_1_10_10: boundary- and initial-condition-heavy weights (1, 10, 10).

Sampling budgets:
  Light (x1): N_pde = 5000, N_bc_edge = 150 (600 total across four edges), N_ic = 400.
  Medium (x2): N_pde = 10000, N_bc_edge = 300 (1200 total), N_ic = 800.
  Heavy (x3): N_pde = 15000, N_bc_edge = 450 (1800 total), N_ic = 1200.

Evaluation: collocation points are drawn once before training and held fixed. Fields are evaluated on a 100 x 100 grid at t = 0.00, 0.25, 0.50, 0.75, 1.00 using L2, RelL2, MaxAE, and MeanAE.
```


## 3. Results

### 3.1 Relative L2 Error and Wall Time

The table below summarizes RelL2 (u / v / p) at t = 0.50 and t = 1.00 together with GPU runtime.

(Full five-snapshot metrics at t = 0.00, 0.25, 0.50, 0.75, and 1.00: L2, RelL2, MaxAE, and MeanAE are captured as screenshots under results/.)

| Budget | Mode | t = 0.50 RelL2 (u / v / p) | t = 1.00 RelL2 (u / v / p) | Time (s) |
| :--- | :--- | :---: | :---: | :---: |
| Light (x1) | fixed_1_10_10 | 1.49e-3 / 1.70e-3 / 3.29e-3 | 2.42e-3 / 2.37e-3 / 1.04e-2 | 141.45 |
| Light (x1) | fixed_1_1_1 | 3.82e-3 / 3.14e-3 / 4.36e-3 | 5.87e-3 / 4.66e-3 / 9.15e-3 | 151.79 |
| Light (x1) | gradnorm | 5.73e-3 / 4.27e-3 / 7.54e-3 | 1.12e-2 / 7.79e-3 / 1.63e-2 | 151.90 |
| Light (x1) | fixed_10_1_1 | 2.05e-2 / 2.11e-2 / 6.49e-2 | 3.06e-2 / 2.62e-2 / 9.63e-2 | 142.49 |
| Medium (x2) | fixed_1_10_10 | 1.58e-3 / 1.35e-3 / 3.48e-3 | 2.91e-3 / 2.34e-3 / 1.42e-2 | 166.69 |
| Medium (x2) | fixed_1_1_1 | 5.07e-3 / 4.99e-3 / 6.54e-3 | 8.47e-3 / 6.62e-3 / 1.48e-2 | 161.89 |
| Medium (x2) | gradnorm | 5.83e-3 / 5.61e-3 / 7.00e-3 | 1.51e-2 / 9.66e-3 / 2.52e-2 | 163.76 |
| Medium (x2) | fixed_10_1_1 | 2.46e-2 / 2.12e-2 / 7.48e-2 | 3.16e-2 / 2.47e-2 / 1.11e-1 | 162.88 |
| Heavy (x3) | fixed_1_10_10 | 2.37e-3 / 1.85e-3 / 3.94e-3 | 3.60e-3 / 3.07e-3 / 1.73e-2 | 222.00 |
| Heavy (x3) | fixed_1_1_1 | 4.59e-3 / 4.28e-3 / 6.66e-3 | 6.76e-3 / 4.92e-3 / 1.45e-2 | 223.10 |
| Heavy (x3) | gradnorm | 5.24e-3 / 5.34e-3 / 7.46e-3 | 1.24e-2 / 8.48e-3 / 2.27e-2 | 223.43 |
| Heavy (x3) | fixed_10_1_1 | 2.12e-2 / 1.90e-2 / 7.06e-2 | 2.89e-2 / 2.31e-2 / 1.19e-1 | 223.85 |


### 3.2 GradNorm-style Diagnostics at Final Logged Step (Epoch 9999)

The loss values correspond to Epoch 9999. The reported weights, gradient norms, and relative loss ratios reflect the latest GradNorm update at Epoch 9800, with the updated weights carried forward to the final training step.

| Budget | Total Loss | PDE / BC / IC Loss | Weights (w_pde, w_bc, w_ic) | Grad Norms (G_pde, G_bc, G_ic) | Relative Loss Ratios (r_pde, r_bc, r_ic) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Light (x1) | 1.35E-04 | 5.33E-05 / 2.58E-05 / 1.54E-05 | (2.28, 0.25, 0.47) | (9.19E-04, 8.69E-03, 3.83E-03) | (0.010, 0.005, 0.004) |
| Medium (x2) | 1.69E-04 | 7.00E-05 / 3.41E-05 / 1.69E-05 | (2.14, 0.27, 0.59) | (1.47E-03, 1.27E-02, 4.88E-03) | (0.009, 0.006, 0.005) |
| Heavy (x3) | 1.73E-04 | 7.22E-05 / 3.00E-05 / 1.75E-05 | (2.14, 0.26, 0.59) | (1.60E-03, 1.19E-02, 4.45E-03) | (0.012, 0.005, 0.004) |


### 3.3 Figures

Due to space constraints, only the 12 figures from the light budget (x1) are displayed below, split into 3 groups of 4 (2 per row). Figures for the medium (x2) and heavy (x3) budgets are available in the corresponding subdirectories under `results/` (e.g. `results/Medium-*` and `results/Heavy-*`).


#### Training Loss Curves of Total, PDE, BC, and IC (Light budget, x1, four weighting schemes)

<table>
  <tr>
    <td align="center"><b>fixed_1_1_1</b><br><img src="Taylor-Green Vortex PINN/results/Light-fixed_1_1_1/Training_Loss_Curve.png" alt="Light fixed_1_1_1 training loss curve" width="100%"></td>
    <td align="center"><b>fixed_1_10_10</b><br><img src="Taylor-Green Vortex PINN/results/Light-fixed_1_10_10/Training_Loss_Curve.png" alt="Light fixed_1_10_10 training loss curve" width="100%"></td>
  </tr>
  <tr>
    <td align="center"><b>fixed_10_1_1</b><br><img src="Taylor-Green Vortex PINN/results/Light-fixed_10_1_1/Training_Loss_Curve.png" alt="Light fixed_10_1_1 training loss curve" width="100%"></td>
    <td align="center"><b>GradNorm</b><br><img src="Taylor-Green Vortex PINN/results/Light-Grandnorm/Training_Loss_Curve.png" alt="Light GradNorm training loss curve" width="100%"></td>
  </tr>
</table>


#### Center Time Series of u at (0.5, 0.5) (Light budget, x1, four weighting schemes)

Since the analytical solution satisfies u(0.5, 0.5, t) = 0 for all t, this time series is retained as a zero-value reference-point check for zero-level preservation and prediction bias/drift, rather than as a visualization of temporal decay.

<table>
  <tr>
    <td align="center"><b>fixed_1_1_1</b><br><img src="Taylor-Green Vortex PINN/results/Light-fixed_1_1_1/Time_Series.png" alt="Light fixed_1_1_1 time series" width="100%"></td>
    <td align="center"><b>fixed_1_10_10</b><br><img src="Taylor-Green Vortex PINN/results/Light-fixed_1_10_10/Time_Series.png" alt="Light fixed_1_10_10 time series" width="100%"></td>
  </tr>
  <tr>
    <td align="center"><b>fixed_10_1_1</b><br><img src="Taylor-Green Vortex PINN/results/Light-fixed_10_1_1/Time_Series.png" alt="Light fixed_10_1_1 time series" width="100%"></td>
    <td align="center"><b>GradNorm</b><br><img src="Taylor-Green Vortex PINN/results/Light-Grandnorm/Time_Series.png" alt="Light GradNorm time series" width="100%"></td>
  </tr>
</table>


#### 3 x 5 Contour Grids of u (Light budget, x1, four weighting schemes)

<table>
  <tr>
    <td align="center"><b>fixed_1_1_1</b><br><img src="Taylor-Green Vortex PINN/results/Light-fixed_1_1_1/Contour.png" alt="Light fixed_1_1_1 contour" width="100%"></td>
    <td align="center"><b>fixed_1_10_10</b><br><img src="Taylor-Green Vortex PINN/results/Light-fixed_1_10_10/Contour.png" alt="Light fixed_1_10_10 contour" width="100%"></td>
  </tr>
  <tr>
    <td align="center"><b>fixed_10_1_1</b><br><img src="Taylor-Green Vortex PINN/results/Light-fixed_10_1_1/Contour.png" alt="Light fixed_10_1_1 contour" width="100%"></td>
    <td align="center"><b>GradNorm</b><br><img src="Taylor-Green Vortex PINN/results/Light-Grandnorm/Contour.png" alt="Light GradNorm contour" width="100%"></td>
  </tr>
</table>

## 4. Findings and Interpretation

### **1. Strategy ranking splits by field.**

Across all three budgets, velocity RelL2 ranks from lowest to highest error as fixed_1_10_10, fixed_1_1_1, gradnorm, fixed_10_1_1

(at t = 1.00 for u: 2.42e-3, 5.87e-3, 1.12e-2, 3.06e-2 on x1; 2.91e-3, 8.47e-3, 1.51e-2, 3.16e-2 on x2; 3.60e-3, 6.76e-3, 1.24e-2, 2.89e-2 on x3).

Final pressure RelL2 alternates between fixed_1_1_1 and fixed_1_10_10

(9.15e-3 vs 1.04e-2 on x1, 1.48e-2 vs 1.42e-2 on x2, 1.45e-2 vs 1.73e-2 on x3),

both outperforming gradnorm (1.63e-2 to 2.52e-2), while fixed_10_1_1 is worst across the board (order 1e-1).

**Cause analysis**: unsteady PINN trajectories depend strongly on boundary and initial anchoring. fixed_1_10_10 locks down the boundaries and t = 0 state most firmly for u and v; fixed_1_1_1 keeps a neutral balance between interior residuals and boundary/initial terms, which occasionally edges out fixed_1_10_10 on final p; fixed_10_1_1 over-weights the PDE residual and weakens boundary/initial enforcement, causing global drift. Small reversals in p reflect its smaller late-time amplitude and gradient coupling.


### **2. GradNorm underperforms fixed_1_10_10 under this setup.**

Across all budgets, r_pde is roughly twice r_bc and r_ic while G_pde stays well below G_bc and G_ic.

**Cause analysis**: under restore_alpha = 0.5, slower decay and smaller gradient norm on the PDE term drive w_pde up (2.14 to 2.28) and push w_bc (0.25 to 0.27) and w_ic (0.47 to 0.59) down, eroding boundary/initial constraints and producing slight BC/IC loss rebounds after epoch 7000-8000 (based on the most recent logged GradNorm updates).


### **3. GradNorm runtime overhead is generally small, but varies across sampling budgets and weighting schemes.**

GradNorm runtime remains broadly comparable to fixed-weight training across all three sampling budgets. For the light budget, GradNorm takes 151.90 s, compared with 151.79 s for `fixed_1_1_1`, 142.49 s for `fixed_10_1_1`, and 141.45 s for `fixed_1_10_10`. The absolute differences are 0.11 s, 9.41 s, and 10.45 s, respectively, with GradNorm being slower in all three comparisons.

For the medium budget, runtime is 163.76 s for GradNorm, compared with 161.89 s for `fixed_1_1_1`, 162.88 s for `fixed_10_1_1`, and 166.69 s for `fixed_1_10_10`. For the heavy budget, runtime is 223.43 s for GradNorm, compared with 223.10 s for `fixed_1_1_1`, 223.85 s for `fixed_10_1_1`, and 222.00 s for `fixed_1_10_10`.

**Cause analysis**: GradNorm introduces additional gradient-norm calculations and weight updates, but these operations are performed infrequently (every 200 epochs after a 500-epoch warmup). Their overhead is generally modest relative to the overall training cost. The larger differences observed in the light-budget runs may reflect runtime variability and execution overhead; the timing results do not establish a consistent or substantial computational penalty for GradNorm.


### **4. Increasing the overall uniform sampling budget shows diminishing returns.**

Moving from x1 to x3 raises GPU time from 141-152 s to 222-224 s

(about +50%)

without proportional accuracy gains; fixed_1_10_10 at x1 gives the best overall trade-off.

**Cause analysis**: the Taylor-Green solution at Re = 100 is smooth, and the light sampling budget already achieves relatively low errors with the fixed 3 x 64 network and 10000-epoch training schedule. Under this setup, increasing the overall sampling budget raises computational cost but does not produce consistent accuracy improvements across the three fields and four weighting schemes. These results suggest that the additional collocation points provide limited benefits under the current model architecture and training schedule.


## 5. Limitations and Notes

### **Fixed epoch count**

Only 10000 epochs were tested. Loss curves flatten around epochs 8000-9999, though longer runs or a second-stage L-BFGS polish would be needed to probe asymptotic error.


### **Static sampling**

No residual-based adaptive resampling was used. Fixed uniform sampling already reaches ~1e-3 on this smooth benchmark, whereas adaptive sampling would matter more for sharper gradients.


### **Late-time pressure RelL2**

Boundary and initial conditions already include analytical pressure supervision. The higher relative error at t = 1.00 is mainly driven by the faster e^(-4 pi^2 nu t) decay shrinking the denominator and by pressure entering the momentum equations only through spatial gradients.


### **Compact reporting**

Contour grids and center time series are plotted for `u` only, both in this README and in the script, to avoid a figure explosion across 12 runs and three fields (`u`, `v`, and `p`). This README displays only the light-budget (x1) figures (training loss curves plus `u`-field center time series and 3 x 5 contour grids) and a condensed RelL2 table; full per-snapshot metrics for `u`, `v`, and `p` as well as training and GradNorm diagnostic screenshots are archived under `results/`.


## 6. Reproduction and Parameter Notes

The repository places `README.md`, `pinn_tgv_ablation.py`, and `results/` at the same root level. Run `pinn_tgv_ablation.py` from the repository root. Each execution performs one run using the selected sampling budget and weighting mode. Repeat the execution with the three sampling budgets and four weighting modes to reproduce all 12 runs.

```text
N_pde = 5000          # x2: 10000, x3: 15000
N_bc_edge = 150       # x2: 300,   x3: 450 (4 * N_bc_edge total)
N_ic = 400            # x2: 800,   x3: 1200
epochs = 10000        # match CosineAnnealingLR T_max to epochs

MODE = "gradnorm"     # "gradnorm" | "fixed_1_1_1" | "fixed_10_1_1" | "fixed_1_10_10"

GRADNORM_RESTORE_ALPHA = 0.5
GRADNORM_UPDATE_EVERY = 200
GRADNORM_WARMUP = 500
```

The script prints losses, weights, GradNorm diagnostics, and per-snapshot u, v, and p metrics (L2, RelL2, MaxAE, and MeanAE) during training and evaluation. It generates and displays the training loss curves, weight evolution plots, u-field 3 x 5 contour grid, and u-field center time series. Screenshots of these outputs are archived manually under `results/`.

For all remaining budgets, weighting schemes, and full per-snapshot records across t = 0.00, 0.25, 0.50, 0.75, and 1.00, check the corresponding subdirectories under `results/`. Plain-text logs and CSV files were not saved; this repository archives those records solely as images.
