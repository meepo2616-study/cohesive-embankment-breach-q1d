# Quasi-One-Dimensional Cohesive Embankment Breach Model

This repository provides the numerical solver, case parameter files, observed field time series and breach profiles, and reproduction scripts accompanying the *Journal of Hydrology* article:

> **A quasi-one-dimensional model of breach evolution caused by overtopping of cohesive embankments**

Companion interactive web prototype (rapid field assessment):
- Live application: `https://simulationmodelapp40-gnd9fi2dxzzbzamgjmv2og.streamlit.app/`

## Repository Structure

```text
.
├── model/
│   ├── __init__.py
│   └── breach_solver.py          # Unified quasi-1D cohesive breach solver (Eqs. 1–19)
├── configs/
│   ├── case1_field_3p2m.json     # 3.2 m cohesive embankment field test (calibration baseline)
│   ├── case2_nhri_f2.json        # 9.7 m NHRI#F2 test (zero-refit floor-constrained transfer)
│   ├── case3_laurel_run.json     # 12.8 m Laurel Run Dam (zero-refit unconstrained transfer)
│   └── uq_parameter_ranges.json  # 7-parameter Morris / Sobol / QMC uncertainty ranges
├── data/
│   ├── field_3p2m_observed_timeseries.csv            # Observed gauge, drawdown, discharge & width
│   ├── field_3p2m_observed_transverse_profiles.csv   # Observed transverse cross-section profiles
│   ├── field_3p2m_observed_longitudinal_profiles.csv # Observed centerline longitudinal profiles
│   └── nhri_f2_digitized_hydrograph.csv              # Digitized NHRI#F2 hydrograph (Zhong et al., 2019)
├── scripts/
│   ├── reproduce_all.py          # Reproduce all 3 cases, metrics CSV, and verification plot
│   └── run_uq_screening.py       # Reproducible Morris screening & QMC uncertainty analysis
├── CITATION.cff
├── LICENSE
├── requirements.txt
└── README.md
```

## Quick Start

Install dependencies (Python 3.10+ recommended):

```bash
pip install -r requirements.txt
```

Reproduce all three benchmark cases (3.2 m field test, 9.7 m NHRI#F2, and 12.8 m Laurel Run Dam):

```bash
python scripts/reproduce_all.py
```

Outputs are written to `outputs/`:
- `outputs/reproduction_summary.csv` — peak discharge (`Qp`), time to peak (`Tp`), final breach widths (`B_bot`, `B_ave`), final breach depth (`hb`), and goodness-of-fit metrics (`NSE`, `RMSE`).
- `outputs/case*_timeseries.csv` — simulated hydrograph, breach width, water level, crest elevation, and bank factor of safety.
- `outputs/reproduction_overview.png` — 3-panel comparison plot across all three cases.

Run sensitivity screening and quasi-Monte Carlo uncertainty propagation:

```bash
# Fast verification (~15 s)
python scripts/run_uq_screening.py --quick

# Full paper sampling (Morris r=40, QMC N=1024, dt=0.25 s)
python scripts/run_uq_screening.py --full
```

## Model Summary

The unified solver (`model/breach_solver.py`) implements:
1. **Reservoir water balance & trapezoidal broad-crested weir closure** with optional Villemonte backwater submergence correction (Eqs. 1–3).
2. **Exact trapezoidal hydraulic radius (`R = A / P`)** solved via vectorized Newton–Raphson Manning conveyance with minimum slope regularization `S_min = 0.005` (Eqs. 4–6).
3. **Partitioned longitudinal erosion** combining mild-slope excess-shear scour `(1 - Phi(S_0)) * K_d * max(tau_mild - tau_c, 0)` and upwind horizontal headcut retreat `c_h = C_h * Phi(S_0) * (q * H_drop)^(1/3)` bounded by a non-erodible floor `z_floor`, with zero post-step Gaussian smoothing (Eqs. 7–13).
4. **Lateral widening & bank stability** combining hydraulic sidewall erosion, continuous wetting cohesion softening (`c_0 -> c_sat`), Culmann planar bank-stability checking (`F_s = H_crit / H_b`, `F_s,crit = 1.0`), collapse widening (`E_col`), side-slope relaxation (`z_s`), and physical embankment axial-length bound `B <= L_emb` (Eqs. 14–19).

## License

Released under the MIT License (see `LICENSE`).
