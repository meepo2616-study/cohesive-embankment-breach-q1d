# Quasi-One-Dimensional Cohesive Embankment Breach Model

This repository provides the numerical solver, case parameter files, observed field time series and breach profiles, and full reproduction scripts accompanying the *Journal of Hydrology* article:

> **From cohesive embankment overtopping tests to prototype dam failures: A quasi-one-dimensional model of incision and collapse-driven widening**

Companion interactive web tool (rapid field assessment):
- Live application: `https://simulationmodelapp40-gnd9fi2dxzzbzamgjmv2og.streamlit.app/`

## Repository Structure

```text
.
├── model/
│   ├── __init__.py
│   └── breach_solver.py          # Unified quasi-1D cohesive breach solver (Eqs. 1–19)
├── configs/
│   ├── case1_field_3p2m.json     # 3.2 m cohesive embankment field test (5-parameter calibration baseline)
│   ├── case2_nhri_f2.json        # 9.7 m NHRI#F2 test (4 transferred coefficients + published K_d, floor-constrained)
│   ├── case3_laurel_run.json     # 12.8 m Laurel Run Dam (4 transferred coefficients + baseline K_d, unconstrained)
│   └── uq_parameter_ranges.json  # 7-parameter Morris / Sobol / QMC ranges (Table 3 & Table S2)
├── data/
│   ├── Field_3p2m_Fig6.csv                           # 9-column calibration & widening-fraction dataset (SI)
│   ├── field_3p2m_observed_timeseries.csv            # Observed gauge, drawdown, discharge & image-derived width
│   ├── field_3p2m_observed_transverse_profiles.csv   # Observed transverse cross-section profiles (Fig. 6b–e)
│   ├── field_3p2m_observed_longitudinal_profiles.csv # Observed centerline longitudinal profiles (Fig. 5b–e)
│   └── nhri_f2_digitized_hydrograph.csv              # Digitized NHRI#F2 hydrograph (Zhong et al., 2019)
├── scripts/
│   ├── reproduce_all.py              # Reproduce all 3 benchmark cases, metrics CSV, and verification plot
│   ├── run_uq_screening.py           # Reproduce Table S6A–D (Morris, Sobol N=512, QMC N=1,024 + time series)
│   ├── plot_figure9.py               # Reproduce manuscript Figure 9a–d from outputs/uq/ and data/
│   ├── run_wingwall_sensitivity.py   # Standalone Table S6E lateral-confinement sensitivity diagnostics
│   └── run_timing_sensitivity.py     # Reproduce NHRI#F2 time-origin alignment sensitivity (Table S5)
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

### 1. Reproduce the Three Benchmark Cases (Sections 3.1, 3.2, and 5.1)

```bash
python scripts/reproduce_all.py
```

Outputs are written to `outputs/`:
- `outputs/reproduction_summary.csv` — peak discharge (`Qp`), time to peak (`Tp`), final breach widths (`B_bot`, `B_ave`), final breach depth (`hb`), and goodness-of-fit metrics (`NSE`, `RMSE`).
- `outputs/case*_timeseries.csv` — simulated hydrograph, breach width, water level, crest elevation, and bank factor of safety.
- `outputs/reproduction_overview.png` — 3-panel comparison plot across all three cases.

### 2. Reproduce Global Sensitivity Analysis, QMC Propagation, and Figure 9a–d (Section 3.3 & Table S6A–D)

```bash
# Fast verification (~15–25 s)
python scripts/run_uq_screening.py --quick
python scripts/plot_figure9.py --mode quick

# Full paper reproduction (4×320 Morris + 4,608 Sobol + 1,024 QMC with 10 s time series)
# Pass --resume to reuse fingerprint-verified stage checkpoints
python scripts/run_uq_screening.py --full
python scripts/plot_figure9.py --mode full
```

Outputs are written to `outputs/uq/`:
- `table_s6a_morris_full.csv` — SD-normalized Morris $\mu^*/\mathrm{SD}$ and $\sigma/\mathrm{SD}$ across all 5 outputs (Table S6A).
- `table_s6b_sobol_full.csv` & `sobol_raw_full.npz` — centered Saltelli $S_1$ and Jansen $S_T$ for $N=512$ base pairs (4,608 runs) and $N=256$ convergence check (Table S6B).
- `table_s6c_scale_width_full.csv` — mixed vs. linear sampling and bottom-width limits of 8.5, 10, and 30 m (Table S6C).
- `table_s6d_qmc_full.csv`, `qmc_timeseries_quantiles_full.csv`, `qmc_timeseries_all_full.npz`, and `uq_summary_full.json` — 1,024-run QMC quantiles, nested 512-run check, conditional $T_{\mathrm{p}}$ excluding rising-at-end runs, and full 10 s $Q(t)$ / $B(t)$ envelopes (Table S6D & Figure 9c–d).
- `figure9_reproduction_full.png` & `figure9_reproduction_full.pdf` — 4-panel reproduction of manuscript Figure 9a–d (quick mode writes isolated `*_quick.*` files with a runtime-check banner and never overwrites `*_full.*`).

### 3. Reproduce Wing-Wall Lateral-Confinement Diagnostics (Table S6E)

Without modifying `model/breach_solver.py`, the standalone diagnostic script tests hydraulic truncation, limited soil height, pre-peak $>10\ \mathrm{m}$ exceedance timing at both $h_b$ and the crest midpoint, 4,608-run paired Sobol indices, the 24-run earlier-contact stress test, and the 199-point Figure 6e elevation comparison. Outputs are written to `outputs/wingwall/` with separate `_quick` and `_full` suffixes:

```bash
# Fast check (baseline + Fig. 6e + Morris 320 -> *_quick.*)
python scripts/run_wingwall_sensitivity.py --quick

# Full Table S6E reproduction (adds QMC 1,024 + Sobol 4,608 + stress test -> *_full.*)
python scripts/run_wingwall_sensitivity.py --full
```

### 4. Reproduce NHRI#F2 Time-Origin Sensitivity (Section 3.2 & Table S5)

```bash
python scripts/run_timing_sensitivity.py
```

Outputs are written to `outputs/timing/`:
- `nhri_f2_timing_sensitivity.csv` — unshifted timeline (`raw`), 12 simulated discharge crossing thresholds (`0.1–1.8 m³/s`), and dual-curve `0.5 m³/s` alignment (`paired_Q0.5`), reporting aligned $T_{\mathrm{p}}$, 17-point NSE/RMSE, 48 min mean breach width, and the 12 min point's share of total squared error.
- `nhri_f2_timing_events.csv` — breach discharge and geometry at initialization, `0.5 m³/s` crossing (`2,538 s`), aligned 12 min, peak flow, 18 min, and 48 min.
- `nhri_f2_17pt_comparison.csv` & `nhri_f2_timing_summary.json` — paired 17-point hydrograph comparison and summary JSON.

## Model Summary

The unified solver (`model/breach_solver.py`) implements:
1. **Reservoir water balance & trapezoidal broad-crested weir closure** (Eqs. 1–3; an optional Villemonte submergence factor is available in the solver API for tailwater experiments and is inactive in all unsubmerged paper baselines).
2. **Exact trapezoidal hydraulic radius (`R = A / P`)** solved via vectorized Newton–Raphson Manning conveyance with minimum slope regularization `S_min = 0.005` (Eqs. 4–6).
3. **Partitioned longitudinal erosion** combining mild-slope excess-shear scour `(1 - Phi(S_0)) * K_d * max(tau_mild - tau_c, 0)` and upwind horizontal headcut retreat `c_h = C_h * Phi(S_0) * (q * H_drop)^(1/3)` bounded by a non-erodible floor `z_floor`, with zero post-step Gaussian smoothing (Eqs. 7–13).
4. **Lateral widening & bank stability** combining hydraulic sidewall erosion, continuous wetting cohesion softening (`c_0 -> c_sat`), Culmann planar bank-stability checking (`F_s = H_crit / H_b`, `F_s,crit = 1.0`), collapse widening (`E_col`), side-slope relaxation (`z_s`), and physical embankment axial-length bound on breach bottom width `B <= L_emb` (Eqs. 14–19).

In the 3.2 m calibration test, five parameters ($K_d$, $C_h$, $K_{\mathrm{lat}}$, $k_{\mathrm{col}}$, $c_{\mathrm{sat}}$) were jointly calibrated. For external validation, four calibrated coefficients ($C_h$, $K_{\mathrm{lat}}$, $k_{\mathrm{col}}$, $c_{\mathrm{sat}}$) were transferred unchanged to both NHRI#F2 and Laurel Run Dam, while $K_d$ used the published site-specific value for NHRI#F2 (Table S5) and retained the field-calibrated baseline value as an assumption for Laurel Run Dam (Table S7).

## License

Released under the MIT License (see `LICENSE`).
