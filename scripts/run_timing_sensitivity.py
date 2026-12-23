"""Reproduce NHRI#F2 time-origin alignment sensitivity analysis (Section 3.2 & Table S5).

Reads exclusively from public repository inputs:
  - configs/case2_nhri_f2.json
  - data/nhri_f2_digitized_hydrograph.csv
  - model/breach_solver.py

Reproduces:
  1. Unshifted simulation timeline (peak at 56.26 min, outside 0-48 min window; NSE = -0.733).
  2. Threshold sweep across simulated discharge crossing thresholds
     (0.10 to 1.80 m^3/s, including the selected 0.50 m^3/s alignment at 2,538 s = 42.30 min).
  3. Dual-curve alignment matching both simulated and digitized curves at 0.50 m^3/s
     (~0.53 min on the digitized curve; peak at 14.49 min, NSE = 0.753, RMSE = 5.86 m^3/s).
  4. Breach evolution state at key timestamps (initial, 0.5 m^3/s crossing, aligned 12 min,
     simulated peak, aligned 18 min, aligned 48 min, and end of simulation).
  5. 17-point (0-48 min at 3 min intervals) squared-error breakdown confirming that the
     single 12 min comparison point (25.00 vs. 42.18 m^3/s) accounts for 81.6% of total SSE.

Usage:
  python scripts/run_timing_sensitivity.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model.breach_solver import BreachConfig, run_breach_simulation

THRESHOLDS_M3_S = [0.1, 0.2, 0.25, 0.4, 0.45, 0.5, 0.55, 0.6, 0.75, 1.0, 1.5, 1.8]


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce NHRI#F2 time-origin sensitivity (Table S5).")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "timing", help="Output directory")
    args = parser.parse_args()

    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((ROOT / "configs" / "case2_nhri_f2.json").read_text(encoding="utf-8"))
    cfg = BreachConfig(**meta["parameters"])
    obs_df = pd.read_csv(ROOT / "data" / "nhri_f2_digitized_hydrograph.csv")
    x_obs = obs_df["elapsed_time_min"].to_numpy(dtype=float)
    y_obs = obs_df["observed_discharge_m3_s"].to_numpy(dtype=float)

    res = run_breach_simulation(cfg, save_times=[])
    t = np.asarray(res["t"], dtype=float)
    q = np.asarray(res["Q"], dtype=float)
    b_bot = np.asarray(res["B"], dtype=float)
    z_s = np.asarray(res["z_s"], dtype=float)
    z_ctrl = np.asarray(res["z_ctrl"], dtype=float)
    depth = cfg.dam_height - z_ctrl
    b_top = b_bot + 2.0 * z_s * depth
    b_mean = 0.5 * (b_bot + b_top)

    i_pk = int(np.argmax(q))
    t_peak_s = float(t[i_pk])
    qp_full = float(q[i_pk])

    grid_min = np.arange(0.0, 49.0, 3.0)
    obs_17 = np.interp(grid_min, x_obs, y_obs)
    obs_17_ss = float(np.sum((obs_17 - np.mean(obs_17)) ** 2))

    def first_crossing_s(thresh: float) -> float:
        idx = np.flatnonzero(q >= thresh)
        if idx.size == 0:
            raise RuntimeError(f"Simulated discharge never reached {thresh} m^3/s")
        return float(t[int(idx[0])])

    scenario_rows: list[dict] = []
    point_rows: list[dict] = []

    def eval_alignment(label: str, threshold: float | None, shift_s: float, obs_cross_min: float = 0.0) -> dict:
        ts_eval = shift_s + grid_min * 60.0
        if ts_eval.min() < 0.0 or ts_eval.max() > t[-1]:
            raise RuntimeError(f"Alignment '{label}' requires extrapolation outside [0, {t[-1]}] s")
        sim_17 = np.interp(ts_eval, t, q)
        err = sim_17 - obs_17
        sse = float(np.dot(err, err))
        tp_aligned_min = (t_peak_s - shift_s) / 60.0
        t_end_s = float(ts_eval[-1])
        b48 = float(np.interp(t_end_s, t, b_bot))
        zs48 = float(np.interp(t_end_s, t, z_s))
        zc48 = float(np.interp(t_end_s, t, z_ctrl))
        btop48 = b48 + 2.0 * zs48 * (cfg.dam_height - zc48)
        bmean48 = 0.5 * (b48 + btop48)
        inside = (t >= shift_s) & (t <= t_end_s)
        q_max_win = float(max(float(np.max(q[inside])), float(sim_17[0]), float(sim_17[-1])))
        sse_share_12 = float(100.0 * (err[4] ** 2) / sse) if sse > 0.0 else 0.0

        row = {
            "scenario": label,
            "threshold_m3_s": threshold,
            "obs_crossing_min": float(obs_cross_min),
            "sim_shift_s": float(shift_s),
            "sim_shift_min": float(shift_s / 60.0),
            "sim_peak_from_start_s": t_peak_s,
            "aligned_Tp_min": float(tp_aligned_min),
            "peak_minus_12_min": float(tp_aligned_min - 12.0),
            "peak_in_0_48_min": bool(0.0 <= tp_aligned_min <= 48.0),
            "Qp_full_m3_s": qp_full,
            "max_Q_in_0_48_m3_s": q_max_win,
            "NSE_17pt": float(1.0 - sse / obs_17_ss),
            "RMSE_17pt_m3_s": float(np.sqrt(sse / len(grid_min))),
            "sim_time_at_48min_s": t_end_s,
            "B_bot_48min_m": b48,
            "B_top_48min_m": btop48,
            "B_mean_48min_m": bmean48,
            "SSE_share_at_12min_pct": sse_share_12,
        }
        scenario_rows.append(row)

        if label in ("raw", "Q0.5", "paired_Q0.5"):
            for j, tm in enumerate(grid_min):
                point_rows.append({
                    "scenario": label,
                    "published_time_min": float(tm),
                    "sim_time_from_start_s": float(ts_eval[j]),
                    "digitized_Q_m3_s": float(obs_17[j]),
                    "simulated_Q_m3_s": float(sim_17[j]),
                    "diff_m3_s": float(err[j]),
                    "SSE_share_pct": float(100.0 * (err[j] ** 2) / sse) if sse > 0.0 else 0.0,
                })
        return row

    # 1. Unshifted run
    eval_alignment("raw", None, 0.0, 0.0)

    # 2. Discharge-threshold sweep
    for thr in THRESHOLDS_M3_S:
        eval_alignment(f"Q{thr}", thr, first_crossing_s(thr), 0.0)

    # 3. Dual-curve alignment (both simulated and digitized curves crossing 0.5 m^3/s)
    obs_cross_05 = float(np.interp(0.5, y_obs[:2], x_obs[:2]))
    t_cross_05 = first_crossing_s(0.5)
    eval_alignment("paired_Q0.5", 0.5, t_cross_05 - 60.0 * obs_cross_05, obs_cross_05)

    # 4. Breach state at key timestamps relative to the 0.5 m^3/s alignment
    event_rows = []
    for name, sec in [
        ("initial", 0.0),
        ("crossing_0p5", t_cross_05),
        ("aligned_12min", t_cross_05 + 720.0),
        ("simulated_peak", t_peak_s),
        ("aligned_18min", t_cross_05 + 1080.0),
        ("aligned_48min", t_cross_05 + 2880.0),
        ("end", float(t[-1])),
    ]:
        j = int(np.searchsorted(t, sec))
        event_rows.append({
            "event": name,
            "sim_time_s": float(t[j]),
            "aligned_time_min": float((t[j] - t_cross_05) / 60.0),
            "Q_m3_s": float(q[j]),
            "B_bot_m": float(b_bot[j]),
            "B_top_m": float(b_top[j]),
            "B_mean_m": float(b_mean[j]),
            "hb_m": float(depth[j]),
        })

    df_scen = pd.DataFrame(scenario_rows)
    df_ev = pd.DataFrame(event_rows)
    df_pts = pd.DataFrame(point_rows)

    df_scen.to_csv(out_dir / "nhri_f2_timing_sensitivity.csv", index=False)
    df_ev.to_csv(out_dir / "nhri_f2_timing_events.csv", index=False)
    df_pts.to_csv(out_dir / "nhri_f2_17pt_comparison.csv", index=False)

    # Compute spread of B_mean at 48 min across SI-reported thresholds [0.4, 1.8] m^3/s
    sub_04_18 = df_scen[df_scen["threshold_m3_s"].isin([0.4, 0.45, 0.5, 0.55, 0.6, 0.75, 1.0, 1.5, 1.8]) & (df_scen["scenario"] != "paired_Q0.5")]
    bmean_range_04_18 = float(sub_04_18["B_mean_48min_m"].max() - sub_04_18["B_mean_48min_m"].min())

    row_q05 = next(r for r in scenario_rows if r["scenario"] == "Q0.5")
    row_pair = next(r for r in scenario_rows if r["scenario"] == "paired_Q0.5")
    row_raw = next(r for r in scenario_rows if r["scenario"] == "raw")
    pt12 = next(r for r in point_rows if r["scenario"] == "Q0.5" and r["published_time_min"] == 12.0)

    summary = {
        "Qp_full_m3_s": qp_full,
        "sim_peak_from_start_s": t_peak_s,
        "sim_peak_from_start_min": float(t_peak_s / 60.0),
        "Q0p5_crossing_s": t_cross_05,
        "Q0p5_crossing_min": float(t_cross_05 / 60.0),
        "state_at_initial": event_rows[0],
        "state_at_Q0p5_crossing": event_rows[1],
        "selected_Q0p5": row_q05,
        "point_12min_Q0p5": pt12,
        "paired_Q0p5": row_pair,
        "unshifted_raw": row_raw,
        "B_mean_48min_spread_0p4_to_1p8_m": bmean_range_04_18,
    }
    (out_dir / "nhri_f2_timing_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    cols_show = ["scenario", "sim_shift_min", "aligned_Tp_min", "NSE_17pt", "RMSE_17pt_m3_s", "B_mean_48min_m", "SSE_share_at_12min_pct"]
    print(f"=== NHRI#F2 Time-Origin Sensitivity (completed in {time.perf_counter() - t0:.2f} s) ===")
    print(df_scen[cols_show].to_string(index=False))
    print(f"\n48 min B_mean spread across 0.4–1.8 m³/s thresholds: {bmean_range_04_18:.4f} m")
    print(f"Outputs written to {out_dir}")


if __name__ == "__main__":
    main()
