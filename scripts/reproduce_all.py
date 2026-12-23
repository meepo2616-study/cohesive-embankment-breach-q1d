"""One-command reproduction of all three paper benchmark cases.

Runs:
  1. 3.2 m cohesive embankment field test (5-parameter calibration baseline)
  2. 9.7 m NHRI#F2 dam breach test (4 transferred coefficients + published K_d, floor-constrained)
  3. 12.8 m Laurel Run Dam failure (4 transferred coefficients + baseline K_d, unconstrained)

Writes:
  - outputs/reproduction_summary.csv
  - outputs/case1_field_3p2m_timeseries.csv
  - outputs/case2_nhri_f2_timeseries.csv
  - outputs/case3_laurel_run_timeseries.csv
  - outputs/reproduction_overview.png
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model.breach_solver import BreachConfig, run_breach_simulation


def nse(obs: np.ndarray, sim: np.ndarray) -> float:
    return float(1.0 - np.sum((obs - sim) ** 2) / np.sum((obs - np.mean(obs)) ** 2))


def rmse(obs: np.ndarray, sim: np.ndarray) -> float:
    return float(np.sqrt(np.mean((obs - sim) ** 2)))


def load_config(name: str) -> tuple[dict, BreachConfig]:
    meta = json.loads((ROOT / "configs" / name).read_text(encoding="utf-8"))
    return meta, BreachConfig(**meta["parameters"])


def save_timeseries(out_path: Path, cfg: BreachConfig, res: dict, stride: int = 4) -> None:
    hb = cfg.dam_height - res["z_ctrl"]
    b_top = res["B"] + 2.0 * res["z_s"] * hb
    df = pd.DataFrame({
        "time_s": res["t"][::stride],
        "discharge_m3_s": res["Q"][::stride],
        "bottom_width_m": res["B"][::stride],
        "top_width_m": b_top[::stride],
        "mean_width_m": 0.5 * (res["B"][::stride] + b_top[::stride]),
        "breach_depth_m": hb[::stride],
        "water_level_m": res["WL"][::stride],
        "crest_elevation_m": res["z_ctrl"][::stride],
        "factor_of_safety": res["Fs"][::stride],
        "side_slope_z": res["z_s"][::stride],
    })
    df.to_csv(out_path, index=False, encoding="utf-8")


def main() -> None:
    t_start = time.perf_counter()
    out_dir = ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict] = []

    # 1. Case 1: 3.2 m Field Test
    meta1, cfg1 = load_config("case1_field_3p2m.json")
    res1 = run_breach_simulation(cfg1, save_times=[0.0, 240.0, 480.0, 720.0, 960.0, 1200.0])
    obs1 = pd.read_csv(ROOT / "data" / "field_3p2m_observed_timeseries.csv")
    q_sim1 = np.interp(obs1["effective_time_s"].to_numpy(), res1["t"], res1["Q"])
    dz_sim1 = res1["WL"][0] - np.interp(obs1["effective_time_s"].to_numpy(), res1["t"], res1["WL"])
    w_valid = obs1.dropna(subset=["image_width_m"])
    b_sim1 = np.interp(w_valid["effective_time_s"].to_numpy(), res1["t"], res1["B"])

    nse_q1 = nse(obs1["Q_smoothed_m3_s"].to_numpy(), q_sim1)
    rmse_q1 = rmse(obs1["Q_smoothed_m3_s"].to_numpy(), q_sim1)
    nse_b1 = nse(w_valid["image_width_m"].to_numpy(), b_sim1)
    rmse_b1 = rmse(w_valid["image_width_m"].to_numpy(), b_sim1)
    nse_dz1 = nse(obs1["reservoir_drawdown_m"].to_numpy(), dz_sim1)

    save_timeseries(out_dir / "case1_field_3p2m_timeseries.csv", cfg1, res1, stride=4)
    summary_rows.append({
        "case": "3.2 m Field Test",
        "Qp_sim_m3_s": round(res1["Qp"], 2),
        "Qp_obs_m3_s": meta1["observed_metrics"]["Qp_smoothed_m3_s"],
        "Tp_sim": f"{res1['Tp']:.1f} s",
        "B_bot_final_m": round(res1["Bfinal"], 2),
        "B_ave_final_m": round(res1["Bfinal"] + res1["z_s"][-1] * res1["hbfinal"], 2),
        "hb_final_m": round(res1["hbfinal"], 2),
        "NSE_Q": round(nse_q1, 4),
        "RMSE_Q_m3_s": round(rmse_q1, 3),
        "NSE_B": round(nse_b1, 4),
        "RMSE_B_m": round(rmse_b1, 3),
        "NSE_dZ": round(nse_dz1, 4),
    })

    # 2. Case 2: 9.7 m NHRI#F2
    meta2, cfg2 = load_config("case2_nhri_f2.json")
    res2 = run_breach_simulation(cfg2, save_times=[0.0, 2500.0, 3400.0, 5800.0])
    obs2 = pd.read_csv(ROOT / "data" / "nhri_f2_digitized_hydrograph.csv")
    q_thresh = meta2["onset_alignment"]["discharge_threshold_m3_s"]
    t0_2 = float(res2["t"][np.argmax(res2["Q"] >= q_thresh)])
    t_min2 = (res2["t"] - t0_2) / 60.0
    tp_min2 = (res2["Tp"] - t0_2) / 60.0
    eval_grid = np.arange(17) * 3.0
    q_obs2_17 = np.interp(eval_grid, obs2["elapsed_time_min"].to_numpy(), obs2["observed_discharge_m3_s"].to_numpy())
    q_sim2_17 = np.interp(eval_grid, t_min2, res2["Q"])
    nse_q2 = nse(q_obs2_17, q_sim2_17)
    rmse_q2 = rmse(q_obs2_17, q_sim2_17)
    b48 = float(np.interp(48.0, t_min2, res2["B"]))
    zs48 = float(np.interp(48.0, t_min2, res2["z_s"]))
    hb48 = float(cfg2.dam_height - np.interp(48.0, t_min2, res2["z_ctrl"]))
    btop48 = b48 + 2.0 * zs48 * hb48
    bave48 = 0.5 * (b48 + btop48)

    save_timeseries(out_dir / "case2_nhri_f2_timeseries.csv", cfg2, res2, stride=10)
    summary_rows.append({
        "case": "NHRI#F2 (9.7 m)",
        "Qp_sim_m3_s": round(res2["Qp"], 2),
        "Qp_obs_m3_s": meta2["observed_metrics"]["Qp_m3_s"],
        "Tp_sim": f"{tp_min2:.2f} min",
        "B_bot_final_m": round(b48, 2),
        "B_ave_final_m": round(bave48, 2),
        "hb_final_m": round(hb48, 2),
        "NSE_Q": round(nse_q2, 4),
        "RMSE_Q_m3_s": round(rmse_q2, 3),
        "NSE_B": np.nan,
        "RMSE_B_m": np.nan,
        "NSE_dZ": np.nan,
    })

    # 3. Case 3: 12.8 m Laurel Run Dam
    meta3, cfg3 = load_config("case3_laurel_run.json")
    res3 = run_breach_simulation(cfg3, save_times=[0.0, 1800.0, 2500.0, 5400.0])
    hb3 = cfg3.dam_height - res3["z_ctrl"][-1]
    b_bot3 = float(res3["B"][-1])
    b_top3 = float(b_bot3 + 2.0 * res3["z_s"][-1] * hb3)
    b_ave3 = 0.5 * (b_bot3 + b_top3)

    save_timeseries(out_dir / "case3_laurel_run_timeseries.csv", cfg3, res3, stride=10)
    summary_rows.append({
        "case": "Laurel Run Dam (12.8 m)",
        "Qp_sim_m3_s": round(res3["Qp"], 1),
        "Qp_obs_m3_s": meta3["observed_metrics"]["Qp_slope_area_m3_s"],
        "Tp_sim": f"{res3['Tp'] / 60.0:.2f} min",
        "B_bot_final_m": round(b_bot3, 2),
        "B_ave_final_m": round(b_ave3, 2),
        "hb_final_m": round(hb3, 2),
        "NSE_Q": np.nan,
        "RMSE_Q_m3_s": np.nan,
        "NSE_B": np.nan,
        "RMSE_B_m": np.nan,
        "NSE_dZ": np.nan,
    })

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(out_dir / "reproduction_summary.csv", index=False, encoding="utf-8")

    # Overview 3-panel verification figure
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), dpi=200)
    axes[0].plot(res1["t"], res1["Q"], color="#1F4E79", lw=2.0, label="Model Q(t)")
    axes[0].scatter(obs1["effective_time_s"][::3], obs1["Q_smoothed_m3_s"][::3], s=18, facecolors="none", edgecolors="#B83B2A", lw=1.1, label="Observed (smoothed)")
    axes[0].set_title(f"(a) 3.2 m Field Test (NSE = {nse_q1:.3f})", fontsize=10, fontweight="bold")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Discharge (m³/s)")
    axes[0].legend(frameon=False, fontsize=8.5)

    mask2 = (t_min2 >= 0.0) & (t_min2 <= 48.0)
    axes[1].plot(t_min2[mask2], res2["Q"][mask2], color="#1F4E79", lw=2.0, label="Model Q(t)")
    axes[1].scatter(obs2["elapsed_time_min"], obs2["observed_discharge_m3_s"], s=18, facecolors="none", edgecolors="#B83B2A", lw=1.1, label="Zhong et al. (2019)")
    axes[1].set_title(f"(b) NHRI#F2 9.7 m (NSE = {nse_q2:.3f})", fontsize=10, fontweight="bold")
    axes[1].set_xlabel("Elapsed time from 0.5 m³/s (min)")
    axes[1].set_ylabel("Discharge (m³/s)")
    axes[1].legend(frameon=False, fontsize=8.5)

    axes[2].plot(res3["t"] / 60.0, res3["Q"], color="#1F4E79", lw=2.0, label=f"Model Qp = {res3['Qp']:.0f} m³/s")
    axes[2].axhline(1050.0, color="#B83B2A", ls="--", lw=1.4, label="Reported slope-area (1,050 m³/s)")
    axes[2].set_title(f"(c) Laurel Run 12.8 m (B_ave = {b_ave3:.1f} m)", fontsize=10, fontweight="bold")
    axes[2].set_xlabel("Time (min)")
    axes[2].set_ylabel("Discharge (m³/s)")
    axes[2].set_ylim(0.0, 1180.0)
    axes[2].legend(frameon=False, fontsize=8.5, loc="upper left")

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, color="#E2E6EA", lw=0.7)

    fig.tight_layout()
    fig.savefig(out_dir / "reproduction_overview.png", dpi=220)
    plt.close(fig)

    print("=== Reproduction Summary ===")
    print(df_sum.to_string(index=False))
    print(f"\nCompleted in {time.perf_counter() - t_start:.2f} s. Outputs written to {out_dir}")


if __name__ == "__main__":
    main()
