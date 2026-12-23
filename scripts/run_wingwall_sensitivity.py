"""Standalone lateral-confinement (wing-wall) sensitivity diagnostic (Table S6E).

Leaves model/breach_solver.py completely untouched on disk. Constructs reversible,
in-memory diagnostic solver variants to reproduce all six Table S6E analyses for the
3.2 m cohesive embankment field test (L_emb = 10.0 m, dt = 0.25 s, dx = 0.10 m):
  1. Baseline field-test comparison (Reference vs. Hydraulic truncation vs.
     Truncation + limited soil height), including discharge/width/drawdown NSE & RMSE.
  2. Figure 6e transverse cross-section comparison against 199 surveyed elevation points
     (y = -4.95 to 4.95 m at 0.05 m spacing).
  3. Pre-peak > 10 m projected top-width exceedance timing across Morris (320 runs) and
     QMC (1,024 runs), evaluated at both the model crest-maximum depth hb and the
     Figure 6 crest midpoint (x = 7.052 m).
  4. Paired Morris (320 runs) and QMC (1,024 runs) comparisons under Hydraulic truncation
     and Truncation + limited soil height (reporting QMC B1200 P5/Median/P95, Morris
     B1200 ranking shift, and max peak/timing changes).
  5. Paired 4,608-run Sobol comparison (N=512 base pairs, centered Saltelli S1 and
     Jansen ST) under Hydraulic truncation and Truncation + limited soil height.
  6. Severe earlier-contact stress test on all 24 crest-midpoint pre-peak exceedance
     cases (stopping additional collapse widening upon first midpoint exceedance > 10 m).

Usage:
  python scripts/run_wingwall_sensitivity.py --quick   # Baseline + Fig 6e + Morris (~15 s)
  python scripts/run_wingwall_sensitivity.py --full    # Full Table S6E reproduction
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import types
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import qmc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model.breach_solver import BreachConfig, run_breach_simulation
from scripts.run_uq_screening import (
    OUTPUT_KEYS,
    SEED_MORRIS,
    SEED_QMC,
    SEED_SOBOL,
    compute_morris_stats,
    compute_run_fingerprint,
    compute_sobol_indices,
    generate_morris_trajectories,
    load_uq_setup,
    map_unit,
)

TRAPZ = getattr(np, "trapezoid", np.trapz)
SOLVER_PATH = ROOT / "model" / "breach_solver.py"


def _patch_once(src: str, old: str, new: str) -> str:
    if src.count(old) != 1:
        raise RuntimeError(f"Expected exactly 1 occurrence of patch anchor: {old!r}")
    return src.replace(old, new, 1)


_MANNING_TRUNCATION = """
        hit_m = (h > h_wall)
        if np.any(hit_m):
            active_i = (idx_arr >= (i_up_toe if z_crest <= cfg.bed_floor + 0.05 else i_ctrl)) & (idx_arr <= i_down_toe)
            wall_events[1] += int(np.any(hit_m & active_i))
            hs = h[hit_m]
            kk = (Q_out * cfg.manning_n) / np.sqrt(s_hyd[hit_m])
            aw = (B + z_s * h_wall) * h_wall
            pw = B + 2.0 * h_wall * np.sqrt(1.0 + z_s * z_s)
            for _ in range(6):
                aa = aw + cfg.dam_length_axial * (hs - h_wall)
                pp = pw + 2.0 * (hs - h_wall)
                rr = aa / pp
                f1 = rr ** (2.0 / 3.0)
                deriv = f1 * ((5.0 / 3.0) * cfg.dam_length_axial - (4.0 / 3.0) * rr)
                hs = np.maximum(h_wall, hs - (aa * f1 - kk) / deriv)
            aa = aw + cfg.dam_length_axial * (hs - h_wall)
            pp = pw + 2.0 * (hs - h_wall)
            rr = aa / pp
            h[hit_m], A[hit_m], R[hit_m], v[hit_m] = hs, aa, rr, Q_out / aa
"""


@lru_cache(maxsize=8)
def build_diagnostic_solver(mode: str):
    """Build an in-memory diagnostic variant of model/breach_solver.py without touching disk."""
    if mode not in ("probe", "cut", "soil", "midstop"):
        raise ValueError(f"Unsupported mode: {mode}")
    src = SOLVER_PATH.read_text(encoding="utf-8")

    if mode == "probe":
        src = _patch_once(
            src,
            "    hist_zc = np.zeros(n_steps + 1)",
            "    hist_zc = np.zeros(n_steps + 1)\n"
            "    hist_zmid = np.zeros(n_steps + 1)\n"
            "    mid_x = 0.5 * (crest_start + crest_end)",
        )
        src = _patch_once(
            src,
            "        hist_zc[k] = z_crest",
            "        hist_zc[k] = z_crest\n        hist_zmid[k] = float(np.interp(mid_x, x, z))",
        )
        src = _patch_once(
            src,
            '        "config": cfg.to_dict(),',
            '        "z_mid": hist_zmid, "config": cfg.to_dict(),',
        )
    else:
        src = _patch_once(src, "    t = 0.0", "    wall_events = [0, 0, 0, 0]\n    t = 0.0")
        src = _patch_once(
            src,
            '        "config": cfg.to_dict(),',
            '        "wall_events": wall_events, "config": cfg.to_dict(),',
        )
        start = "        B_eff = B + 0.8 * z_s * H_c"
        src = _patch_once(
            src,
            start,
            start
            + "\n"
            "        h_wall = max(0.0, (cfg.dam_length_axial - B) / (2.0 * z_s))\n"
            "        if H_c > h_wall:\n"
            "            wall_events[0] += 1\n"
            "            B_eff -= 0.8 * z_s * H_c * ((H_c - h_wall) / H_c) ** 2.5\n",
        )
        src = _patch_once(src, "        # Save snapshot", _MANNING_TRUNCATION + "        # Save snapshot")
        p0 = "            P_c = B + 2.0 * h_c * np.sqrt(1.0 + z_s * z_s)"
        src = _patch_once(
            src,
            p0,
            p0
            + "\n"
            "            if h_c > h_wall:\n"
            "                wall_events[2] += 1\n"
            "                A_c = (B + z_s * h_wall) * h_wall + cfg.dam_length_axial * (h_c - h_wall)\n"
            "                P_c = B + 2.0 * h_wall * np.sqrt(1.0 + z_s * z_s) + 2.0 * (h_c - h_wall)\n",
        )
        if mode == "soil":
            src = _patch_once(
                src,
                "        c_t = cfg.cohesion_sat",
                "        if H_b > h_wall:\n"
                "            wall_events[3] += 1\n"
                "            H_b = max(1e-10, h_wall)\n"
                "        c_t = cfg.cohesion_sat",
            )
        elif mode == "midstop":
            src = _patch_once(
                src,
                "    wall_events = [0, 0, 0, 0]",
                "    wall_events = [0, 0, 0, 0]\n    halt_at = -1.0\n    mid_x = 0.5 * (crest_start + crest_end)",
            )
            src = _patch_once(
                src,
                "        hist_t[k] = t",
                "        if halt_at < 0.0 and B + 2.0 * z_s * (cfg.dam_height - float(np.interp(mid_x, x, z))) > cfg.dam_length_axial:\n"
                "            halt_at = t\n"
                "        if halt_at >= 0.0:\n"
                "            E_col = 0.0\n"
                "        hist_t[k] = t",
            )
            src = _patch_once(
                src,
                '        "wall_events": wall_events,',
                '        "halt_at": halt_at, "wall_events": wall_events,',
            )

    mod = types.ModuleType(f"_wingwall_diag_{mode}")
    sys.modules[mod.__name__] = mod
    exec(compile(src, f"<wingwall_{mode}>", "exec"), mod.__dict__)
    return mod.run_breach_simulation


def _make_cfg(base: dict, spec: list[dict], u: np.ndarray | None, dt: float = 0.25) -> BreachConfig:
    params = dict(base)
    if u is not None:
        params.update(map_unit(u, spec, force_linear=False))
    params["dt"] = float(dt)
    params["dam_length_axial"] = 10.0
    return BreachConfig(**params)


def _extract_metrics(cfg: BreachConfig, res: dict) -> np.ndarray:
    idx_600 = int(round(600.0 / cfg.dt))
    return np.array([
        res["Qp"],
        res["Tp"],
        res["Bfinal"],
        res["hbfinal"],
        res["max_widening_rate"],
        cfg.dam_height - res["z_ctrl"][idx_600],
    ], dtype=float)


def _first_gt_10(width_arr: np.ndarray, dt: float) -> float:
    idx = np.where(width_arr > 10.0)[0]
    return float(idx[0] * dt) if idx.size else float("nan")


def _worker_paired_full(task: tuple) -> dict:
    """Run reference probe + paired cut & soil diagnostics for one sample."""
    tag, u, base, spec, dt = task
    cfg = _make_cfg(base, spec, u, dt=dt)

    # 1. Exact unmodified physics + midpoint bed elevation recording
    r_ref = build_diagnostic_solver("probe")(cfg, save_times=[])
    y_ref = _extract_metrics(cfg, r_ref)
    t_pk = float(r_ref["Tp"])
    j_pk = int(round(t_pk / dt))

    hb_t = cfg.dam_height - r_ref["z_ctrl"]
    w_hb = r_ref["B"] + 2.0 * r_ref["z_s"] * hb_t
    w_mid = r_ref["B"] + 2.0 * r_ref["z_s"] * (cfg.dam_height - r_ref["z_mid"])

    t_hb = _first_gt_10(w_hb, dt)
    t_mid = _first_gt_10(w_mid, dt)

    if np.isnan(t_hb):
        hb_cls = "none"
    elif t_hb < t_pk:
        hb_cls = "pre"
    elif t_hb == t_pk:
        hb_cls = "at"
    else:
        hb_cls = "post"

    mid_pre = bool(not np.isnan(t_mid) and t_mid < t_pk)
    rising_end = bool(t_pk >= cfg.total_time - 1e-6 and r_ref["Q"][-1] > r_ref["Q"][-2])

    # Check if hydraulic truncation can ever activate (fast upper bound check on H_c & Manning depth)
    # Using exact H_c from z_ctrl smooth sill and conservative upper bound on depth
    z_s = r_ref["z_s"]
    B = r_ref["B"]
    h_wall = np.maximum(0.0, (cfg.dam_length_axial - B) / (2.0 * z_s))
    z_eff = 0.5 * (r_ref["z_ctrl"] + cfg.z_res_bed + np.sqrt((r_ref["z_ctrl"] - cfg.z_res_bed) ** 2 + cfg.ctrl_smooth_eps ** 2))
    H_c = np.maximum(0.0, r_ref["WL"] - z_eff)
    # Conservative Manning flow-depth check at minimum friction slope s_min
    Aw = (B + z_s * h_wall) * h_wall
    Pw = B + 2.0 * h_wall * np.sqrt(1.0 + z_s * z_s)
    Q_cap_min = np.where(Aw > 0.0, (Aw * (Aw / np.maximum(Pw, 1e-12)) ** (2.0 / 3.0)) * np.sqrt(cfg.s_min) / cfg.manning_n, 0.0)
    hyd_possible = bool(np.any(H_c > h_wall) or np.any(r_ref["Q"] > Q_cap_min))

    if hyd_possible:
        r_cut = build_diagnostic_solver("cut")(cfg, save_times=[])
        y_cut = _extract_metrics(cfg, r_cut)
        cut_events = [int(v) for v in r_cut["wall_events"]]
    else:
        y_cut = y_ref.copy()
        cut_events = [0, 0, 0, 0]

    # Soil-height limit can activate only if geometry ever exceeds 10 m or hydraulics touched
    if hb_cls != "none" or hyd_possible:
        r_soil = build_diagnostic_solver("soil")(cfg, save_times=[])
        y_soil = _extract_metrics(cfg, r_soil)
        soil_events = [int(v) for v in r_soil["wall_events"]]
    else:
        y_soil = y_ref.copy()
        soil_events = [0, 0, 0, 0]

    # Severe earlier-contact stress test on pre-peak midpoint cases
    midstop_dQp_pct = 0.0
    midstop_dTp_s = 0.0
    if mid_pre:
        r_ms = build_diagnostic_solver("midstop")(cfg, save_times=[])
        midstop_dQp_pct = float(100.0 * (r_ms["Qp"] / y_ref[0] - 1.0))
        midstop_dTp_s = float(r_ms["Tp"] - y_ref[1])

    return {
        "id": tag,
        "y_ref": y_ref,
        "y_cut": y_cut,
        "y_soil": y_soil,
        "hb_cls": hb_cls,
        "t_hb": t_hb,
        "t_mid": t_mid,
        "mid_pre": mid_pre,
        "rising_end": rising_end,
        "w_hb_at_peak": float(w_hb[j_pk]),
        "w_mid_at_peak": float(w_mid[j_pk]),
        "w_head_max": float(np.max(B + 2.0 * z_s * H_c)),
        "cut_touched": int(any(cut_events)),
        "cut_events": cut_events,
        "soil_events": soil_events,
        "midstop_dQp_pct": midstop_dQp_pct,
        "midstop_dTp_s": midstop_dTp_s,
    }


def _worker_sobol_soil(task: tuple) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run paired hydraulic-truncation and soil-height diagnostics for one Sobol point.

    When y_ref_known is provided (from outputs/uq/sobol_raw_full.npz), runs soil once
    and reuses y_ref if neither soil nor hydraulics triggered; runs cut only when
    hydraulics actually touched (events[0:3] > 0), saving >50% wall-clock time with
    zero approximation!
    """
    u, base, spec, dt, y_ref_known = task
    cfg = _make_cfg(base, spec, u, dt=dt)

    if y_ref_known is not None:
        r_soil = build_diagnostic_solver("soil")(cfg, save_times=[])
        y_soil = _extract_metrics(cfg, r_soil)
        ev = r_soil["wall_events"]
        # Check hydraulic truncation whenever soil touched hydraulics OR reference B1200 >= 7.0 m (safe superset of all cut candidates)
        if ev[0] > 0 or ev[1] > 0 or ev[2] > 0 or y_ref_known[2] >= 7.0:
            r_cut = build_diagnostic_solver("cut")(cfg, save_times=[])
            y_cut = _extract_metrics(cfg, r_cut)
        else:
            y_cut = y_ref_known.copy()
        return y_ref_known, y_cut, y_soil

    r_ref = run_breach_simulation(cfg, save_times=[])
    y_ref = _extract_metrics(cfg, r_ref)

    B, z_s = r_ref["B"], r_ref["z_s"]
    hb_t = cfg.dam_height - r_ref["z_ctrl"]
    h_wall = np.maximum(0.0, (cfg.dam_length_axial - B) / (2.0 * z_s))
    z_eff = 0.5 * (r_ref["z_ctrl"] + cfg.z_res_bed + np.sqrt((r_ref["z_ctrl"] - cfg.z_res_bed) ** 2 + cfg.ctrl_smooth_eps ** 2))
    H_c = np.maximum(0.0, r_ref["WL"] - z_eff)
    Aw = (B + z_s * h_wall) * h_wall
    Pw = B + 2.0 * h_wall * np.sqrt(1.0 + z_s * z_s)
    Q_cap_min = np.where(Aw > 0.0, (Aw * (Aw / np.maximum(Pw, 1e-12)) ** (2.0 / 3.0)) * np.sqrt(cfg.s_min) / cfg.manning_n, 0.0)
    hyd_possible = bool(np.any(H_c > h_wall) or np.any(r_ref["Q"] > Q_cap_min))
    geom_exceed = bool(np.any(B + 2.0 * z_s * hb_t > 10.0))

    if hyd_possible:
        r_cut = build_diagnostic_solver("cut")(cfg, save_times=[])
        y_cut = _extract_metrics(cfg, r_cut)
    else:
        y_cut = y_ref.copy()

    if geom_exceed or hyd_possible:
        r_soil = build_diagnostic_solver("soil")(cfg, save_times=[])
        y_soil = _extract_metrics(cfg, r_soil)
    else:
        y_soil = y_ref.copy()

    return y_ref, y_cut, y_soil


def nse(obs: np.ndarray, sim: np.ndarray) -> float:
    return float(1.0 - np.sum((obs - sim) ** 2) / np.sum((obs - np.mean(obs)) ** 2))


def rmse(obs: np.ndarray, sim: np.ndarray) -> float:
    return float(np.sqrt(np.mean((obs - sim) ** 2)))


def evaluate_baseline_and_profile(base: dict, spec: list[dict], out_dir: Path, tag: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reproduce Table S6E baseline metrics and Figure 6e 199-point elevation error."""
    obs = pd.read_csv(ROOT / "data" / "field_3p2m_observed_timeseries.csv")
    w_valid = obs.dropna(subset=["image_width_m"])
    trans = pd.read_csv(ROOT / "data" / "field_3p2m_observed_transverse_profiles.csv")
    trans_final = trans[trans["stage_label"] == "final_1200s"]
    y_obs = trans_final["transverse_y_m"].to_numpy(dtype=float)
    z_obs = trans_final["observed_elevation_m"].to_numpy(dtype=float)
    x_grid = np.linspace(-5.0, 5.0, 501)

    cfg = _make_cfg(base, spec, None, dt=0.25)
    base_rows = []
    prof_rows = []

    for mode, label in [
        ("ref", "Reference"),
        ("cut", "Hydraulic truncation"),
        ("soil", "Truncation + limited soil height"),
    ]:
        fn = run_breach_simulation if mode == "ref" else build_diagnostic_solver(mode)
        r = fn(cfg, save_times=[1200.0])

        q_sim = np.interp(obs["effective_time_s"].to_numpy(), r["t"], r["Q"])
        dz_sim = r["WL"][0] - np.interp(obs["effective_time_s"].to_numpy(), r["t"], r["WL"])
        b_sim = np.interp(w_valid["effective_time_s"].to_numpy(), r["t"], r["B"])

        base_rows.append({
            "mode": mode,
            "label": label,
            "Qp_m3_s": float(r["Qp"]),
            "Tp_s": float(r["Tp"]),
            "Q1200_m3_s": float(r["Q"][-1]),
            "B1200_m": float(r["Bfinal"]),
            "hb1200_m": float(r["hbfinal"]),
            "NSE_Q": nse(obs["Q_smoothed_m3_s"].to_numpy(), q_sim),
            "RMSE_Q_m3_s": rmse(obs["Q_smoothed_m3_s"].to_numpy(), q_sim),
            "NSE_B": nse(w_valid["image_width_m"].to_numpy(), b_sim),
            "RMSE_B_m": rmse(w_valid["image_width_m"].to_numpy(), b_sim),
            "NSE_dZ": nse(obs["reservoir_drawdown_m"].to_numpy(), dz_sim),
            "V_out_m3": float(TRAPZ(r["Q"], dx=cfg.dt)),
            "B_shortfall_vs_image_m": float(6.89 - r["Bfinal"]),
        })

        # Figure 6e 199-point elevation error at crest midpoint
        mid_x = 0.5 * (r["crest_start"] + r["crest_end"])
        z0 = float(np.interp(mid_x, r["x"], r["profiles"][1200.0]))
        B_f, zs_f = float(r["B"][-1]), float(r["z_s"][-1])
        h_sim_grid = np.minimum(cfg.dam_height, z0 + np.maximum(np.abs(x_grid) - 0.5 * B_f, 0.0) / zs_f)
        z_sim = np.interp(y_obs, x_grid, h_sim_grid)
        diff = z_sim - z_obs
        prof_rows.append({
            "mode": mode,
            "n_points": int(len(y_obs)),
            "mid_bed_z_m": z0,
            "raw_top_width_m": float(B_f + 2.0 * zs_f * (cfg.dam_height - z0)),
            "rmse_m": float(np.sqrt(np.mean(diff ** 2))),
            "mae_m": float(np.mean(np.abs(diff))),
            "mean_bias_m": float(np.mean(diff)),
        })

    df_base = pd.DataFrame(base_rows)
    df_prof = pd.DataFrame(prof_rows)
    df_base.to_csv(out_dir / f"table_s6e_baseline_{tag}.csv", index=False)
    df_prof.to_csv(out_dir / f"table_s6e_profile_199pts_{tag}.csv", index=False)
    return df_base, df_prof


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce Table S6E wing-wall lateral-confinement diagnostics.")
    parser.add_argument("--full", action="store_true", help="Full Table S6E reproduction (Morris 320 + QMC 1,024 + Sobol 4,608)")
    parser.add_argument("--quick", action="store_true", help="Fast verification (Baseline + Fig 6e + Morris 320 only)")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "wingwall")
    args = parser.parse_args()

    t0 = time.perf_counter()
    base, spec = load_uq_setup()
    k = len(spec)
    symbols = [p["symbol"] for p in spec]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_workers = max(1, int(args.workers))

    tag = "full" if args.full else "quick"
    print(f"=== Table S6E Wing-Wall Sensitivity Diagnostic ({tag}) | workers={n_workers} ===", flush=True)

    # 1 & 2. Baseline + Figure 6e 199-point profile
    df_base, df_prof = evaluate_baseline_and_profile(base, spec, out_dir, tag)
    base_probe = _worker_paired_full(("base", None, base, spec, 0.25))
    print("[1/4] Baseline & Fig 6e 199-pt profile done:", flush=True)
    print(df_base[["label", "Qp_m3_s", "Tp_s", "Q1200_m3_s", "B1200_m", "NSE_Q", "NSE_B"]].to_string(index=False))
    print(df_prof[["mode", "n_points", "raw_top_width_m", "rmse_m", "mae_m"]].to_string(index=False))

    # 3. Morris 320 runs (always run even in --quick; takes ~8-15 s in parallel)
    trajs, _ = generate_morris_trajectories(k=k, r=40, p=6, seed=SEED_MORRIS)
    X_mor = trajs.reshape(-1, k)
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        t1 = time.perf_counter()
        mor_tasks = [(f"M{i+1:04d}", u, base, spec, 0.25) for i, u in enumerate(X_mor)]
        mor_res = list(pool.map(_worker_paired_full, mor_tasks, chunksize=max(1, len(mor_tasks) // (n_workers * 4))))
        print(f"[2/4] Morris 320 paired diagnostics done in {time.perf_counter() - t1:.1f} s", flush=True)

        qmc_res = []
        sobol_summary = None
        if args.full:
            # 4. QMC 1,024 paired diagnostics
            t2 = time.perf_counter()
            U_qmc = qmc.Sobol(d=k, scramble=True, seed=SEED_QMC).random_base2(m=10)
            qmc_tasks = [(f"Q{i+1:04d}", u, base, spec, 0.25) for i, u in enumerate(U_qmc)]
            qmc_res = list(pool.map(_worker_paired_full, qmc_tasks, chunksize=max(1, len(qmc_tasks) // (n_workers * 4))))
            print(f"[3/4] QMC 1,024 paired diagnostics done in {time.perf_counter() - t2:.1f} s", flush=True)

            # 5. Sobol 4,608 paired diagnostics (reuse outputs/uq/sobol_raw_full.npz if available)
            t3 = time.perf_counter()
            U_sob = qmc.Sobol(d=2 * k, scramble=True, seed=SEED_SOBOL).random_base2(m=9)
            A, B = U_sob[:, :k], U_sob[:, k:]
            sob_pts = list(A) + list(B)
            for i in range(k):
                ABi = A.copy()
                ABi[:, i] = B[:, i]
                sob_pts.extend(ABi)
            sob_ref_path = ROOT / "outputs" / "uq" / "sobol_raw_full.npz"
            expected_fp = compute_run_fingerprint(
                base, spec, 0.25, 40,
                [("mixed_10m", 10.0, False), ("linear_10m", 10.0, True), ("mixed_8p5m", 8.5, False), ("mixed_30m", 30.0, False)],
                9, 10,
            )
            y_ref_flat = None
            if sob_ref_path.exists():
                with np.load(sob_ref_path, allow_pickle=False) as zf:
                    stored_fp = str(zf["fingerprint"].item()) if "fingerprint" in zf.files else ""
                    if stored_fp == expected_fp and np.allclose(zf["U_sobol"], U_sob, atol=1e-12):
                        y_ref_flat = zf["Y_sobol"].reshape(-1, len(OUTPUT_KEYS))
                        print("  (Reusing fingerprint-verified reference Sobol 4,608 outputs from outputs/uq/sobol_raw_full.npz)", flush=True)
                    else:
                        print("  (outputs/uq/sobol_raw_full.npz fingerprint mismatch or missing; recomputing reference Sobol)", flush=True)
            sob_tasks = [(u, base, spec, 0.25, None if y_ref_flat is None else y_ref_flat[idx]) for idx, u in enumerate(sob_pts)]
            sob_out = list(pool.map(_worker_sobol_soil, sob_tasks, chunksize=max(1, len(sob_tasks) // (n_workers * 4))))
            Y_ref_s = np.array([x[0] for x in sob_out]).reshape(k + 2, 512, len(OUTPUT_KEYS))
            Y_cut_s = np.array([x[1] for x in sob_out]).reshape(k + 2, 512, len(OUTPUT_KEYS))
            Y_soil_s = np.array([x[2] for x in sob_out]).reshape(k + 2, 512, len(OUTPUT_KEYS))

            S1_ref, ST_ref = compute_sobol_indices(Y_ref_s)
            S1_cut, ST_cut = compute_sobol_indices(Y_cut_s)
            S1_soil, ST_soil = compute_sobol_indices(Y_soil_s)

            dQp_sob_pct = float(100.0 * np.max(np.abs(Y_soil_s[:, :, 0] / Y_ref_s[:, :, 0] - 1.0)))
            dTp_sob_s = float(np.max(np.abs(Y_soil_s[:, :, 1] - Y_ref_s[:, :, 1])))
            max_dST_Qp = float(np.max(np.abs(ST_soil[:, 0] - ST_ref[:, 0])))
            max_dST_Tp = float(np.max(np.abs(ST_soil[:, 1] - ST_ref[:, 1])))

            sobol_summary = {
                "N_base": 512,
                "total_runs": len(sob_tasks),
                "ST_B1200_ref": {symbols[i]: float(ST_ref[i, 2]) for i in range(k)},
                "ST_B1200_cut": {symbols[i]: float(ST_cut[i, 2]) for i in range(k)},
                "ST_B1200_soil": {symbols[i]: float(ST_soil[i, 2]) for i in range(k)},
                "top2_Qp_preserved": bool(np.all(np.argsort(-ST_ref[:, 0])[:2] == np.argsort(-ST_soil[:, 0])[:2])),
                "top2_Tp_preserved": bool(np.all(np.argsort(-ST_ref[:, 1])[:2] == np.argsort(-ST_soil[:, 1])[:2])),
                "max_abs_dST_Qp": max_dST_Qp,
                "max_abs_dST_Tp": max_dST_Tp,
                "max_Qp_rel_change_pct_soil": dQp_sob_pct,
                "max_Tp_abs_change_s_soil": dTp_sob_s,
            }
            print(f"[4/4] Sobol 4,608 paired diagnostics done in {time.perf_counter() - t3:.1f} s", flush=True)

    def summarize_group(name: str, items: list[dict]) -> dict:
        y_ref = np.array([x["y_ref"] for x in items])
        y_cut = np.array([x["y_cut"] for x in items])
        y_soil = np.array([x["y_soil"] for x in items])
        n = len(items)
        return {
            "group": name,
            "n": n,
            "hb_pre": sum(x["hb_cls"] == "pre" for x in items),
            "hb_at": sum(x["hb_cls"] == "at" for x in items),
            "hb_post": sum(x["hb_cls"] == "post" for x in items),
            "hb_none": sum(x["hb_cls"] == "none" for x in items),
            "mid_pre": sum(x["mid_pre"] for x in items),
            "rising_end": sum(x["rising_end"] for x in items),
            "cut_touched": sum(x["cut_touched"] for x in items),
            "cut_max_dQp_pct": float(100.0 * np.max(np.abs(y_cut[:, 0] / y_ref[:, 0] - 1.0))),
            "cut_max_dTp_s": float(np.max(np.abs(y_cut[:, 1] - y_ref[:, 1]))),
            "soil_max_dQp_pct": float(100.0 * np.max(np.abs(y_soil[:, 0] / y_ref[:, 0] - 1.0))),
            "soil_max_dTp_s": float(np.max(np.abs(y_soil[:, 1] - y_ref[:, 1]))),
            "B1200_ref_p05_p50_p95": [float(v) for v in np.percentile(y_ref[:, 2], [5, 50, 95])],
            "B1200_cut_p05_p50_p95": [float(v) for v in np.percentile(y_cut[:, 2], [5, 50, 95])],
            "B1200_soil_p05_p50_p95": [float(v) for v in np.percentile(y_soil[:, 2], [5, 50, 95])],
        }

    # Morris B1200 ranking under soil-height limit
    Y_mor_ref = np.array([x["y_ref"] for x in mor_res])
    Y_mor_soil = np.array([x["y_soil"] for x in mor_res])
    mor_ref_stats = compute_morris_stats(trajs, Y_mor_ref, limit_m=10.0)
    mor_soil_stats = compute_morris_stats(trajs, Y_mor_soil, limit_m=10.0)
    mor_b_rank_ref = [symbols[i] for i in np.argsort(-np.array(mor_ref_stats["mu_star_pct"])[:, 2])]
    mor_b_rank_soil = [symbols[i] for i in np.argsort(-np.array(mor_soil_stats["mu_star_pct"])[:, 2])]

    mor_sum = summarize_group("Morris", mor_res)
    qmc_sum = summarize_group("QMC", qmc_res) if qmc_res else None

    # Pre-peak midpoint stress test summary (all pre-peak cases across Morris + QMC)
    all_mid_pre = [x for x in mor_res + qmc_res if x["mid_pre"]]
    stress_rows = [{
        "id": x["id"],
        "hb_pre": x["hb_cls"] == "pre",
        "t_hb_s": x["t_hb"],
        "t_mid_s": x["t_mid"],
        "Tp_ref_s": float(x["y_ref"][1]),
        "midstop_dQp_pct": x["midstop_dQp_pct"],
        "midstop_dTp_s": x["midstop_dTp_s"],
    } for x in all_mid_pre]
    pd.DataFrame(stress_rows).to_csv(out_dir / f"table_s6e_prepeak_midpoint_stress_{tag}.csv", index=False)

    summary = {
        "mode": tag,
        "baseline_geometry": {
            "w_hb_at_peak_m": base_probe["w_hb_at_peak"],
            "t_hb_exceed_10m_s": base_probe["t_hb"],
            "w_mid_at_peak_m": base_probe["w_mid_at_peak"],
            "t_mid_exceed_10m_s": base_probe["t_mid"],
            "w_head_max_m": base_probe["w_head_max"],
        },
        "morris_320": mor_sum,
        "morris_B1200_rank_ref": mor_b_rank_ref,
        "morris_B1200_rank_soil": mor_b_rank_soil,
        "qmc_1024": qmc_sum,
        "sobol_4608": sobol_summary,
        "midstop_stress": {
            "n_cases": len(all_mid_pre),
            "max_peak_reduction_pct": float(-min(x["midstop_dQp_pct"] for x in all_mid_pre)) if all_mid_pre else 0.0,
            "max_peak_advance_s": float(-min(x["midstop_dTp_s"] for x in all_mid_pre)) if all_mid_pre else 0.0,
        },
    }
    out_json = out_dir / f"table_s6e_summary_{tag}.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nCompleted Table S6E diagnostics in {time.perf_counter() - t0:.1f} s. Summary written to {out_json}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
