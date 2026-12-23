"""Reproducible global sensitivity analysis and QMC uncertainty propagation.

Reproduces Table S6A-D and the Figure 9a-d datasets for the 3.2 m cohesive
embankment field test using the unmodified production solver (model/breach_solver.py):
  - Part A (Table S6A): Mixed-scale Morris screening (r=40, p=6, Delta=0.6, seed=42),
    reporting SD-normalized mu*/SD and sigma/SD across all 5 primary outputs.
  - Part B (Table S6B): Variance-based Sobol indices (14-D scrambled Sobol, seed=101,
    N=512 base pairs -> 4,608 runs; mean-centered Saltelli S1 and Jansen ST across all
    5 primary outputs plus mid-event depth hb,600, with N=256 vs. 512 convergence check).
  - Part C (Table S6C): Sampling-scale and bottom-width-limit Morris comparisons
    (Mixed 10 m, Linear 10 m, Mixed 8.5 m, Mixed 30 m) and cap-hit counts.
  - Part D (Table S6D & Figure 9c,d): 7-D scrambled Sobol QMC propagation (seed=2025,
    N=1,024 with nested N=512 check), full 10 s Q(t) and B(t) time series and pointwise
    percentile envelopes (P5, P25, P50, P75, P95), conditional Tp excluding runs still
    rising at 1,200 s, crest-within-0.01 m count, and recession-with-widening check.

Usage:
  python scripts/run_uq_screening.py --quick   # Fast verification (~15-25 s)
  python scripts/run_uq_screening.py --full    # Full paper reproduction (Table S6A-D)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import qmc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model.breach_solver import BreachConfig, run_breach_simulation

OUTPUT_KEYS = ["Qp", "Tp", "B1200", "hb_1200", "max_dBdt", "hb_600"]
PRIMARY_KEYS = OUTPUT_KEYS[:5]

# Exact paper RNG seeds (SI Table S6, Reproducibility note)
SEED_MORRIS = 42
SEED_SOBOL = 101
SEED_QMC = 2025


def compute_run_fingerprint(
    base: dict,
    spec: list[dict],
    dt: float,
    r_morris: int,
    morris_scenarios: list[tuple],
    m_sobol: int,
    m_qmc: int,
) -> str:
    """Hash solver source, case/UQ configs, sampling design, and RNG seeds for safe --resume."""
    solver_sha = hashlib.sha256((ROOT / "model" / "breach_solver.py").read_bytes()).hexdigest()
    payload = {
        "solver_sha256": solver_sha,
        "base": base,
        "spec": spec,
        "dt": float(dt),
        "r_morris": int(r_morris),
        "morris_scenarios": [[str(a), float(b), bool(c)] for a, b, c in morris_scenarios],
        "m_sobol": int(m_sobol),
        "m_qmc": int(m_qmc),
        "seeds": {"morris": SEED_MORRIS, "sobol": SEED_SOBOL, "qmc": SEED_QMC},
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def load_uq_setup() -> tuple[dict, list[dict]]:
    base = json.loads((ROOT / "configs" / "case1_field_3p2m.json").read_text(encoding="utf-8"))["parameters"]
    spec = json.loads((ROOT / "configs" / "uq_parameter_ranges.json").read_text(encoding="utf-8"))["parameters"]
    return base, spec


def map_unit(u: np.ndarray, spec: list[dict], force_linear: bool = False) -> dict[str, float]:
    kw: dict[str, float] = {}
    for j, item in enumerate(spec):
        lo, hi = float(item["low"]), float(item["high"])
        if item["distribution"] == "log-uniform" and not force_linear:
            kw[item["name"]] = float(10.0 ** (np.log10(lo) + u[j] * (np.log10(hi) - np.log10(lo))))
        else:
            kw[item["name"]] = float(lo + u[j] * (hi - lo))
    return kw


def eval_task(task: tuple) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    u_vec, base, spec, bmax_cap, force_linear, dt, want_ts = task
    params = dict(base)
    params.update(map_unit(u_vec, spec, force_linear=force_linear))
    params["dam_length_axial"] = float(bmax_cap)
    params["dt"] = float(dt)
    cfg = BreachConfig(**params)
    res = run_breach_simulation(cfg, save_times=[])
    idx_600 = int(round(600.0 / cfg.dt))
    hb_600 = float(cfg.dam_height - res["z_ctrl"][idx_600])
    y = np.array([
        res["Qp"],
        res["Tp"],
        res["Bfinal"],
        res["hbfinal"],
        res["max_widening_rate"],
        hb_600,
    ], dtype=float)
    if want_ts:
        stride = int(round(10.0 / cfg.dt))
        return y, res["Q"][::stride].copy(), res["B"][::stride].copy()
    return y, None, None


def run_batch(pool: ProcessPoolExecutor, tasks: list[tuple]) -> tuple[np.ndarray, list]:
    n_workers = getattr(pool, "_max_workers", os.cpu_count() or 4)
    chunk = max(1, len(tasks) // (n_workers * 4))
    res = list(pool.map(eval_task, tasks, chunksize=chunk))
    Y = np.array([r[0] for r in res], dtype=float)
    return Y, res


def generate_morris_trajectories(k: int, r: int = 40, p: int = 6, seed: int = SEED_MORRIS) -> tuple[np.ndarray, float]:
    rng = np.random.default_rng(seed)
    delta = p / (2.0 * (p - 1))
    grid = np.linspace(0.0, 1.0, p)
    n_low = p // 2
    trajs = []
    for _ in range(r):
        x0 = grid[rng.integers(0, n_low, size=k)]
        signs = rng.choice([-1.0, 1.0], size=k)
        x_cur = np.where(signs > 0, x0, x0 + delta)
        perm = rng.permutation(k)
        path = [x_cur.copy()]
        for j in perm:
            x_cur = x_cur.copy()
            x_cur[j] = np.clip(x_cur[j] + signs[j] * delta, 0.0, 1.0)
            path.append(x_cur.copy())
        trajs.append(np.array(path))
    return np.array(trajs), delta


def compute_morris_stats(trajs: np.ndarray, Y_flat: np.ndarray, limit_m: float) -> dict:
    r, kp1, k = trajs.shape
    m = Y_flat.shape[1]
    Y = Y_flat.reshape(r, kp1, m)
    ee = np.zeros((r, k, m), dtype=float)
    for i in range(r):
        for step in range(k):
            dx = trajs[i, step + 1] - trajs[i, step]
            j = int(np.argmax(np.abs(dx)))
            ee[i, j, :] = (Y[i, step + 1, :] - Y[i, step, :]) / dx[j]
    mu_star = np.mean(np.abs(ee), axis=0)
    sigma = np.std(ee, axis=0, ddof=1)
    y_sd = np.maximum(np.std(Y_flat, axis=0, ddof=1), 1e-12)
    mu_star_norm = mu_star / y_sd[None, :]
    sigma_norm = sigma / y_sd[None, :]
    mu_star_pct = 100.0 * mu_star / np.maximum(np.sum(mu_star, axis=0, keepdims=True), 1e-12)
    n_at_limit = int(np.sum(Y_flat[:, 2] >= float(limit_m) - 1e-9))
    return {
        "mu_star": mu_star.tolist(),
        "sigma": sigma.tolist(),
        "mu_star_norm": mu_star_norm.tolist(),
        "sigma_norm": sigma_norm.tolist(),
        "mu_star_pct": mu_star_pct.tolist(),
        "y_sd": y_sd.tolist(),
        "n_runs": int(Y_flat.shape[0]),
        "limit_m": float(limit_m),
        "n_at_limit": n_at_limit,
        "max_B1200_m": float(np.max(Y_flat[:, 2])),
    }


def compute_sobol_indices(Y_stack: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute mean-centered Saltelli (2010) S1 and Jansen (1999) ST.

    Y_stack has shape (k + 2, N, m) where [0]=A, [1]=B, [2:]=AB_i.
    """
    A = Y_stack[0]
    B = Y_stack[1]
    AB = Y_stack[2:]
    pool = np.vstack([A, B])
    mu = np.mean(pool, axis=0)
    var = np.maximum(np.var(pool, axis=0, ddof=1), 1e-18)
    S1 = np.mean((B - mu) * (AB - A), axis=1) / var
    ST = 0.5 * np.mean((A - AB) ** 2, axis=1) / var
    return S1, ST


def summarize_qmc_array(Y: np.ndarray) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for j, key in enumerate(OUTPUT_KEYS):
        col = Y[:, j]
        p5, p25, p50, p75, p95 = np.percentile(col, [5, 25, 50, 75, 95])
        out[key] = {
            "mean": float(np.mean(col)),
            "sd": float(np.std(col, ddof=1)),
            "p05": float(p5),
            "p25": float(p25),
            "p50": float(p50),
            "p75": float(p75),
            "p95": float(p95),
            "min": float(np.min(col)),
            "max": float(np.max(col)),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce Table S6A-D and Figure 9a-d datasets.")
    parser.add_argument("--full", action="store_true", help="Full paper design (Morris 4x320, Sobol N=512 [4,608], QMC N=1,024, dt=0.25 s)")
    parser.add_argument("--quick", action="store_true", help="Fast reviewer verification (Morris r=6, Sobol N=32, QMC N=32, dt=0.50 s)")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 4, help="Parallel worker count")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "uq", help="Output directory")
    parser.add_argument("--resume", action="store_true", help="Reuse completed stage checkpoints in out-dir if present")
    args = parser.parse_args()

    t0 = time.perf_counter()
    base, spec = load_uq_setup()
    k = len(spec)
    symbols = [p["symbol"] for p in spec]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.full:
        tag = "full"
        r_morris = 40
        m_sobol = 9    # 2^9 = 512 -> 4,608 runs
        m_qmc = 10     # 2^10 = 1,024 runs
        dt = 0.25
        morris_scenarios = [
            ("mixed_10m", 10.0, False),
            ("linear_10m", 10.0, True),
            ("mixed_8p5m", 8.5, False),
            ("mixed_30m", 30.0, False),
        ]
    else:
        tag = "quick"
        r_morris = 6
        m_sobol = 5    # 2^5 = 32 -> 288 runs
        m_qmc = 5      # 2^5 = 32 runs
        dt = 0.50
        morris_scenarios = [
            ("mixed_10m", 10.0, False),
            ("linear_10m", 10.0, True),
        ]

    n_sobol = 1 << m_sobol
    n_qmc = 1 << m_qmc
    n_workers = max(1, int(args.workers))
    run_fp = compute_run_fingerprint(base, spec, dt, r_morris, morris_scenarios, m_sobol, m_qmc)
    print(f"=== UQ Reproduction Suite ({tag}) | dt={dt} s | workers={n_workers} | fp={run_fp[:12]} ===", flush=True)

    # 0. Baseline run
    base_cfg = BreachConfig(**{**base, "dt": dt})
    base_res = run_breach_simulation(base_cfg, save_times=[])
    stride = int(round(10.0 / dt))
    idx_600 = int(round(600.0 / dt))
    baseline = {
        "Qp": float(base_res["Qp"]),
        "Tp": float(base_res["Tp"]),
        "B1200": float(base_res["Bfinal"]),
        "hb_1200": float(base_res["hbfinal"]),
        "max_dBdt": float(base_res["max_widening_rate"]),
        "hb_600": float(base_cfg.dam_height - base_res["z_ctrl"][idx_600]),
    }
    Q_base_ts = base_res["Q"][::stride].copy()
    B_base_ts = base_res["B"][::stride].copy()
    t_grid = np.arange(0.0, base_cfg.total_time + 1e-9, 10.0)
    print("Baseline:", {k_: round(v_, 4) for k_, v_ in baseline.items()}, flush=True)

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        # 1. Morris screening (Table S6A & S6C) — with fingerprint-checked checkpoint
        t1 = time.perf_counter()
        mor_ckpt = out_dir / f"morris_ckpt_{tag}.json"
        trajs, delta = generate_morris_trajectories(k=k, r=r_morris, p=6, seed=SEED_MORRIS)
        X_flat = trajs.reshape(-1, k)
        mor_loaded = False
        if args.resume and mor_ckpt.exists():
            ckpt_obj = json.loads(mor_ckpt.read_text(encoding="utf-8"))
            if isinstance(ckpt_obj, dict) and ckpt_obj.get("fingerprint") == run_fp and "results" in ckpt_obj:
                morris_results = ckpt_obj["results"]
                mor_loaded = True
                print(f"[1/3] Morris loaded from verified checkpoint {mor_ckpt.name}", flush=True)
            else:
                print(f"[1/3] Morris checkpoint {mor_ckpt.name} fingerprint mismatch; recomputing...", flush=True)
        if not mor_loaded:
            morris_results = {}
            for sc_name, cap_m, force_lin in morris_scenarios:
                tasks = [(u, base, spec, cap_m, force_lin, dt, False) for u in X_flat]
                Y_m, _ = run_batch(pool, tasks)
                morris_results[sc_name] = compute_morris_stats(trajs, Y_m, limit_m=cap_m)
            mor_ckpt.write_text(json.dumps({"fingerprint": run_fp, "results": morris_results}, indent=2), encoding="utf-8")
            print(f"[1/3] Morris ({len(morris_scenarios)}x{len(X_flat)} runs) done in {time.perf_counter() - t1:.1f} s", flush=True)

        # 2. Sobol variance decomposition (Table S6B) — with fingerprint-checked checkpoint
        t2 = time.perf_counter()
        sob_ckpt = out_dir / f"sobol_raw_{tag}.npz"
        U_sob = qmc.Sobol(d=2 * k, scramble=True, seed=SEED_SOBOL).random_base2(m=m_sobol)
        n_sob_tasks = (k + 2) * n_sobol
        sob_loaded = False
        if args.resume and sob_ckpt.exists():
            with np.load(sob_ckpt, allow_pickle=False) as zf:
                stored_fp = str(zf["fingerprint"].item()) if "fingerprint" in zf.files else ""
                if stored_fp == run_fp and zf["Y_sobol"].shape == (k + 2, n_sobol, len(OUTPUT_KEYS)):
                    Y_sob = zf["Y_sobol"]
                    sob_loaded = True
                    print(f"[2/3] Sobol N={n_sobol} loaded from verified checkpoint {sob_ckpt.name}", flush=True)
                else:
                    print(f"[2/3] Sobol checkpoint {sob_ckpt.name} fingerprint mismatch; recomputing...", flush=True)
        if not sob_loaded:
            A, B = U_sob[:, :k], U_sob[:, k:]
            sob_tasks = [(u, base, spec, 10.0, False, dt, False) for u in A]
            sob_tasks += [(u, base, spec, 10.0, False, dt, False) for u in B]
            for i in range(k):
                ABi = A.copy()
                ABi[:, i] = B[:, i]
                sob_tasks.extend((u, base, spec, 10.0, False, dt, False) for u in ABi)
            Y_sob_flat, _ = run_batch(pool, sob_tasks)
            Y_sob = Y_sob_flat.reshape(k + 2, n_sobol, len(OUTPUT_KEYS))
            S1_tmp, ST_tmp = compute_sobol_indices(Y_sob)
            S1h_tmp, STh_tmp = compute_sobol_indices(Y_sob[:, : (n_sobol // 2), :])
            np.savez_compressed(
                sob_ckpt,
                fingerprint=np.array(run_fp),
                U_sobol=U_sob,
                Y_sobol=Y_sob,
                S1=S1_tmp,
                ST=ST_tmp,
                S1_half=S1h_tmp,
                ST_half=STh_tmp,
            )
            print(f"[2/3] Sobol N={n_sobol} ({n_sob_tasks} runs) done in {time.perf_counter() - t2:.1f} s", flush=True)

        S1, ST = compute_sobol_indices(Y_sob)
        n_half = n_sobol // 2
        S1_half, ST_half = compute_sobol_indices(Y_sob[:, :n_half, :])
        dS1_prim = np.abs(S1[:, :5] - S1_half[:, :5])
        dST_prim = np.abs(ST[:, :5] - ST_half[:, :5])
        i1, j1 = np.unravel_index(int(np.argmax(dS1_prim)), dS1_prim.shape)
        i2, j2 = np.unravel_index(int(np.argmax(dST_prim)), dST_prim.shape)
        top2_preserved = bool(np.all(np.argsort(-ST[:, :5], axis=0)[:2] == np.argsort(-ST_half[:, :5], axis=0)[:2]))
        sobol_conv = {
            "N_full": n_sobol,
            "N_half": n_half,
            "total_runs": n_sob_tasks,
            "top2_ST_ranks_preserved_5_primary": top2_preserved,
            "max_abs_dS1_5_primary": float(dS1_prim[i1, j1]),
            "max_abs_dS1_location": [symbols[i1], PRIMARY_KEYS[j1]],
            "max_abs_dST_5_primary": float(dST_prim[i2, j2]),
            "max_abs_dST_location": [symbols[i2], PRIMARY_KEYS[j2]],
        }

        # 3. QMC uncertainty propagation + full time series (Table S6D & Figure 9c,d)
        t3 = time.perf_counter()
        U_qmc = qmc.Sobol(d=k, scramble=True, seed=SEED_QMC).random_base2(m=m_qmc)
        qmc_tasks = [(u, base, spec, 10.0, False, dt, True) for u in U_qmc]
        Y_qmc, qmc_res = run_batch(pool, qmc_tasks)
        Q_ts = np.array([r[1] for r in qmc_res], dtype=float)
        B_ts = np.array([r[2] for r in qmc_res], dtype=float)
        print(f"[3/3] QMC N={n_qmc} done in {time.perf_counter() - t3:.1f} s", flush=True)

    qmc_full = summarize_qmc_array(Y_qmc)
    qmc_half = summarize_qmc_array(Y_qmc[: n_qmc // 2])

    # Exact QMC diagnostics (SI Table S6D & Section 3.3.2)
    rising_end = (Y_qmc[:, 1] >= base_cfg.total_time - 1e-6) & (Q_ts[:, -1] > Q_ts[:, -2])
    tp_cond = Y_qmc[~rising_end, 1]
    idx_900 = int(round(900.0 / 10.0))
    idx_1200 = int(round(1200.0 / 10.0))
    wider_and_lower = (B_ts[:, idx_1200] > B_ts[:, idx_900]) & (Q_ts[:, idx_1200] < Q_ts[:, idx_900])

    Q_q = np.percentile(Q_ts, [5, 25, 50, 75, 95], axis=0)
    B_q = np.percentile(B_ts, [5, 25, 50, 75, 95], axis=0)
    t_max_q_spread = float(t_grid[int(np.argmax(Q_q[4] - Q_q[0]))])
    t_max_b_spread = float(t_grid[int(np.argmax(B_q[4] - B_q[0]))])

    qmc_diag = {
        "N_full": n_qmc,
        "N_half": n_qmc // 2,
        "n_rising_at_1200s": int(np.sum(rising_end)),
        "conditional_Tp_p05_s": float(np.percentile(tp_cond, 5)) if len(tp_cond) else None,
        "conditional_Tp_median_s": float(np.percentile(tp_cond, 50)) if len(tp_cond) else None,
        "conditional_Tp_p95_s": float(np.percentile(tp_cond, 95)) if len(tp_cond) else None,
        "n_B1200_at_10m": int(np.sum(Y_qmc[:, 2] >= 10.0 - 1e-9)),
        "max_B1200_m": float(np.max(Y_qmc[:, 2])),
        "n_crest_within_0p01m_floor": int(np.sum(Y_qmc[:, 3] >= base_cfg.dam_height - 0.01)),
        "pct_crest_within_0p01m_floor": float(100.0 * np.mean(Y_qmc[:, 3] >= base_cfg.dam_height - 0.01)),
        "t_max_Q_p05_p95_spread_s": t_max_q_spread,
        "t_max_B_p05_p95_spread_s": t_max_b_spread,
        "n_wider_and_lower_900_to_1200s": int(np.sum(wider_and_lower)),
        "pct_wider_and_lower_900_to_1200s": float(100.0 * np.mean(wider_and_lower)),
    }

    # Write clean CSV tables matching Table S6A-D
    m_base = morris_results["mixed_10m"]
    rows_a = []
    for i, sym in enumerate(symbols):
        row = {"parameter": sym}
        for j, key in enumerate(PRIMARY_KEYS):
            row[f"{key}_mu_star_over_SD"] = round(m_base["mu_star_norm"][i][j], 6)
            row[f"{key}_sigma_over_SD"] = round(m_base["sigma_norm"][i][j], 6)
            row[f"{key}_share_pct"] = round(m_base["mu_star_pct"][i][j], 4)
        rows_a.append(row)
    pd.DataFrame(rows_a).to_csv(out_dir / f"table_s6a_morris_{tag}.csv", index=False)

    rows_b = []
    for i, sym in enumerate(symbols):
        row = {"parameter": sym}
        for j, key in enumerate(OUTPUT_KEYS):
            row[f"{key}_S1"] = round(float(S1[i, j]), 6)
            row[f"{key}_ST"] = round(float(ST[i, j]), 6)
            row[f"{key}_S1_half"] = round(float(S1_half[i, j]), 6)
            row[f"{key}_ST_half"] = round(float(ST_half[i, j]), 6)
        rows_b.append(row)
    pd.DataFrame(rows_b).to_csv(out_dir / f"table_s6b_sobol_{tag}.csv", index=False)

    rows_c = []
    for i, sym in enumerate(symbols):
        row = {"parameter": sym}
        for sc_name, _, _ in morris_scenarios:
            row[f"{sc_name}_B1200_share_pct"] = round(morris_results[sc_name]["mu_star_pct"][i][2], 4)
        rows_c.append(row)
    limit_row = {"parameter": "At_limit_count"}
    for sc_name, _, _ in morris_scenarios:
        mr = morris_results[sc_name]
        limit_row[f"{sc_name}_B1200_share_pct"] = f"{mr['n_at_limit']}/{mr['n_runs']}"
    rows_c.append(limit_row)
    pd.DataFrame(rows_c).to_csv(out_dir / f"table_s6c_scale_width_{tag}.csv", index=False)

    rows_d = []
    for key in PRIMARY_KEYS:
        f_s = qmc_full[key]
        h_s = qmc_half[key]
        rows_d.append({
            "output": key,
            "baseline": round(baseline[key], 6),
            "P5": round(f_s["p05"], 6),
            "median": round(f_s["p50"], 6),
            "P95": round(f_s["p95"], 6),
            "P5_half": round(h_s["p05"], 6),
            "P95_half": round(h_s["p95"], 6),
        })
    pd.DataFrame(rows_d).to_csv(out_dir / f"table_s6d_qmc_{tag}.csv", index=False)

    df_ts_q = pd.DataFrame({
        "time_s": t_grid,
        "Q_base_m3_s": Q_base_ts,
        "Q_p05_m3_s": Q_q[0],
        "Q_p25_m3_s": Q_q[1],
        "Q_p50_m3_s": Q_q[2],
        "Q_p75_m3_s": Q_q[3],
        "Q_p95_m3_s": Q_q[4],
        "B_base_m": B_base_ts,
        "B_p05_m": B_q[0],
        "B_p25_m": B_q[1],
        "B_p50_m": B_q[2],
        "B_p75_m": B_q[3],
        "B_p95_m": B_q[4],
    })
    df_ts_q.to_csv(out_dir / f"qmc_timeseries_quantiles_{tag}.csv", index=False)

    np.savez_compressed(
        out_dir / f"qmc_timeseries_all_{tag}.npz",
        t_grid=t_grid,
        U_qmc=U_qmc,
        Y_qmc=Y_qmc,
        Q_ts=Q_ts,
        B_ts=B_ts,
        Q_base=Q_base_ts,
        B_base=B_base_ts,
    )
    np.savez_compressed(
        out_dir / f"sobol_raw_{tag}.npz",
        fingerprint=np.array(run_fp),
        U_sobol=U_sob,
        Y_sobol=Y_sob,
        S1=S1,
        ST=ST,
        S1_half=S1_half,
        ST_half=ST_half,
    )

    summary = {
        "mode": tag,
        "fingerprint": run_fp,
        "dt_s": dt,
        "seeds": {"morris": SEED_MORRIS, "sobol": SEED_SOBOL, "qmc": SEED_QMC},
        "parameters": symbols,
        "outputs": OUTPUT_KEYS,
        "baseline": baseline,
        "morris": morris_results,
        "sobol": {
            "S1": S1.tolist(),
            "ST": ST.tolist(),
            "S1_half": S1_half.tolist(),
            "ST_half": ST_half.tolist(),
            "convergence": sobol_conv,
        },
        "qmc_full": qmc_full,
        "qmc_half": qmc_half,
        "qmc_diagnostics": qmc_diag,
    }
    (out_dir / f"uq_summary_{tag}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nCompleted {tag} UQ suite in {time.perf_counter() - t0:.1f} s. Outputs in {out_dir}")
    print("Sobol convergence:", json.dumps(sobol_conv))
    print("QMC diagnostics:  ", json.dumps(qmc_diag))


if __name__ == "__main__":
    main()
