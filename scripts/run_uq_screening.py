"""Reproducible Morris sensitivity screening and QMC uncertainty propagation.

Usage:
  python scripts/run_uq_screening.py --quick   # Fast reviewer verification (~10-20 s)
  python scripts/run_uq_screening.py --full    # Full paper Morris (r=40) & QMC (N=1024)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import qmc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model.breach_solver import BreachConfig, run_breach_simulation


def load_uq_setup() -> tuple[dict, list[dict]]:
    base = json.loads((ROOT / "configs" / "case1_field_3p2m.json").read_text(encoding="utf-8"))["parameters"]
    spec = json.loads((ROOT / "configs" / "uq_parameter_ranges.json").read_text(encoding="utf-8"))["parameters"]
    return base, spec


def map_unit(u: np.ndarray, spec: list[dict]) -> dict[str, float]:
    kw: dict[str, float] = {}
    for j, item in enumerate(spec):
        lo, hi = float(item["low"]), float(item["high"])
        if item["distribution"] == "log-uniform":
            kw[item["name"]] = float(10.0 ** (np.log10(lo) + u[j] * (np.log10(hi) - np.log10(lo))))
        else:
            kw[item["name"]] = float(lo + u[j] * (hi - lo))
    return kw


def eval_point(u: np.ndarray, base: dict, spec: list[dict], dt: float) -> np.ndarray:
    params = dict(base)
    params.update(map_unit(u, spec))
    params["dt"] = dt
    res = run_breach_simulation(BreachConfig(**params), save_times=[])
    return np.array([res["Qp"], res["Tp"], res["Bfinal"], res["hbfinal"], res["max_widening_rate"]], dtype=float)


def run_morris(base: dict, spec: list[dict], r: int, p: int, dt: float, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    k = len(spec)
    delta = p / (2.0 * (p - 1))
    grid = np.linspace(0.0, 1.0, p)
    n_low = p // 2
    ee = np.zeros((r, k, 5))

    for i in range(r):
        x0 = grid[rng.integers(0, n_low, size=k)]
        signs = rng.choice([-1.0, 1.0], size=k)
        x_cur = np.where(signs > 0, x0, x0 + delta)
        y_prev = eval_point(x_cur, base, spec, dt)
        for j in rng.permutation(k):
            x_next = x_cur.copy()
            x_next[j] = np.clip(x_next[j] + signs[j] * delta, 0.0, 1.0)
            y_next = eval_point(x_next, base, spec, dt)
            ee[i, j, :] = (y_next - y_prev) / (x_next[j] - x_cur[j])
            x_cur, y_prev = x_next, y_next

    mu_star = np.mean(np.abs(ee), axis=0)
    sigma = np.std(ee, axis=0, ddof=1)
    rows = []
    for j, item in enumerate(spec):
        rows.append({
            "parameter": item["symbol"],
            "mu_star_Qp": round(float(mu_star[j, 0]), 3),
            "sigma_Qp": round(float(sigma[j, 0]), 3),
            "mu_star_Tp": round(float(mu_star[j, 1]), 2),
            "mu_star_Bfinal": round(float(mu_star[j, 2]), 3),
        })
    return pd.DataFrame(rows).sort_values("mu_star_Qp", ascending=False).reset_index(drop=True)


def run_qmc(base: dict, spec: list[dict], n_samples: int, dt: float, seed: int = 42) -> pd.DataFrame:
    sampler = qmc.Sobol(d=len(spec), scramble=True, seed=seed)
    U = sampler.random(n_samples)
    Y = np.array([eval_point(u, base, spec, dt) for u in U])
    cols = ["Qp_m3_s", "Tp_s", "B_final_m", "hb_final_m", "max_dBdt_m_s"]
    summary = []
    for j, col in enumerate(cols):
        p5, p50, p95 = np.percentile(Y[:, j], [5, 50, 95])
        summary.append({"output": col, "P5": round(float(p5), 3), "P50": round(float(p50), 3), "P95": round(float(p95), 3)})
    return pd.DataFrame(summary)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="Run full paper sample size (Morris r=40, QMC N=1024, dt=0.25 s)")
    parser.add_argument("--quick", action="store_true", help="Run fast reviewer check (Morris r=6, QMC N=32, dt=0.5 s)")
    args = parser.parse_args()

    t0 = time.perf_counter()
    base, spec = load_uq_setup()
    out_dir = ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.full:
        r_morris, n_qmc, dt = 40, 1024, 0.25
        tag = "full"
    else:
        r_morris, n_qmc, dt = 6, 32, 0.50
        tag = "quick"

    print(f"Running Morris screening ({tag}: r={r_morris}, dt={dt} s)...")
    df_morris = run_morris(base, spec, r=r_morris, p=6, dt=dt)
    df_morris.to_csv(out_dir / f"morris_summary_{tag}.csv", index=False)
    print(df_morris.to_string(index=False))

    print(f"\nRunning QMC uncertainty propagation ({tag}: N={n_qmc}, dt={dt} s)...")
    df_qmc = run_qmc(base, spec, n_samples=n_qmc, dt=dt)
    df_qmc.to_csv(out_dir / f"qmc_summary_{tag}.csv", index=False)
    print(df_qmc.to_string(index=False))
    print(f"\nDone in {time.perf_counter() - t0:.2f} s.")


if __name__ == "__main__":
    main()
