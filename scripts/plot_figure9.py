"""Reproduce manuscript Figure 9a-d directly from public repository inputs.

Reads exclusively from files inside this repository:
  - outputs/uq/uq_summary_{mode}.json
  - outputs/uq/qmc_timeseries_all_{mode}.npz
  - data/field_3p2m_observed_timeseries.csv

Matches the manuscript Figure 9 layout, parameter order (c_sat, k_col, K_d, C_h,
K_lat, n, tau_c), proportional bubble-area scaling (218 * mu*/SD), warm sigma/SD
colormap, Sobol palette, and field observations (water-balance discharge, smoothed
discharge estimate, and UAV image-derived breach width).

Usage:
  python scripts/plot_figure9.py --mode full   # Reproduces paper Figure 9a-d
  python scripts/plot_figure9.py --mode quick  # Runtime verification preview only
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

# Manuscript palette & parameter display order (c_sat, k_col, K_d, C_h, K_lat, n, tau_c)
C_RED = "#9D2B26"
C_TEAL = "#1F7289"
C_MINT = "#8DCECA"
C_INDIGO = "#2E3879"
C_CHAR = "#262A30"
C_GRID = "#ECEFF2"

P_ORD = [4, 3, 0, 1, 2, 6, 5]
P_MATH = [
    r"$c_{\mathrm{sat}}$",
    r"$k_{\mathrm{col}}$",
    r"$K_{\mathrm{d}}$",
    r"$C_{\mathrm{h}}$",
    r"$K_{\mathrm{lat}}$",
    r"$n$",
    r"$\tau_{\mathrm{c}}$",
]
SOBOL_COLS = [C_RED, "#C79129", C_TEAL, "#58AE9D", C_INDIGO, "#79717F", "#AB749D"]
CMAP_SIG = LinearSegmentedColormap.from_list("warm", ["#F5F2EA", "#E5CE8A", "#C76B45", C_RED])
OUT_LABELS = [
    r"$Q_{\mathrm{p}}$",
    r"$T_{\mathrm{p}}$",
    r"$B_{1200}$",
    r"$h_{\mathrm{b},1200}$",
    r"$\max\,\frac{\mathrm{d}B}{\mathrm{d}t}$",
]
O_IDX = list(range(5))


def plot_figure9(uq_dir: Path, mode: str) -> Path:
    summary = json.loads((uq_dir / f"uq_summary_{mode}.json").read_text(encoding="utf-8"))
    ts = np.load(uq_dir / f"qmc_timeseries_all_{mode}.npz")
    t_grid = ts["t_grid"]
    Q_ts = ts["Q_ts"]
    B_ts = ts["B_ts"]
    Q_base = ts["Q_base"]
    B_base = ts["B_base"]
    Y_qmc = ts["Y_qmc"]

    obs = pd.read_csv(ROOT / "data" / "field_3p2m_observed_timeseries.csv")
    t_obs = obs["effective_time_s"].to_numpy(dtype=float)
    q_obs = obs["Q_balance_m3_s"].to_numpy(dtype=float)
    q_sm = obs["Q_smoothed_m3_s"].to_numpy(dtype=float)
    w_valid = obs.dropna(subset=["image_width_m"])
    tb_obs = w_valid["effective_time_s"].to_numpy(dtype=float)
    b_obs = w_valid["image_width_m"].to_numpy(dtype=float)

    n_qmc = int(Y_qmc.shape[0])
    Q_pct, T_pct, B_pct = np.percentile(Y_qmc[:, :3], [5, 50, 95], axis=0).T

    mor = summary["morris"]["mixed_10m"]
    mu_n = np.array(mor["mu_star_norm"], dtype=float)[np.ix_(P_ORD, O_IDX)]
    sig_n = np.array(mor["sigma_norm"], dtype=float)[np.ix_(P_ORD, O_IDX)]
    pct = np.array(mor["mu_star_pct"], dtype=float)[np.ix_(P_ORD, O_IDX)]

    S1_all = np.array(summary["sobol"]["S1"], dtype=float)[:, :5]
    ST_all = np.array(summary["sobol"]["ST"], dtype=float)[:, :5]

    plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
    plt.rcParams.update({
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "mathtext.cal": "Arial",
        "mathtext.sf": "Arial",
        "mathtext.tt": "Arial",
        "axes.edgecolor": "#2A2A2A",
        "axes.linewidth": 0.85,
        "xtick.color": "#222222",
        "ytick.color": "#222222",
        "text.color": "#1E1E1E",
    })

    fig = plt.figure(figsize=(10.5, 7.45), facecolor="white")
    top_margin = 0.905 if mode == "quick" else 0.930
    gs = fig.add_gridspec(
        2, 2,
        left=0.079, right=0.972, top=top_margin, bottom=0.086,
        wspace=0.355, hspace=0.49,
        height_ratios=[1.05, 0.96],
    )
    if mode == "quick":
        fig.suptitle(
            f"Quick runtime-verification preview (N={n_qmc}, dt={summary['dt_s']} s) — not for paper quantitative comparison; run --full for Figure 9",
            fontsize=9.2, fontweight="bold", color=C_RED, y=0.985,
        )

    # ==================================================================
    # Panel a: Morris bubble matrix (area = 218 * mu*/SD, color = sigma/SD)
    # ==================================================================
    ax_a = fig.add_subplot(gs[0, 0])
    vmax_sig = max(2.0, float(np.ceil(np.max(sig_n) * 2.0) / 2.0))
    for yi in range(len(P_ORD)):
        ax_a.axhline(yi, color="#F0F2F5", lw=0.7, zorder=0)
    for xi in range(len(O_IDX)):
        ax_a.axvline(xi, color="#F0F2F5", lw=0.7, zorder=0)

    xs, ys, sizes, cols = [], [], [], []
    for yi in range(len(P_ORD)):
        for xi in range(len(O_IDX)):
            xs.append(xi)
            ys.append(yi)
            sizes.append(218.0 * mu_n[yi, xi])
            cols.append(sig_n[yi, xi])

    sc = ax_a.scatter(
        xs, ys, s=sizes, c=cols, cmap=CMAP_SIG, vmin=0.0, vmax=vmax_sig,
        edgecolors="#3B3B3B", linewidths=0.65, zorder=3,
    )
    for yi in range(len(P_ORD)):
        for xi in range(len(O_IDX)):
            if pct[yi, xi] >= 18.0:
                tc = "white" if sig_n[yi, xi] > 1.55 else "#1E1E1E"
                ax_a.text(
                    xi, yi, f"{pct[yi, xi]:.0f}%",
                    ha="center", va="center", fontsize=6.9, fontweight="bold", color=tc, zorder=4,
                )

    ax_a.set_xticks(range(len(O_IDX)))
    ax_a.set_xticklabels(OUT_LABELS, fontsize=10.8)
    ax_a.set_yticks(range(len(P_ORD)))
    ax_a.set_yticklabels(P_MATH, fontsize=11.2)
    ax_a.invert_yaxis()
    ax_a.set_xlim(-0.55, len(O_IDX) - 0.45)
    ax_a.set_ylim(len(P_ORD) - 0.45, -0.58)
    ax_a.tick_params(axis="both", length=0, pad=5)
    for sp in ("top", "right"):
        ax_a.spines[sp].set_visible(False)
    ax_a.set_title("Morris screening", loc="left", fontsize=11.6, fontweight="bold", pad=10)
    ax_a.text(-0.12, 1.038, "a", transform=ax_a.transAxes, fontsize=13, fontweight="bold", va="bottom", ha="right")

    cax = ax_a.inset_axes([1.02, 0.24, 0.032, 0.72])
    cb = fig.colorbar(sc, cax=cax)
    cb.ax.tick_params(labelsize=7.5, length=2.5, width=0.7)
    cb.outline.set_linewidth(0.6)
    cb.set_label(r"$\sigma$ / SD", fontweight="bold", fontsize=9.6, labelpad=3)
    ax_a.text(1.0, 1.047, r"Bubble area  $\mu$* / SD", transform=ax_a.transAxes, fontsize=9.6, color="#444444", va="bottom", ha="right")

    # ==================================================================
    # Panel b: Sobol S1 ticks and ST bars
    # ==================================================================
    ax_b = fig.add_subplot(gs[0, 1])
    xx = np.arange(5)
    for i, idx in enumerate(P_ORD):
        pos = xx + (i - 3) * 0.123
        first = S1_all[idx, :5]
        total = ST_all[idx, :5]
        ax_b.bar(pos, total, width=0.097, facecolor=SOBOL_COLS[i], edgecolor=SOBOL_COLS[i], linewidth=0.35, zorder=2)
        ax_b.hlines(first, pos - 0.054, pos + 0.054, lw=2.2, color="white", zorder=3)
        ax_b.hlines(first, pos - 0.058, pos + 0.058, lw=1.05, color="#17191C", zorder=4)

    ax_b.set_xticks(xx)
    ax_b.set_xticklabels(OUT_LABELS, fontsize=10.8)
    ax_b.set_xlim(-0.53, 4.53)
    if mode == "full":
        ax_b.set_ylim(-0.06, 1.02)
        ax_b.set_yticks(np.arange(0.0, 1.0, 0.2))
    else:
        # Prevent clipping in small-sample quick mode while leaving room for top legend
        y_lo = min(-0.06, float(np.min(np.minimum(S1_all, ST_all))) - 0.08)
        y_hi = max(1.02, float(np.max(np.maximum(S1_all, ST_all))) * 1.18)
        ax_b.set_ylim(y_lo, y_hi)

    ax_b.axhline(0.0, lw=0.65, color="#888888", zorder=1)
    ax_b.tick_params(axis="x", length=0, pad=5)
    ax_b.tick_params(axis="y", labelsize=9)
    ax_b.set_axisbelow(True)
    ax_b.grid(axis="y", lw=0.6, color=C_GRID)
    ax_b.set_ylabel("Sobol index", fontsize=10.8, fontweight="bold")
    for sp in ("right", "top"):
        ax_b.spines[sp].set_visible(False)
    ax_b.set_title("Sobol sensitivity indices", loc="left", fontsize=11.6, fontweight="bold", pad=10)
    ax_b.text(-0.12, 1.038, "b", transform=ax_b.transAxes, fontsize=13, fontweight="bold", va="bottom", ha="right")
    ax_b.legend(
        handles=[Patch(color=c, label=l) for c, l in zip(SOBOL_COLS, P_MATH)],
        loc="upper center", bbox_to_anchor=(0.5, 1.014), ncol=7, frameon=False,
        fontsize=9.1, handlelength=0.72, handletextpad=0.26, columnspacing=0.68,
    )
    ax_b.text(1.0, 1.047, r"Bar $S_{\mathrm{T}}$    Tick $S_1$", transform=ax_b.transAxes, ha="right", va="bottom", fontsize=9.1)

    # ==================================================================
    # Panel c: QMC discharge envelopes + field observations
    # ==================================================================
    ax_c = fig.add_subplot(gs[1, 0])
    q05, q25, q50, q75, q95 = np.percentile(Q_ts, [5, 25, 50, 75, 95], axis=0)
    ax_c.yaxis.grid(True, color=C_GRID, linewidth=0.6, zorder=0)
    ax_c.set_axisbelow(True)
    ax_c.fill_between(t_grid, q05, q95, color=C_MINT, alpha=0.30, lw=0, label="5th–95th pct.", zorder=1)
    ax_c.fill_between(t_grid, q25, q75, color=C_MINT, alpha=0.58, lw=0, label="25th–75th pct.", zorder=2)
    ax_c.plot(t_grid, q50, color=C_TEAL, lw=2.0, label="QMC median", zorder=4)
    ax_c.plot(t_grid, Q_base, color=C_CHAR, lw=1.15, ls="--", label="Baseline", zorder=5)
    ax_c.scatter(
        t_obs, q_obs, s=14, clip_on=False, facecolors="white", edgecolors="#7A8692",
        linewidths=0.7, alpha=0.85, label="Water balance", zorder=3,
    )
    ax_c.plot(t_obs, q_sm, color=C_RED, lw=1.65, ls=(0, (5, 2.2)), label="Smoothed estimate", zorder=6)

    ax_c.set_xlim(0, 1200)
    ax_c.set_ylim(0, 20)
    ax_c.set_xticks([0, 200, 400, 600, 800, 1000, 1200])
    ax_c.set_yticks([0, 5, 10, 15, 20])
    ax_c.set_xlabel(r"Time, $t$ (s)", fontsize=10.8, fontweight="bold")
    ax_c.set_ylabel(r"Discharge, $Q$ (m³/s)", fontsize=10.8, fontweight="bold")
    ax_c.tick_params(labelsize=9, length=3.0, width=0.8)
    for sp in ("top", "right"):
        ax_c.spines[sp].set_visible(False)
    ax_c.set_title("Discharge", loc="left", fontsize=11.6, fontweight="bold", pad=23)
    ax_c.text(-0.12, 1.112, "c", transform=ax_c.transAxes, fontsize=13, fontweight="bold", va="bottom", ha="right")
    ax_c.legend(loc="upper left", ncol=2, frameon=False, fontsize=8, handlelength=1.6, handletextpad=0.4, columnspacing=0.8)
    q_note = (
        r"$Q_{\mathrm{p}}$  " + f"{Q_pct[1]:.2f} [{Q_pct[0]:.2f}–{Q_pct[2]:.2f}] m³/s     "
        + r"$T_{\mathrm{p}}$  " + f"{T_pct[1]:.0f} [{T_pct[0]:.0f}–{T_pct[2]:,.0f}] s"
    )
    ax_c.text(0.0, 1.018, q_note, transform=ax_c.transAxes, fontsize=8.5, color="#354354", va="bottom", ha="left")

    # ==================================================================
    # Panel d: QMC breach-width envelopes + measured widths + 10 m wall line
    # ==================================================================
    ax_d = fig.add_subplot(gs[1, 1])
    b05, b25, b50, b75, b95 = np.percentile(B_ts, [5, 25, 50, 75, 95], axis=0)
    ax_d.yaxis.grid(True, color=C_GRID, linewidth=0.6, zorder=0)
    ax_d.set_axisbelow(True)
    ax_d.fill_between(t_grid, b05, b95, color=C_MINT, alpha=0.30, lw=0, label="5th–95th pct.", zorder=1)
    ax_d.fill_between(t_grid, b25, b75, color=C_MINT, alpha=0.58, lw=0, label="25th–75th pct.", zorder=2)
    ax_d.plot(t_grid, b50, color=C_TEAL, lw=2.0, label="QMC median", zorder=4)
    ax_d.plot(t_grid, B_base, color=C_CHAR, lw=1.15, ls="--", label="Baseline", zorder=5)
    ax_d.scatter(
        tb_obs, b_obs, s=24, clip_on=False, marker="s", color=C_RED,
        edgecolors="white", linewidths=0.55, label="Measured width", zorder=6,
    )
    ax_d.axhline(10.0, color="#6B7682", lw=1.0, ls=(0, (4, 3)), zorder=2)
    ax_d.text(1185, 10.22, "Wing-wall spacing  10 m", ha="right", va="bottom", fontsize=8.4, color="#4E5863")

    ax_d.set_xlim(0, 1200)
    ax_d.set_ylim(0, 11.4)
    ax_d.set_xticks([0, 200, 400, 600, 800, 1000, 1200])
    ax_d.set_yticks([0, 2, 4, 6, 8, 10])
    ax_d.set_xlabel(r"Time, $t$ (s)", fontsize=10.8, fontweight="bold")
    ax_d.set_ylabel(r"Breach width, $B$ (m)", fontsize=10.8, fontweight="bold")
    ax_d.tick_params(labelsize=9, length=3.0, width=0.8)
    for sp in ("top", "right"):
        ax_d.spines[sp].set_visible(False)
    ax_d.set_title("Breach width", loc="left", fontsize=11.6, fontweight="bold", pad=23)
    ax_d.text(-0.12, 1.112, "d", transform=ax_d.transAxes, fontsize=13, fontweight="bold", va="bottom", ha="right")
    ax_d.legend(
        loc="upper left", bbox_to_anchor=(0.005, 0.855), ncol=2, frameon=False,
        fontsize=8, handlelength=1.6, handletextpad=0.4, columnspacing=0.8,
    )
    b_note = r"$B_{1200}$  " + f"{B_pct[1]:.2f} [{B_pct[0]:.2f}–{B_pct[2]:.2f}] m"
    ax_d.text(0.0, 1.018, b_note, transform=ax_d.transAxes, fontsize=8.5, color="#354354", va="bottom", ha="left")

    for ax in (ax_c, ax_d):
        ax.text(1.0, 1.122, f"QMC  $N$ = {n_qmc:,}", ha="right", va="bottom", transform=ax.transAxes, fontsize=9)

    out_png = uq_dir / f"figure9_reproduction_{mode}.png"
    fig.savefig(out_png, dpi=180)
    if mode == "full":
        fig.savefig(uq_dir / "figure9_reproduction_full.pdf")
    plt.close(fig)
    print(f"Saved Figure 9 reproduction to {out_png}")
    return out_png


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Figure 9a-d from UQ reproduction outputs.")
    parser.add_argument("--mode", choices=["quick", "full"], default="full")
    parser.add_argument("--uq-dir", type=Path, default=ROOT / "outputs" / "uq")
    args = parser.parse_args()
    plot_figure9(args.uq_dir, args.mode)


if __name__ == "__main__":
    main()
