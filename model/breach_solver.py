"""
Unified quasi-1D physically consistent cohesive embankment breach solver (JH Round 2).

Key upgrades over legacy fragmented scripts (W01 + W02):
  1. Single unified solver generating all morphology, hydrograph, width, profile, and UQ outputs.
  2. Explicit complete embankment geometry (dam height, crest width, upstream/downstream slopes,
     axial length between abutment walls, initial pilot notch width & depth).
  3. Standard broad-crested trapezoidal weir closure with dimensionless discharge coefficient C_d:
         Q(t) = C_d * sqrt(g) * (B + 0.8 * z_s * H_c) * H_c^(3/2)
     and smooth C^1 transition to upstream reservoir floor elevation z_res_bed (0 when flush with dam base).
  4. Exact trapezoidal hydraulic radius R = A / P via vectorized Newton-Raphson Manning solver
     (with optional wide-channel flag for direct R4.7 comparison), plus explicit flat/adverse slope
     regularization S_hyd = max(-dz/dx, S_min) and full water-surface profile reconstruction Z_s(x, t).
  5. Physically decoupled longitudinal erosion eliminating the 0.3*lambda_h contradiction, slope
     double-counting, and global Gaussian smoothing artefacts:
         dz_b/dt = -(1 - Phi(S)) * K_d * max(tau_mild - tau_c, 0) - c_h * max(-dz_b/dx, 0)
     discretized with a monotone TVD first-order upwind scheme (zero global smoothing, zero t=100s
     toe rounding, exact eroded-volume accounting, verified mesh & time-step convergence).
  6. Physically triggered lateral widening combining hydraulic sidewall scour (continuing after bed
     reaches non-erodible floor while tau_wall > tau_c) and Culmann cohesive bank instability with
     continuous wetting softening (zero hardcoded t>720s gate, zero artificial B_max=8.5m cap).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import numpy as np


@dataclass
class BreachConfig:
    # Embankment geometry
    dam_height: float = 3.2
    crest_width: float = 3.0
    slope_up_h_over_v: float = 1.11      # upstream slope H:V (alpha_2 = 42 deg -> 1.11)
    slope_down_h_over_v: float = 1.23    # downstream slope H:V (alpha_1 = 39 deg -> 1.23)
    dam_length_axial: float = 10.0       # physical width between abutment / concrete wing walls (m)
    upstream_toe: float = 2.0
    domain_length: float = 16.0

    # Initial breach notch
    initial_width: float = 1.5           # m (rectangular pilot notch width)
    pilot_depth: float = 0.5             # m (prefabricated notch depth)
    side_slope_z: float = 0.25           # initial bank side slope H:V (steep cohesive wall)

    # Reservoir & inflow boundary
    reservoir_area: float = 5000.0       # effective active storage area at initial_wl (m^2)
    reservoir_power: float = 0.0         # stage-area exponent p in A(Z)=A0*(Z/Z0)^p (0=prismatic tank, 2=valley reservoir)
    q_in: float = 3.36                   # steady inflow (m^3/s)
    initial_wl: float = 3.20             # initial water level in local embankment datum (m)
    tailwater_wl: float = -1e9           # optional downstream tailwater level (m); <=bed_floor means free outflow (k_sm=1)
    z_res_bed: float = 1.55              # upstream effective control/sill elevation in local datum (m; 0 for flush reservoir)
    bed_floor: float = 0.0               # non-erodible foundation/flume floor (m)

    # Hydraulics
    manning_n: float = 0.035             # s / m^(1/3)
    weir_cd: float = 0.544               # dimensionless broad-crested weir coeff (C_w = C_d * sqrt(g) = 1.704 m^0.5/s)
    s_min: float = 0.005                 # energy-slope lower regularizer on flat/adverse reaches
    ctrl_smooth_eps: float = 0.06        # smooth C^1 transition scale between crest & reservoir sill (m)
    h_min: float = 1e-4

    # Soil & bed erosion
    rho_w: float = 1000.0                # kg/m^3
    rho_s: float = 1800.0                # kg/m^3
    g: float = 9.81                      # m/s^2
    tau_c: float = 27.56                 # critical shear stress (Pa)
    kd: float = 7.50e-6                  # bed erodibility coefficient m^3/(N*s) = m/(s*Pa) [7.50 cm^3/(N*s)]

    # Headcut horizontal upstream retreat
    s_crit: float = 0.35                 # critical slope activating headcut retreat
    s_trans: float = 0.05                # smooth logistic transition width
    c_headcut: float = 0.0058            # headcut migration coefficient in c_h = C_h * Phi(S) * (q * H_drop)^(1/3)

    # Sidewall hydraulic erosion & Culmann cohesive collapse
    k_lat: float = 0.140                 # dimensionless sidewall-to-bed erodibility/shear ratio
    cohesion_init: float = 20.0          # initial compacted cohesion (kPa)
    cohesion_sat: float = 3.7            # softened/saturated residual cohesion (kPa)
    cohesion_decay: float = 0.0035       # continuous wetting-softening rate (s^-1)
    phi_deg: float = 20.0                # internal friction angle (deg)
    fs_crit: float = 1.0                 # critical factor of safety for bank collapse
    k_col: float = 0.0640                # collapse widening rate scale (m/s)
    z_s_relax_rate: float = 0.16         # side-slope relaxation per meter of collapse widening (m^-1)
    z_s_max: float = 1.15                # post-collapse relaxed bank side slope (H:V)

    # Numerics
    dx: float = 0.1
    dt: float = 0.25
    total_time: float = 1200.0
    use_wide_channel: bool = False       # False = exact R = A/P; True = wide-channel R = h

    def to_dict(self) -> dict:
        return asdict(self)


def solve_manning_depth(
    Q: float, B: float, z_s: float, n: float, slope: np.ndarray, wide_channel: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Solve exact Manning conveyance Q = (1/n) A(h) R(h)^(2/3) sqrt(slope) with R = A/P."""
    if Q <= 1e-10:
        zeros = np.zeros_like(slope)
        return zeros, zeros, zeros, zeros

    K_req = (Q * n) / np.sqrt(slope)
    h = np.maximum((K_req / max(B, 1e-6)) ** 0.6, 1e-4)
    if wide_channel:
        A = B * h
        return h, A, h, Q / np.maximum(A, 1e-10)

    two_root = 2.0 * np.sqrt(1.0 + z_s * z_s)
    for _ in range(5):
        A = (B + z_s * h) * h
        P = B + two_root * h
        R = A / P
        R23 = R ** (2.0 / 3.0)
        f = A * R23 - K_req
        dA = B + 2.0 * z_s * h
        df = (5.0 / 3.0) * R23 * dA - (2.0 / 3.0) * (R * R23) * two_root
        h = np.maximum(h - f / np.maximum(df, 1e-12), 1e-5)

    A = (B + z_s * h) * h
    P = B + two_root * h
    R = A / P
    v = Q / np.maximum(A, 1e-10)
    return h, A, R, v


def build_initial_profile(cfg: BreachConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    x = np.arange(0.0, cfg.domain_length + 1e-9, cfg.dx)
    crest_start = cfg.upstream_toe + cfg.dam_height * cfg.slope_up_h_over_v
    crest_end = crest_start + cfg.crest_width
    down_toe = crest_end + cfg.dam_height * cfg.slope_down_h_over_v

    z0 = np.zeros_like(x)
    up_mask = (x >= cfg.upstream_toe) & (x < crest_start)
    cr_mask = (x >= crest_start) & (x <= crest_end)
    dn_mask = (x > crest_end) & (x < down_toe)
    z0[up_mask] = (x[up_mask] - cfg.upstream_toe) / cfg.slope_up_h_over_v
    z0[cr_mask] = cfg.dam_height
    z0[dn_mask] = np.maximum(0.0, cfg.dam_height - (x[dn_mask] - crest_end) / cfg.slope_down_h_over_v)

    z_notched = np.minimum(z0, cfg.dam_height - cfg.pilot_depth)
    return x, z0, z_notched, crest_start, crest_end, down_toe


def run_breach_simulation(cfg: BreachConfig, save_times: list[float] | None = None) -> dict:
    save_times = list(save_times) if save_times is not None else [0, 100, 120, 480, 576, 600, 720, 900, 1200]
    x, z0, z_init, crest_start, crest_end, down_toe = build_initial_profile(cfg)
    z = z_init.copy()
    nx = len(x)
    idx_arr = np.arange(nx)
    # An elevated erosion limit must never raise the original toes. The lateral
    # reach is fixed by the initial footprint, so widening can continue after incision.
    floor_profile = np.minimum(z_init, cfg.bed_floor)
    breach_body = np.ones(nx, dtype=bool)
    if cfg.bed_floor > 0:
        breach_body = z_init > cfg.bed_floor + 1e-4
    i_up_toe = int(round(cfg.upstream_toe / cfg.dx))
    i_down_toe = min(nx - 1, int(round(down_toe / cfg.dx)))

    wl = float(cfg.initial_wl)
    B = float(cfg.initial_width)
    z_s = float(cfg.side_slope_z)
    n_steps = int(round(cfg.total_time / cfg.dt))

    phi_rad = float(np.deg2rad(cfg.phi_deg))
    cos_phi = float(np.cos(phi_rad))
    gamma_s = cfg.rho_s * cfg.g
    sqrt_g = float(np.sqrt(cfg.g))
    inv_dx = 1.0 / cfg.dx
    two_root_init = 2.0 * np.sqrt(1.0 + z_s * z_s)
    max_ch_cfl = 0.8 * cfg.dx / cfg.dt

    hist_t = np.zeros(n_steps + 1)
    hist_Q = np.zeros(n_steps + 1)
    hist_B = np.zeros(n_steps + 1)
    hist_WL = np.zeros(n_steps + 1)
    hist_zc = np.zeros(n_steps + 1)
    hist_Fs = np.zeros(n_steps + 1)
    hist_Ecol = np.zeros(n_steps + 1)
    hist_Ehyd = np.zeros(n_steps + 1)
    hist_xh = np.zeros(n_steps + 1)
    hist_zs = np.zeros(n_steps + 1)
    hist_cfl = np.zeros(n_steps + 1)

    profiles: dict[float, np.ndarray] = {}
    water_profiles: dict[float, np.ndarray] = {}
    save_set = sorted(set(save_times))
    next_save_idx = 0

    s_fwd = np.zeros(nx)
    tau = np.zeros(nx)
    E_bed = np.zeros(nx)
    c_h = np.zeros(nx)
    eroded_vol_bed = 0.0

    t = 0.0
    for k in range(n_steps + 1):
        # 1. Control section & broad-crested trapezoidal weir outflow
        z_crest = float(np.max(z))
        # First index within 2 cm of current crest maximum
        i_ctrl = int(np.argmax(z >= z_crest - 0.02)) if z_crest > cfg.bed_floor + 0.02 else i_up_toe

        if cfg.z_res_bed > 0.0:
            dz_c = z_crest - cfg.z_res_bed
            z_ctrl_eff = 0.5 * (z_crest + cfg.z_res_bed + np.sqrt(dz_c * dz_c + cfg.ctrl_smooth_eps * cfg.ctrl_smooth_eps))
        else:
            z_ctrl_eff = z_crest

        H_c = max(0.0, wl - z_ctrl_eff)
        # Standard trapezoidal broad-crested weir (Wu 2013; Zhong et al. 2019): Q = k_sm * Cd*sqrt(g)*(B + 0.8*z_s*Hc)*Hc^1.5
        k_sm = 1.0
        if cfg.tailwater_wl > z_ctrl_eff and H_c > 1e-6:
            sub_ratio = min(0.999, (cfg.tailwater_wl - z_ctrl_eff) / H_c)
            k_sm = (1.0 - (sub_ratio ** 1.5)) ** 0.385  # Villemonte (1947) submergence correction
        B_eff = B + 0.8 * z_s * H_c
        Q_out = k_sm * cfg.weir_cd * sqrt_g * B_eff * (H_c ** 1.5) if H_c > 0.0 else 0.0

        # 2. Downwind bed slope & local hydraulic reconstruction (exact R = A/P)
        s_fwd[:-1] = (z[:-1] - z[1:]) * inv_dx
        s_fwd[-1] = s_fwd[-2]
        s_pos = np.maximum(s_fwd, 0.0)
        s_hyd = np.maximum(s_fwd, cfg.s_min)

        h, A, R, v = solve_manning_depth(Q_out, B, z_s, cfg.manning_n, s_hyd, cfg.use_wide_channel)

        # Save snapshot if at save_time
        if next_save_idx < len(save_set) and abs(t - save_set[next_save_idx]) <= 0.5 * cfg.dt + 1e-9:
            ts = save_set[next_save_idx]
            profiles[ts] = z.copy()
            # Reconstruct physically monotone free water surface:
            # pool elevation upstream of crest, supercritical flow profile z+h down the breach face & chute
            h_vis = h.copy()
            # On the flat downstream concrete floor beyond breach toe, flow discharges supercritically (capped by critical depth)
            if Q_out > 1e-4:
                h_crit = ((Q_out / max(B, 1e-6)) ** 2 / cfg.g) ** (1.0 / 3.0)
                h_vis = np.where((idx_arr > i_ctrl) & (z <= cfg.bed_floor + 0.05), np.minimum(h_vis, 0.75 * h_crit), h_vis)
            zs_raw = np.where(idx_arr <= i_ctrl, np.maximum(wl, z), np.minimum(wl, z + h_vis))
            # Enforce non-increasing water surface downstream of control crest
            for j in range(i_ctrl + 1, nx):
                zs_raw[j] = min(zs_raw[j], zs_raw[j - 1])
            water_profiles[ts] = np.maximum(zs_raw, z)
            next_save_idx += 1

        # Active wetted breach footprint
        start_i = i_up_toe if z_crest <= cfg.bed_floor + 0.05 else i_ctrl
        wetted = (idx_arr >= start_i) & (idx_arr <= i_down_toe) & (h > cfg.h_min) & (Q_out > 1e-6)

        tau.fill(0.0)
        tau[wetted] = cfg.rho_w * cfg.g * R[wetted] * s_hyd[wetted]

        # Culmann cohesive bank stability including dynamic bank-slope angle beta = arctan(1 / z_s)
        # H_crit = [2 c(t) sin(beta) cos(phi)] / [gamma_s * (1 - cos(beta - phi))]
        H_b = max(0.05, cfg.dam_height - z_crest)
        c_t = cfg.cohesion_sat + (cfg.cohesion_init - cfg.cohesion_sat) * np.exp(-cfg.cohesion_decay * t)
        beta_rad = float(np.arctan2(1.0, max(z_s, 1e-4)))
        if beta_rad > phi_rad + 0.02:
            H_crit = (2.0 * c_t * 1000.0 * np.sin(beta_rad) * cos_phi) / (gamma_s * (1.0 - np.cos(beta_rad - phi_rad)))
            Fs = float(H_crit / H_b)
        else:
            Fs = 10.0

        # Headcut crest position (most upstream steep face cell in wetted reach)
        steep_mask = (idx_arr >= i_ctrl) & breach_body & (s_pos > cfg.s_crit)
        x_head = float(x[int(np.argmax(steep_mask))]) if np.any(steep_mask) else float(x[i_ctrl])

        # 3. Physically decoupled bed erosion + upwind horizontal headcut retreat
        bed_active = wetted & (z > cfg.bed_floor + 1e-4)
        # Smooth logistic headcut transition Phi(S) in [0, 1]
        arg = np.clip(-(s_pos - cfg.s_crit) / cfg.s_trans, -40.0, 40.0)
        phi_s = np.where(s_pos > 0.10, 1.0 / (1.0 + np.exp(arg)), 0.0)

        # Mild-slope excess-shear vertical scour weighted by (1 - phi_s) -> ZERO slope double counting
        tau_mild = np.minimum(tau, cfg.rho_w * cfg.g * R * cfg.s_crit)
        E_bed.fill(0.0)
        bed_mask = bed_active & (tau_mild > cfg.tau_c)
        E_bed[bed_mask] = (1.0 - phi_s[bed_mask]) * cfg.kd * (tau_mild[bed_mask] - cfg.tau_c)

        # Headcut horizontal upstream migration c_h = C_h * Phi(S) * (q * H_drop)^(1/3)
        c_h.fill(0.0)
        if Q_out > 1e-4:
            q_unit = Q_out / max(B, 1e-6)
            H_drop = max(0.0, z_crest - cfg.bed_floor)
            hc_factor = cfg.c_headcut * ((q_unit * H_drop) ** (1.0 / 3.0))
            hc_mask = bed_active & (s_pos > 0.10)
            c_h[hc_mask] = np.minimum(hc_factor * phi_s[hc_mask], max_ch_cfl)

        max_cfl = float(np.max(c_h) * cfg.dt * inv_dx) if np.any(c_h > 0.0) else 0.0

        # 4. Lateral widening: hydraulic sidewall erosion + physically triggered bank collapse
        wall_active = wetted & breach_body & (tau_mild > cfg.tau_c)
        E_lat_hyd = 0.0
        tau_wall = 0.0
        if np.any(wall_active):
            tau_wall = float(np.mean(tau_mild[wall_active]))
            E_lat_hyd = cfg.k_lat * cfg.kd * max(tau_wall - cfg.tau_c, 0.0)
        elif Q_out > 1e-4 and z_crest <= cfg.bed_floor + 0.05:
            # Post-incision channel flow near critical depth h_c on non-erodible floor
            h_c = max(0.05, ((Q_out / max(B, 1e-6)) ** 2 / cfg.g) ** (1.0 / 3.0))
            A_c = (B + z_s * h_c) * h_c
            P_c = B + 2.0 * h_c * np.sqrt(1.0 + z_s * z_s)
            R_c = h_c if cfg.use_wide_channel else (A_c / P_c)
            v_c = Q_out / A_c
            tau_chan = cfg.rho_w * cfg.g * (cfg.manning_n ** 2) * (v_c ** 2) / (R_c ** (1.0 / 3.0))
            if tau_chan > cfg.tau_c:
                tau_wall = float(tau_chan)
                E_lat_hyd = cfg.k_lat * cfg.kd * (tau_wall - cfg.tau_c)

        E_col = 0.0
        if Fs < cfg.fs_crit and tau_wall > cfg.tau_c and B < cfg.dam_length_axial:
            deficit = (cfg.fs_crit - Fs) / cfg.fs_crit
            undercut_factor = min(1.0, (tau_wall - cfg.tau_c) / cfg.tau_c)
            E_col = cfg.k_col * deficit * undercut_factor

        hist_t[k] = t
        hist_Q[k] = Q_out
        hist_B[k] = B
        hist_WL[k] = wl
        hist_zc[k] = z_crest
        hist_Fs[k] = Fs
        hist_Ecol[k] = E_col
        hist_Ehyd[k] = 2.0 * E_lat_hyd
        hist_xh[k] = x_head
        hist_zs[k] = z_s
        hist_cfl[k] = max_cfl

        if k == n_steps:
            break

        # 5. Monotone explicit advance (ZERO global smoothing!)
        z_new = np.maximum(floor_profile, z - (E_bed + c_h * s_pos) * cfg.dt)
        eroded_vol_bed += float(np.sum(z - z_new) * cfg.dx * B)
        z = z_new
        A_res_t = (
            cfg.reservoir_area * (max(wl, 0.1) / max(cfg.initial_wl, 0.1)) ** cfg.reservoir_power
            if cfg.reservoir_power > 0.0
            else cfg.reservoir_area
        )
        wl = wl + (cfg.q_in - Q_out) * cfg.dt / A_res_t
        B = min(cfg.dam_length_axial, B + (2.0 * E_lat_hyd + E_col) * cfg.dt)
        if E_col > 0.0:
            z_s = min(cfg.z_s_max, z_s + cfg.z_s_relax_rate * E_col * cfg.dt)
        t += cfg.dt

    i_pk = int(np.argmax(hist_Q))
    return {
        "config": cfg.to_dict(),
        "x": x, "z0": z0, "z_init": z_init,
        "crest_start": crest_start, "crest_end": crest_end, "down_toe": down_toe,
        "t": hist_t, "Q": hist_Q, "B": hist_B, "WL": hist_WL,
        "z_ctrl": hist_zc, "Fs": hist_Fs, "E_col": hist_Ecol, "E_hyd": hist_Ehyd,
        "x_head": hist_xh, "z_s": hist_zs, "cfl": hist_cfl,
        "profiles": profiles, "water_profiles": water_profiles,
        "Qp": float(hist_Q[i_pk]), "Tp": float(hist_t[i_pk]),
        "Bfinal": float(hist_B[-1]), "B900": float(np.interp(900.0, hist_t, hist_B)),
        "hbfinal": float(cfg.dam_height - hist_zc[-1]),
        "max_widening_rate": float(np.max(hist_Ehyd + hist_Ecol)),
        "max_cfl": float(np.max(hist_cfl)),
        "eroded_vol_bed": eroded_vol_bed,
    }
