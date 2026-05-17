# -*- coding: utf-8 -*-
"""
TAA Sim Manuscript

Expanded simulations for manuscript:
- Alternative tumor growth laws (Gompertz, logistic, exponential)
- Local sweeps on immune threshold and lag
- Cohort variability (stochastic parameter draws)

Outputs:
- Plots saved to Outputs/plots
- CSV summaries saved to Outputs/csv

Dependencies: numpy, matplotlib
"""

import os
import csv
import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass

# -----------------------------
# Parameters
# -----------------------------

@dataclass
class TumorParams:
    # Gompertz: dV/dt = alpha * V * ln(K/V)
    K_cells: float = 1e12
    alpha_per_day: float = 4.59e-4
    V0_cells: float = 1.0

    # Logistic: dV/dt = r * V * (1 - V/K)
    r_logistic_per_day: float | None = None

    # Exponential: dV/dt = r * V
    r_exp_per_day: float | None = None

@dataclass
class ImmuneTAAParams:
    V_th_cells: float = 1.0e2
    tau_days: float = 60.0
    IgG_t_half_days: float = 30.0
    detect_thresh_ng_per_mL: float = 3.0

@dataclass
class PlasmaParams:
    k_act_per_cell: float = 2e-11
    hill_h: float = 2.0
    sigma_P_ng_ml_day: float = 0.5
    A_feedback50: float = 100.0
    n_feedback: float = 2.0
    act_boost: float = 20.0
    boost_days: float = 45.0
    P_burst: float = 1.0
    k_floor: float = 5e-3
    frac_LL: float = 0.05
    mu_Ps_per_day: float = np.log(2) / 30.0
    mu_Pl_per_day: float = np.log(2) / 365.0

@dataclass
class HoriAntigenParams:
    fPL_T: float = 1.0
    R_T_ng_per_cell_day: float = 1e-6
    fPL_H: float = 1.0
    R_H_ng_per_cell_day: float = 0.0
    N_H_cells: float = 1.0e11
    t_half_days: float = 0.5
    detect_thresh_ng_per_mL: float = 2.0
    perm0: float = 0.1
    perm1: float = 0.9

@dataclass
class PostClearanceParams:
    resection_day: float = 10 * 365.0
    mu_P_per_day: float = np.log(2.0) / 60.0
    sigma_P_ng_ml_day: float = 0.05
    zero_tumor_after_resection: bool = True

@dataclass
class SimulationGrid:
    days: int = 12 * 365
    dt_days: float = 1.0

# -----------------------------
# Simulation helpers
# -----------------------------

def gompertz_trajectory(tp: TumorParams, grid: SimulationGrid):
    T = int(grid.days / grid.dt_days) + 1
    t = np.arange(T) * grid.dt_days
    V = np.zeros(T, dtype=float)
    V[0] = tp.V0_cells
    a = tp.alpha_per_day
    K = tp.K_cells
    dt = grid.dt_days
    for i in range(1, T):
        V_prev = V[i - 1]
        dV = a * V_prev * np.log(K / max(V_prev, 1.0)) * dt
        V[i] = max(V_prev + dV, 0.0)
    return t, V

def logistic_trajectory(tp: TumorParams, grid: SimulationGrid):
    T = int(grid.days / grid.dt_days) + 1
    t = np.arange(T) * grid.dt_days
    V = np.zeros(T, dtype=float)
    V[0] = tp.V0_cells
    if tp.r_logistic_per_day is None:
        r = tp.alpha_per_day * np.log(tp.K_cells / max(tp.V0_cells, 1.0))
    else:
        r = tp.r_logistic_per_day
    K = tp.K_cells
    dt = grid.dt_days
    for i in range(1, T):
        V_prev = V[i - 1]
        dV = r * V_prev * (1.0 - V_prev / K) * dt
        V[i] = max(V_prev + dV, 0.0)
    return t, V

def exponential_trajectory(tp: TumorParams, grid: SimulationGrid):
    T = int(grid.days / grid.dt_days) + 1
    t = np.arange(T) * grid.dt_days
    V = np.zeros(T, dtype=float)
    V[0] = tp.V0_cells
    if tp.r_exp_per_day is None:
        r = tp.alpha_per_day * np.log(tp.K_cells / max(tp.V0_cells, 1.0))
    else:
        r = tp.r_exp_per_day
    dt = grid.dt_days
    for i in range(1, T):
        V_prev = V[i - 1]
        dV = r * V_prev * dt
        V[i] = max(V_prev + dV, 0.0)
    return t, V


def simulate_taa_plasma_with_resection(t, V, ip: ImmuneTAAParams, pp: PlasmaParams, pc: PostClearanceParams):
    dt = t[1] - t[0]
    A = np.zeros_like(t, dtype=float)
    Ps = np.zeros_like(t, dtype=float)
    Pl = np.zeros_like(t, dtype=float)

    c = np.log(2.0) / ip.IgG_t_half_days
    lag_steps = int(np.round(ip.tau_days / dt))

    V_eff = V.copy()
    if pc.zero_tumor_after_resection:
        V_eff[t >= pc.resection_day] = 0.0

    def hill_activation(Vcells):
        if Vcells <= 0.0:
            return 0.0
        return (Vcells ** pp.hill_h) / (Vcells ** pp.hill_h + ip.V_th_cells ** pp.hill_h)

    recognized = False
    t_thresh = None
    activation_on = False
    t_activation_start = None

    for i in range(1, len(t)):
        j = i - lag_steps
        V_delay = V_eff[j] if j >= 0 else 0.0

        if (not recognized) and (V[i] >= ip.V_th_cells):
            recognized = True
            t_thresh = t[i]

        activation_allowed = recognized and (t[i] >= t_thresh + ip.tau_days)

        if activation_allowed and (not activation_on):
            activation_on = True
            t_activation_start = t[i]

        if activation_allowed:
            act_base = pp.k_act_per_cell * hill_activation(V_delay) * V_delay + pp.k_floor
        else:
            act_base = 0.0

        A_prev = A[i - 1]
        feedback = 1.0 / (1.0 + (max(A_prev, 0.0) / max(pp.A_feedback50, 1e-12)) ** pp.n_feedback)

        burst = 1.0
        if activation_on and (t[i] - t_activation_start) <= pp.boost_days:
            burst = pp.act_boost

        act = act_base * feedback * burst

        if t[i] >= pc.resection_day:
            act = 0.0

        Ps[i] = max(Ps[i - 1] + ((1.0 - pp.frac_LL) * act - pp.mu_Ps_per_day * Ps[i - 1]) * dt, 0.0)
        Pl[i] = max(Pl[i - 1] + (pp.frac_LL * act - pp.mu_Pl_per_day * Pl[i - 1]) * dt, 0.0)
        prod = pp.sigma_P_ng_ml_day * (Ps[i - 1] + Pl[i - 1])

        dA = (prod - c * A[i - 1]) * dt
        A[i] = max(A[i - 1] + dA, 0.0)

    P_sum = Ps + Pl
    return A, P_sum


def simulate_hori_antigen(t, V, hp: HoriAntigenParams):
    dt = t[1] - t[0]
    C = np.zeros_like(t, dtype=float)
    k_el = np.log(2.0) / hp.t_half_days
    u_H = hp.fPL_H * hp.R_H_ng_per_cell_day * hp.N_H_cells

    C[0] = u_H / k_el

    for i in range(1, len(t)):
        perm = hp.perm0 + hp.perm1 * (max(V[i - 1], 1.0) ** (1.0 / 3.0))
        u_T = hp.fPL_T * hp.R_T_ng_per_cell_day * V[i - 1] * perm
        C[i] = max(C[i - 1] + (u_T + u_H - k_el * C[i - 1]) * dt, 0.0)
    return C


def find_crossing_time(t, y, thresh):
    above = y >= thresh
    crossings = np.where(np.logical_and(above, np.concatenate(([False], ~above[:-1]))))[0]
    return (t[crossings[0]] if crossings.size else None), (crossings[0] if crossings.size else None)

def find_time_for_tumor_size(t, V, target_cells):
    idx = np.where(V >= target_cells)[0]
    return (t[idx[0]] if idx.size else None)


def run_simulation(tp, ip, pp, hp, pc, grid, growth_law):
    if growth_law == "gompertz":
        t, V = gompertz_trajectory(tp, grid)
    elif growth_law == "logistic":
        t, V = logistic_trajectory(tp, grid)
    elif growth_law == "exponential":
        t, V = exponential_trajectory(tp, grid)
    else:
        raise ValueError(f"Unknown growth law: {growth_law}")

    V_plot = V.copy()
    if pc.zero_tumor_after_resection:
        V_plot[t >= pc.resection_day] = 0.0

    A, _P = simulate_taa_plasma_with_resection(t, V, ip, pp, pc)
    C = simulate_hori_antigen(t, V_plot, hp)

    t_A_detect, idx_A = find_crossing_time(t, A, ip.detect_thresh_ng_per_mL)
    t_C_detect, idx_C = find_crossing_time(t, C, hp.detect_thresh_ng_per_mL)

    V_A = V_plot[idx_A] if idx_A is not None else None
    V_C = V_plot[idx_C] if idx_C is not None else None

    return t, V_plot, A, C, t_A_detect, t_C_detect, V_A, V_C

# -----------------------------
# Plotting helpers
# -----------------------------

def plot_combined(t, V, A, C, ip, hp, growth_law, out_dir):
    t_years = t / 365.0
    fig = plt.figure(figsize=(8, 5))
    axL = plt.gca()
    axR = axL.twinx()

    # Plot relative to detection thresholds so low-level signals are visible.
    A_rel = A / max(ip.detect_thresh_ng_per_mL, 1e-12)
    C_rel = C / max(hp.detect_thresh_ng_per_mL, 1e-12)
    axL.plot(t_years, A_rel, linewidth=2, label="Autoantibody (rel)")
    axL.plot(t_years, C_rel, linewidth=2, linestyle="--", label="Antigen (rel)")
    axL.set_yscale("log")
    rel_min = max(1e-6, min(A_rel[A_rel > 0].min(initial=1.0), C_rel[C_rel > 0].min(initial=1.0)))
    rel_max = max(A_rel.max(initial=1.0), C_rel.max(initial=1.0))
    axL.set_ylim(rel_min, max(rel_max, 1.0))
    axL.axhline(1.0, linestyle=":", linewidth=1, color="gray")
    axL.set_ylabel("Relative concentration (x detection limit)")
    axL.set_xlabel("Time (years)")

    axR.plot(t_years, V, linewidth=2, color="firebrick", alpha=0.85, label="Tumor cells")
    axR.set_yscale("log")
    axR.set_ylabel("Tumor cells (log)")

    t_A_detect, _ = find_crossing_time(t, A, ip.detect_thresh_ng_per_mL)
    t_C_detect, _ = find_crossing_time(t, C, hp.detect_thresh_ng_per_mL)

    if t_A_detect is not None:
        axR.axvline(t_A_detect / 365.0, color="blue", linestyle=":", linewidth=1)
        axR.text(t_A_detect / 365.0, 0.1 * V.max(), "AAB Detectable", rotation=90,
                 color="blue", va="top", ha="right")

    if t_C_detect is not None:
        axR.axvline(t_C_detect / 365.0, color="orange", linestyle=":", linewidth=1)
        axR.text(t_C_detect / 365.0, 0.1 * V.max(), "Antigen Detectable", rotation=90,
                 color="orange", va="top", ha="right")

    cells_per_cm3 = 1e9
    tumor_05cm_cells = (4.0 / 3.0) * np.pi * (0.25 ** 3) * cells_per_cm3
    tumor_1cm_cells = (4.0 / 3.0) * np.pi * (0.5 ** 3) * cells_per_cm3
    tumor_2cm_cells = (4.0 / 3.0) * np.pi * (1.0 ** 3) * cells_per_cm3

    t_05cm = find_time_for_tumor_size(t, V, tumor_05cm_cells)
    t_1cm = find_time_for_tumor_size(t, V, tumor_1cm_cells)
    t_2cm = find_time_for_tumor_size(t, V, tumor_2cm_cells)

    if t_05cm is not None:
        axR.axvline(t_05cm / 365.0, color="gray", linestyle=":", linewidth=1)
        axR.text(t_05cm / 365.0, 1e3, "~0.5 cm", rotation=90,
                 color="gray", va="top", ha="right")

    if t_1cm is not None:
        axR.axvline(t_1cm / 365.0, color="gray", linestyle=":", linewidth=1)
        axR.text(t_1cm / 365.0, 1e3, "~1 cm", rotation=90,
                 color="gray", va="top", ha="right")

    if t_2cm is not None:
        axR.axvline(t_2cm / 365.0, color="gray", linestyle=":", linewidth=1)
        axR.text(t_2cm / 365.0, 1e3, "~2 cm", rotation=90,
                 color="gray", va="top", ha="right")

    l1, lab1 = axL.get_legend_handles_labels()
    l2, lab2 = axR.get_legend_handles_labels()
    axL.legend(l1 + l2, lab1 + lab2, loc="lower right")

    plt.title(f"Biomarker profiles and tumor size ({growth_law})")
    plt.tight_layout()

    out_path = os.path.join(out_dir, f"combined_{growth_law}.png")
    plt.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_histogram(values, title, xlabel, out_path):
    fig = plt.figure(figsize=(7, 4.5))
    plt.hist(values, bins=30, color="steelblue", edgecolor="white")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_cohort_panels(lead_times_years, diam_cm, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

    axes[0].hist(lead_times_years, bins=30, color="steelblue", edgecolor="white")
    axes[0].set_title("Lead time distribution")
    axes[0].set_xlabel("Lead time (years)")
    axes[0].set_ylabel("Count")

    axes[1].hist(diam_cm, bins=30, color="seagreen", edgecolor="white")
    axes[1].set_title("Tumor diameter at TAA detectability")
    axes[1].set_xlabel("Diameter (cm)")
    axes[1].set_ylabel("Count")

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_sensitivity_panels(rows, out_path):
    panels = [
        ("V_th_cells", "Immune threshold (cells)", True),
        ("tau_days", "Immune lag (days)", False),
        ("R_T_ng_per_cell_day", "Antigen shedding (ng/cell/day)", True),
        ("detect_thresh_ng_per_mL", "TAA detect threshold (ng/mL)", True),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharey=True)
    axes = axes.ravel()

    for ax, (param, xlabel, use_logx) in zip(axes, panels):
        x = [r["value"] for r in rows if r["sweep_param"] == param]
        y = [r["lead_time_days"] / 365.0 for r in rows if r["sweep_param"] == param and r["lead_time_days"] is not None]

        if not x or not y:
            ax.set_axis_off()
            continue

        ax.plot(x, y, marker="o", linewidth=2, color="steelblue")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Lead time (years)")
        if use_logx:
            ax.set_xscale("log")
        ax.grid(True, alpha=0.3)

    plt.suptitle("Sensitivity of lead time to key parameters")
    plt.tight_layout(rect=(0, 0.02, 1, 0.95))
    plt.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_resection_scenario(t, V, A, C, ip, hp, pc, out_path):
    t_years = t / 365.0
    A_plot = np.where(A > 0.0, A, np.nan)
    C_plot = np.where(C > 0.0, C, np.nan)

    fig, (ax_top, ax_bottom) = plt.subplots(
        2, 1, figsize=(8, 7), sharex=True, gridspec_kw={"height_ratios": [2, 1]}
    )

    ax_top.plot(t_years, A_plot, linewidth=2, label="Autoantibody")
    ax_top.plot(t_years, C_plot, linewidth=2, linestyle="--", label="Antigen")
    ax_top.axhline(ip.detect_thresh_ng_per_mL, linestyle=":", linewidth=1, color="tab:blue", alpha=0.8)
    ax_top.axhline(hp.detect_thresh_ng_per_mL, linestyle=":", linewidth=1, color="tab:orange", alpha=0.8)
    ax_top.axvline(pc.resection_day / 365.0, linestyle="-.", linewidth=1.5, color="black")
    ax_top.set_yscale("log")
    ax_top.set_ylabel("Concentration (ng/mL)")
    ax_top.set_title("Biomarker evolution after resection")
    ax_top.grid(True, which="both", alpha=0.3)
    ax_top.legend(loc="upper right")

    ax_bottom.plot(t_years, V, linewidth=2, color="firebrick")
    ax_bottom.axvline(pc.resection_day / 365.0, linestyle="-.", linewidth=1.5, color="black")
    ax_bottom.set_ylabel("Tumor cells")
    ax_bottom.set_xlabel("Time (years)")
    ax_bottom.grid(True, alpha=0.3)

    ymax = max(V.max(initial=0.0), 1.0)
    ax_bottom.set_ylim(0.0, ymax * 1.05)
    ax_bottom.text(
        pc.resection_day / 365.0,
        ymax * 0.98,
        "Resection",
        rotation=90,
        va="top",
        ha="right",
    )

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)

# -----------------------------
# Analyses
# -----------------------------

def run_alternative_growth_laws(tp, ip, pp, hp, pc, grid, out_plot_dir, out_csv_dir):
    rows = []
    for growth_law in ["gompertz", "logistic", "exponential"]:
        t, V, A, C, t_A, t_C, V_A, V_C = run_simulation(tp, ip, pp, hp, pc, grid, growth_law)
        plot_combined(t, V, A, C, ip, hp, growth_law, out_plot_dir)

        lead = None
        if t_A is not None and t_C is not None:
            lead = t_C - t_A

        rows.append({
            "growth_law": growth_law,
            "t_A_detect_days": t_A,
            "t_C_detect_days": t_C,
            "lead_time_days": lead,
            "tumor_cells_A_detect": V_A,
            "tumor_cells_C_detect": V_C,
        })

    out_csv = os.path.join(out_csv_dir, "alternative_growth_laws.csv")
    write_csv(out_csv, rows)


def run_local_sweeps(tp, ip, pp, hp, pc, grid, out_csv_dir):
    vth_list = [10, 50, 1e2, 5e2, 1e3]
    tau_list = [15, 30, 60, 90, 120]
    k_act_list = [5e-12, 1e-11, 2e-11, 5e-11, 1e-10]
    r_t_list = [1e-7, 5e-7, 1e-6, 5e-6, 1e-5]
    det_list = [1.0, 2.0, 3.0, 5.0, 10.0]

    rows = []
    for vth in vth_list:
        ip_local = ImmuneTAAParams(
            V_th_cells=vth,
            tau_days=ip.tau_days,
            IgG_t_half_days=ip.IgG_t_half_days,
            detect_thresh_ng_per_mL=ip.detect_thresh_ng_per_mL,
        )
        t, V, A, C, t_A, t_C, V_A, V_C = run_simulation(tp, ip_local, pp, hp, pc, grid, "gompertz")
        lead = None
        if t_A is not None and t_C is not None:
            lead = t_C - t_A

        rows.append({
            "sweep_param": "V_th_cells",
            "value": vth,
            "t_A_detect_days": t_A,
            "t_C_detect_days": t_C,
            "lead_time_days": lead,
            "tumor_cells_A_detect": V_A,
            "tumor_cells_C_detect": V_C,
        })

    for tau in tau_list:
        ip_local = ImmuneTAAParams(
            V_th_cells=ip.V_th_cells,
            tau_days=tau,
            IgG_t_half_days=ip.IgG_t_half_days,
            detect_thresh_ng_per_mL=ip.detect_thresh_ng_per_mL,
        )
        t, V, A, C, t_A, t_C, V_A, V_C = run_simulation(tp, ip_local, pp, hp, pc, grid, "gompertz")
        lead = None
        if t_A is not None and t_C is not None:
            lead = t_C - t_A

        rows.append({
            "sweep_param": "tau_days",
            "value": tau,
            "t_A_detect_days": t_A,
            "t_C_detect_days": t_C,
            "lead_time_days": lead,
            "tumor_cells_A_detect": V_A,
            "tumor_cells_C_detect": V_C,
        })

    for k_act in k_act_list:
        pp_local = PlasmaParams(
            k_act_per_cell=k_act,
            hill_h=pp.hill_h,
            sigma_P_ng_ml_day=pp.sigma_P_ng_ml_day,
            A_feedback50=pp.A_feedback50,
            n_feedback=pp.n_feedback,
            act_boost=pp.act_boost,
            boost_days=pp.boost_days,
            P_burst=pp.P_burst,
            k_floor=pp.k_floor,
            frac_LL=pp.frac_LL,
            mu_Ps_per_day=pp.mu_Ps_per_day,
            mu_Pl_per_day=pp.mu_Pl_per_day,
        )
        t, V, A, C, t_A, t_C, V_A, V_C = run_simulation(tp, ip, pp_local, hp, pc, grid, "gompertz")
        lead = None
        if t_A is not None and t_C is not None:
            lead = t_C - t_A

        rows.append({
            "sweep_param": "k_act_per_cell",
            "value": k_act,
            "t_A_detect_days": t_A,
            "t_C_detect_days": t_C,
            "lead_time_days": lead,
            "tumor_cells_A_detect": V_A,
            "tumor_cells_C_detect": V_C,
        })

    for r_t in r_t_list:
        hp_local = HoriAntigenParams(
            fPL_T=hp.fPL_T,
            R_T_ng_per_cell_day=r_t,
            fPL_H=hp.fPL_H,
            R_H_ng_per_cell_day=hp.R_H_ng_per_cell_day,
            N_H_cells=hp.N_H_cells,
            t_half_days=hp.t_half_days,
            detect_thresh_ng_per_mL=hp.detect_thresh_ng_per_mL,
            perm0=hp.perm0,
            perm1=hp.perm1,
        )
        t, V, A, C, t_A, t_C, V_A, V_C = run_simulation(tp, ip, pp, hp_local, pc, grid, "gompertz")
        lead = None
        if t_A is not None and t_C is not None:
            lead = t_C - t_A

        rows.append({
            "sweep_param": "R_T_ng_per_cell_day",
            "value": r_t,
            "t_A_detect_days": t_A,
            "t_C_detect_days": t_C,
            "lead_time_days": lead,
            "tumor_cells_A_detect": V_A,
            "tumor_cells_C_detect": V_C,
        })

    for det in det_list:
        ip_local = ImmuneTAAParams(
            V_th_cells=ip.V_th_cells,
            tau_days=ip.tau_days,
            IgG_t_half_days=ip.IgG_t_half_days,
            detect_thresh_ng_per_mL=det,
        )
        t, V, A, C, t_A, t_C, V_A, V_C = run_simulation(tp, ip_local, pp, hp, pc, grid, "gompertz")
        lead = None
        if t_A is not None and t_C is not None:
            lead = t_C - t_A

        rows.append({
            "sweep_param": "detect_thresh_ng_per_mL",
            "value": det,
            "t_A_detect_days": t_A,
            "t_C_detect_days": t_C,
            "lead_time_days": lead,
            "tumor_cells_A_detect": V_A,
            "tumor_cells_C_detect": V_C,
        })

    out_csv = os.path.join(out_csv_dir, "local_sweeps.csv")
    write_csv(out_csv, rows)
    plot_sensitivity_panels(rows, os.path.join(os.path.dirname(out_csv_dir), "plots", "sensitivity_panels.png"))


def run_cohort_variability(tp, ip, pp, hp, pc, grid, out_plot_dir, out_csv_dir, seed=7, n=300):
    rng = np.random.default_rng(seed)

    # Lognormal variability around central values
    def lognormal_samples(center, sigma, size):
        mu = np.log(center)
        return rng.lognormal(mean=mu, sigma=sigma, size=size)

    vth_samples = lognormal_samples(ip.V_th_cells, 0.6, n)
    tau_samples = lognormal_samples(ip.tau_days, 0.4, n)
    kact_samples = lognormal_samples(pp.k_act_per_cell, 0.5, n)
    shed_samples = lognormal_samples(hp.R_T_ng_per_cell_day, 0.5, n)

    rows = []
    lead_times = []
    diam_cm = []
    for i in range(n):
        ip_i = ImmuneTAAParams(
            V_th_cells=vth_samples[i],
            tau_days=tau_samples[i],
            IgG_t_half_days=ip.IgG_t_half_days,
            detect_thresh_ng_per_mL=ip.detect_thresh_ng_per_mL,
        )
        pp_i = PlasmaParams(
            k_act_per_cell=kact_samples[i],
            hill_h=pp.hill_h,
            sigma_P_ng_ml_day=pp.sigma_P_ng_ml_day,
            A_feedback50=pp.A_feedback50,
            n_feedback=pp.n_feedback,
            act_boost=pp.act_boost,
            boost_days=pp.boost_days,
            P_burst=pp.P_burst,
            k_floor=pp.k_floor,
            frac_LL=pp.frac_LL,
            mu_Ps_per_day=pp.mu_Ps_per_day,
            mu_Pl_per_day=pp.mu_Pl_per_day,
        )
        hp_i = HoriAntigenParams(
            fPL_T=hp.fPL_T,
            R_T_ng_per_cell_day=shed_samples[i],
            fPL_H=hp.fPL_H,
            R_H_ng_per_cell_day=hp.R_H_ng_per_cell_day,
            N_H_cells=hp.N_H_cells,
            t_half_days=hp.t_half_days,
            detect_thresh_ng_per_mL=hp.detect_thresh_ng_per_mL,
            perm0=hp.perm0,
            perm1=hp.perm1,
        )

        t, V, A, C, t_A, t_C, V_A, V_C = run_simulation(tp, ip_i, pp_i, hp_i, pc, grid, "gompertz")
        lead = None
        if t_A is not None and t_C is not None:
            lead = t_C - t_A
            lead_times.append(lead / 365.0)

        if V_A is not None:
            cells_per_cm3 = 1e9
            vol_cm3 = V_A / cells_per_cm3
            r_cm = (vol_cm3 / ((4.0 / 3.0) * np.pi)) ** (1.0 / 3.0)
            diam_cm.append(2.0 * r_cm)

        rows.append({
            "sample_id": i + 1,
            "V_th_cells": vth_samples[i],
            "tau_days": tau_samples[i],
            "k_act_per_cell": kact_samples[i],
            "R_T_ng_per_cell_day": shed_samples[i],
            "t_A_detect_days": t_A,
            "t_C_detect_days": t_C,
            "lead_time_days": lead,
            "tumor_cells_A_detect": V_A,
            "tumor_cells_C_detect": V_C,
        })

    out_csv = os.path.join(out_csv_dir, "cohort_variability.csv")
    write_csv(out_csv, rows)

    if lead_times:
        plot_cohort_panels(
            lead_times,
            diam_cm,
            os.path.join(out_plot_dir, "cohort_lead_time_hist.png"),
        )

# -----------------------------
# IO helpers
# -----------------------------

def write_csv(path, rows):
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def write_timeseries_csv(path, t, V, A, C):
    rows = []
    for time_days, tumor_cells, autoantibody, antigen in zip(t, V, A, C):
        rows.append({
            "time_days": float(time_days),
            "time_years": float(time_days / 365.0),
            "tumor_cells": float(tumor_cells),
            "autoantibody_ng_per_mL": float(autoantibody),
            "antigen_ng_per_mL": float(antigen),
        })
    write_csv(path, rows)


def sample_at_day(t, y, day):
    idx = np.searchsorted(t, day, side="left")
    idx = min(max(idx, 0), len(t) - 1)
    return float(y[idx])


def run_resection_scenario(tp, ip, pp, hp, pc, grid, out_plot_dir, out_csv_dir, growth_law="gompertz"):
    t, V, A, C, t_A, t_C, V_A, V_C = run_simulation(tp, ip, pp, hp, pc, grid, growth_law)

    scenario_stub = f"resection_{growth_law}_v0_{tp.V0_cells:.0e}_day_{int(pc.resection_day)}".replace("+", "")
    plot_resection_scenario(
        t,
        V,
        A,
        C,
        ip,
        hp,
        pc,
        os.path.join(out_plot_dir, f"{scenario_stub}.png"),
    )
    write_timeseries_csv(
        os.path.join(out_csv_dir, f"{scenario_stub}_timeseries.csv"),
        t,
        V,
        A,
        C,
    )

    pre_idx = max(np.searchsorted(t, pc.resection_day, side="left") - 1, 0)
    summary_rows = [{
        "scenario": scenario_stub,
        "growth_law": growth_law,
        "initial_tumor_cells": tp.V0_cells,
        "resection_day": pc.resection_day,
        "tumor_cells_pre_resection": float(V[pre_idx]),
        "t_A_detect_days": t_A,
        "t_C_detect_days": t_C,
        "tumor_cells_A_detect": V_A,
        "tumor_cells_C_detect": V_C,
        "autoantibody_at_resection_ng_per_mL": sample_at_day(t, A, pc.resection_day),
        "antigen_at_resection_ng_per_mL": sample_at_day(t, C, pc.resection_day),
        "autoantibody_30d_post_ng_per_mL": sample_at_day(t, A, pc.resection_day + 30.0),
        "antigen_30d_post_ng_per_mL": sample_at_day(t, C, pc.resection_day + 30.0),
        "autoantibody_365d_post_ng_per_mL": sample_at_day(t, A, pc.resection_day + 365.0),
        "antigen_365d_post_ng_per_mL": sample_at_day(t, C, pc.resection_day + 365.0),
        "autoantibody_final_ng_per_mL": float(A[-1]),
        "antigen_final_ng_per_mL": float(C[-1]),
    }]
    write_csv(os.path.join(out_csv_dir, f"{scenario_stub}_summary.csv"), summary_rows)

    return summary_rows[0]

# -----------------------------
# Main
# -----------------------------

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    out_plot_dir = os.path.join(base_dir, "Outputs", "plots")
    out_csv_dir = os.path.join(base_dir, "Outputs", "csv")
    os.makedirs(out_plot_dir, exist_ok=True)
    os.makedirs(out_csv_dir, exist_ok=True)

    tp = TumorParams()
    ip = ImmuneTAAParams()
    pp = PlasmaParams()
    hp = HoriAntigenParams()
    grid = SimulationGrid()
    pc = PostClearanceParams(resection_day=grid.days + grid.dt_days)

    run_alternative_growth_laws(tp, ip, pp, hp, pc, grid, out_plot_dir, out_csv_dir)
    run_local_sweeps(tp, ip, pp, hp, pc, grid, out_csv_dir)
    run_cohort_variability(tp, ip, pp, hp, pc, grid, out_plot_dir, out_csv_dir)

    resection_tp = TumorParams(V0_cells=1e6)
    resection_pc = PostClearanceParams(resection_day=365.0)
    resection_summary = run_resection_scenario(
        resection_tp,
        ip,
        pp,
        hp,
        resection_pc,
        grid,
        out_plot_dir,
        out_csv_dir,
        growth_law="gompertz",
    )

    print(f"Plots saved to: {out_plot_dir}")
    print(f"CSV saved to: {out_csv_dir}")
    print(
        "Resection scenario summary: "
        f"TAA at resection = {resection_summary['autoantibody_at_resection_ng_per_mL']:.3f} ng/mL, "
        f"antigen at resection = {resection_summary['antigen_at_resection_ng_per_mL']:.3f} ng/mL"
    )
