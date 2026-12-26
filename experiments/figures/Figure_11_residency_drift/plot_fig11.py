#!/usr/bin/env python3
"""Figure 11 (fig:residency-drift): Residency adaptation trajectory and 2x2 coordination.

Reads ONLY CSVs in the same folder as this script:
  - residency_drift_trajectory.csv
  - residency_drift_replicates.csv
Writes:
  - fig_residency_drift.pdf, fig_residency_drift.png
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator

HERE = Path(__file__).resolve().parent


def configure_style() -> None:
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'DejaVu Sans'],
        'mathtext.fontset': 'stixsans',
        'font.size': 10.5,
        'axes.labelsize': 11.5,
        'axes.labelweight': 'bold',
        'axes.titlesize': 11.5,
        'axes.titleweight': 'bold',
        'axes.linewidth': 1.2,
        'axes.edgecolor': '#000000',
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'xtick.top': True,
        'ytick.right': True,
        'xtick.major.size': 4.5,
        'ytick.major.size': 4.5,
        'xtick.minor.size': 2.3,
        'ytick.minor.size': 2.3,
        'xtick.labelsize': 10.0,
        'ytick.labelsize': 10.0,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.06,
    })


def boot_ci_1d(arr: np.ndarray, n_boot: int = 3000, seed: int = 2026) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(np.mean(arr)), float(lo), float(hi)


def main() -> None:
    configure_style()
    traj = pd.read_csv(HERE / 'residency_drift_trajectory.csv')
    reps = pd.read_csv(HERE / 'residency_drift_replicates.csv')
    t3 = reps[reps['table'] == 'table3']
    t4 = reps[reps['table'] == 'table4']

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(7.0, 5.9), gridspec_kw={'height_ratios': [1.12, 1.0]}
    )
    plt.subplots_adjust(hspace=0.40, left=0.12, right=0.97, top=0.95, bottom=0.09)

    bins_mid = traj['time_mid_s'].astype(float).to_numpy()
    styles = [
        ('Fixed residency', '#7F8C8D', '--', 's', 1.7),
        ('Queue-threshold switching', '#D95F02', '-.', '^', 1.7),
        ('Cost-aware without hysteresis', '#7570B3', ':', 'D', 1.8),
        ('Full cost-aware', '#B2182B', '-', 'o', 2.2),
    ]
    ax1.axvspan(48.0, 62.0, color='#FDEBD0', alpha=0.65, zorder=0, label='Transient burst')
    ax1.axvline(150.0, color='#1F4E79', linestyle='--', linewidth=1.3, zorder=2)
    ax1.text(153.5, 92.0, 'Drift boundary (t = 150 s)', color='#1F4E79', fontsize=9.0, fontweight='bold', va='top')

    for pol_sh, col_sh in [('Full cost-aware', '#B2182B'), ('Fixed residency', '#7F8C8D')]:
        rep_vals = t3[t3['group'] == pol_sh]['post_ot_pct'].astype(float).to_numpy()
        _, ci_lo, ci_hi = boot_ci_1d(rep_vals, n_boot=3000, seed=2026)
        ax1.fill_between([150.0, 360.0], ci_lo, ci_hi, color=col_sh, alpha=0.10, zorder=1)

    for label, col, ls, mk, lw in styles:
        y = traj[label].astype(float).to_numpy()
        short = (
            label.replace(' switching', '')
            .replace('Cost-aware without hysteresis', 'No hysteresis')
            .replace('Fixed residency', 'Fixed')
        )
        ax1.plot(
            bins_mid, y, color=col, linestyle=ls, marker=mk, markersize=4.2, linewidth=lw,
            label=short, zorder=4 if label == 'Full cost-aware' else 3,
        )

    ax1.set_xlim(0.0, 360.0)
    ax1.set_ylim(-2.0, 102.0)
    ax1.set_xlabel('Trace Time (s)')
    ax1.set_ylabel('On-time Correct (%)')
    ax1.set_title('(a) Rolling 15 s trajectory & post-drift 95% CI band', loc='left', pad=6)
    ax1.xaxis.set_minor_locator(AutoMinorLocator(3))
    ax1.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax1.grid(True, linestyle='--', linewidth=0.55, color='#CCCCCC', alpha=0.65)
    ax1.legend(loc='lower left', ncol=2, fontsize=8.4, frameon=True, facecolor='white', edgecolor='#CCCCCC')

    # Panel (b): 2x2 fast-slow coordination computed dynamically from replicates CSV
    routers = ['Analytic queue-aware', 'DynaOrch fast path']
    x = np.arange(len(routers), dtype=float)

    def get_t4(rtr: str, res_key: str) -> pd.DataFrame:
        return t4[t4['group'] == f'{rtr} | {res_key}'].sort_values('replicate_id')

    ana_fix = get_t4('Analytic queue-aware', 'Fixed')['post_ot_pct'].astype(float).to_numpy()
    ana_ca  = get_t4('Analytic queue-aware', 'Cost-aware')['post_ot_pct'].astype(float).to_numpy()
    dyna_fix = get_t4('DynaOrch fast path', 'Fixed')['post_ot_pct'].astype(float).to_numpy()
    dyna_ca  = get_t4('DynaOrch fast path', 'Cost-aware')['post_ot_pct'].astype(float).to_numpy()

    d_ana = ana_ca - ana_fix
    d_dyna = dyna_ca - dyna_fix
    inter_arr = d_dyna - d_ana
    inter_mean, inter_lo, inter_hi = boot_ci_1d(inter_arr, n_boot=4000, seed=2026)
    delta_means = [float(np.mean(d_ana)), float(np.mean(d_dyna))]
    n_rep = len(ana_ca)

    for grp_idx, (res_key, col, mk, dx, lbl) in enumerate([
        ('Fixed', '#7F8C8D', 's', -0.14, 'Fixed residency'),
        ('Cost-aware', '#1F4E79', 'o', +0.14, 'Cost-aware (full)'),
    ]):
        means, lo_err, hi_err = [], [], []
        for rtr in routers:
            arr = get_t4(rtr, res_key)['post_ot_pct'].astype(float).to_numpy()
            m, lo, hi = boot_ci_1d(arr, n_boot=4000, seed=900 + grp_idx)
            means.append(m)
            lo_err.append(m - lo)
            hi_err.append(hi - m)
        ax2.errorbar(
            x + dx, means, yerr=[lo_err, hi_err], fmt=mk, color=col, markerfacecolor=col,
            markeredgecolor='#000000', markeredgewidth=0.85, markersize=7.2,
            elinewidth=1.6, capsize=4.5, capthick=1.25, label=lbl, zorder=4,
        )
        for idx_r in range(len(routers)):
            if res_key == 'Fixed':
                ax2.text(
                    x[idx_r] + dx, means[idx_r] + hi_err[idx_r] + 2.2,
                    f'{means[idx_r]:.2f}%', ha='center', va='bottom',
                    fontsize=9.0, fontweight='bold', color='#333333',
                )
            else:
                grp_df = get_t4(routers[idx_r], 'Cost-aware')
                sw = float(grp_df['switches'].astype(float).mean())
                unav = float(grp_df['unavail_s'].astype(float).mean())
                delta = delta_means[idx_r]
                ax2.text(
                    x[idx_r] + dx,
                    means[idx_r] + hi_err[idx_r] + 2.4,
                    f'{means[idx_r]:.2f}% ({delta:+.1f} pp)\n{sw:.2f} sw, {unav:.1f} s',
                    ha='center', va='bottom', fontsize=8.4, fontweight='bold', color='#1F4E79',
                )

    ax2.text(
        0.985, 0.94,
        f'Interaction: {inter_mean:+.2f} pp\n(95% CI [{inter_lo:+.2f}, {inter_hi:+.2f}])',
        transform=ax2.transAxes, ha='right', va='top',
        fontsize=8.6, fontweight='bold',
        bbox=dict(boxstyle='round,pad=0.25', facecolor='#F4F6F9', edgecolor='#B0BEC5'),
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels(routers, fontsize=10.2, fontweight='bold')
    ax2.set_xlim(-0.55, 1.55)
    ax2.set_ylim(-2.0, 122.0)
    ax2.set_ylabel('Post-drift On-time (%)')
    ax2.set_title(rf'(b) $2\times 2$ fast-slow coordination (95% bootstrap CI, $n={n_rep}$)', loc='left', pad=6)
    ax2.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax2.grid(axis='y', linestyle='--', linewidth=0.55, color='#CCCCCC', alpha=0.65)
    ax2.legend(loc='upper left', fontsize=8.6, frameon=True, facecolor='white', edgecolor='#CCCCCC')

    for ext in ('pdf', 'png'):
        kwargs = {'dpi': 300} if ext == 'png' else {}
        fig.savefig(HERE / f'fig_residency_drift.{ext}', **kwargs)
    plt.close(fig)
    print(f'Saved {HERE / "fig_residency_drift.pdf"} and .png')


if __name__ == '__main__':
    main()
