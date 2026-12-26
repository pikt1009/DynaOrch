#!/usr/bin/env python3
"""Figure 10 (fig:slo-sweep): SLO feasibility frontier and tail latency across deadlines.

Reads:  feasibility_sweep.csv (original verified dataset in the same folder)
Writes: fig_slo_feasibility.pdf, fig_slo_feasibility.png
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['STIXGeneral', 'Times New Roman', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'font.size': 8.2,
    'axes.titlesize': 8.8,
    'axes.titleweight': 'bold',
    'axes.labelsize': 8.2,
    'xtick.labelsize': 7.5,
    'ytick.labelsize': 7.5,
    'legend.fontsize': 6.9,
    'axes.linewidth': 0.8,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.top': True,
    'ytick.right': True,
    'xtick.major.width': 0.7,
    'ytick.major.width': 0.7,
    'grid.color': '#D9DEE6',
    'grid.linewidth': 0.5,
    'grid.linestyle': '--',
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.04,
})

C_BLUE = '#0072B2'
C_VERM = '#D55E00'
C_TEAL = '#009E73'
C_GRAY = '#6E7781'


def main() -> None:
    fs = pd.read_csv(HERE / 'feasibility_sweep.csv', dtype={'rho': str})
    sub = fs[fs['rho'] == 'all'].copy()

    dls = sorted(sub['deadline_s'].astype(float).unique().tolist())
    variants = [
        ('DynaOrch-Full', 'DynaOrch-Full', C_BLUE, 'o', '-'),
        ('DynaOrch-NoCVaR', 'DynaOrch-NoCVaR', C_VERM, 's', '--'),
        ('DynaOrch-FixedPenalty', 'FixedPenalty', C_TEAL, '^', ':'),
        ('Analytic', 'Analytic', C_GRAY, 'D', '-.'),
    ]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.1, 2.7), gridspec_kw={'width_ratios': [1.05, 1.05]}
    )
    fig.subplots_adjust(wspace=0.31)

    dv_all, cvar_all = [], []
    for vk, lbl, col, mk, ls in variants:
        s = sub[sub['variant'] == vk].set_index('deadline_s').loc[dls]
        dvs = s['dv_pct'].astype(float).to_numpy()
        dv_all.extend(dvs.tolist())
        ax1.plot(dls, dvs, color=col, marker=mk, linestyle=ls, markersize=4.5, linewidth=1.45, label=lbl)

    ax1.axhline(20.0, color='#B42318', linestyle='--', linewidth=1.0, label=r'$\delta_{\mathrm{dl}}=20\%$ cap')
    ax1.axhspan(0, 20.0, color='#E6F4EA', alpha=0.45, zorder=0)
    ax1.text(max(dls) - 0.3, 1.8, 'Feasible region', ha='right', va='bottom', fontsize=6.6, color='#1E6E3A', fontweight='bold')
    ax1.set_xticks(dls)
    ax1.set_xlabel('Deadline $D$ (s)')
    ax1.set_ylabel('Deadline violation DV (%)')
    ax1.set_ylim(0, max(38.0, max(dv_all) + 4.0))
    ax1.grid(axis='y', alpha=0.8)
    ax1.set_title('(a) SLO feasibility frontier')
    ax1.legend(loc='upper right', frameon=True, facecolor='white', framealpha=0.92, edgecolor='#D0D7DE', fontsize=6.5)

    for vk, lbl, col, mk, ls in variants:
        s = sub[sub['variant'] == vk].set_index('deadline_s').loc[dls]
        cvs = s['cvar95_s'].astype(float).to_numpy()
        cvar_all.extend(cvs.tolist())
        ax2.plot(dls, cvs, color=col, marker=mk, linestyle=ls, markersize=4.5, linewidth=1.45, label=lbl)

    # Dynamic annotation comparing Full vs NoCVaR at the tightest deadline
    d0 = dls[0]
    full_d0 = float(sub[(sub['variant'] == 'DynaOrch-Full') & (sub['deadline_s'] == d0)]['cvar95_s'].iloc[0])
    nocv_d0 = float(sub[(sub['variant'] == 'DynaOrch-NoCVaR') & (sub['deadline_s'] == d0)]['cvar95_s'].iloc[0])
    diff_s = full_d0 - nocv_d0
    diff_pct = (diff_s / nocv_d0) * 100.0 if nocv_d0 else 0.0
    diff_s_str = f'{diff_s:+.2f}'.replace('-', '$-$')
    diff_pct_str = f'{diff_pct:+.1f}'.replace('-', '$-$')
    ax2.annotate(
        f'{diff_s_str} s\n({diff_pct_str}%)',
        xy=(d0, full_d0),
        xytext=(d0 + 1.45, full_d0 - 0.67),
        arrowprops=dict(arrowstyle='->', color=C_BLUE, lw=0.8),
        fontsize=6.5, color=C_BLUE, fontweight='bold',
    )
    ax2.set_xticks(dls)
    ax2.set_xlabel('Deadline $D$ (s)')
    ax2.set_ylabel(r'Tail latency $\mathrm{CVaR}_{0.95}$ (s)')
    ax2.set_ylim(min(22.4, min(cvar_all) - 1.0), max(26.6, max(cvar_all) + 0.8))
    ax2.grid(axis='y', alpha=0.8)
    ax2.set_title('(b) Tail latency across deadlines')
    ax2.legend(loc='upper right', frameon=True, facecolor='white', framealpha=0.92, edgecolor='#D0D7DE', fontsize=6.5)

    for ext in ('pdf', 'png'):
        kwargs = {'dpi': 260} if ext == 'png' else {}
        fig.savefig(HERE / f'fig_slo_feasibility.{ext}', **kwargs)
    plt.close(fig)
    print(f'Saved {HERE / "fig_slo_feasibility.pdf"} and .png')


if __name__ == '__main__':
    main()
