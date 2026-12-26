#!/usr/bin/env python3
"""Figure 7 (fig:overall-objective): Empirical Eq. (5) objective vs. DV constraint & decomposition.

Reads:  DynaOrch_5_2_Objective_CI95.csv (in the same folder as this script)
Writes: fig_overall_objective.pdf, fig_overall_objective.png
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
        'font.size': 10.0,
        'axes.labelsize': 11.0,
        'axes.labelweight': 'bold',
        'axes.titlesize': 11.0,
        'axes.titleweight': 'bold',
        'axes.linewidth': 1.25,
        'axes.edgecolor': '#000000',
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'xtick.top': True,
        'ytick.right': True,
        'xtick.major.size': 4.5,
        'ytick.major.size': 4.5,
        'xtick.minor.size': 2.3,
        'ytick.minor.size': 2.3,
        'xtick.labelsize': 9.5,
        'ytick.labelsize': 9.5,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.06,
    })


def main() -> None:
    configure_style()
    df = pd.read_csv(HERE / 'DynaOrch_5_2_Objective_CI95.csv')
    df_text = df[df['cohort'] == 'common_text'].set_index('method')
    df_dec = df[df['cohort'] == 'gsm8k_decomp'].set_index('method')

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.6, 3.85), gridspec_kw={'width_ratios': [1.42, 1.0]}
    )
    plt.subplots_adjust(wspace=0.28, left=0.09, right=0.98, top=0.88, bottom=0.15)

    # Panel (a): Common text cohort (Eq. 5 objective vs. DV constraint)
    ax1.axvspan(11.5, 20.0, color='#E9F7EF', alpha=0.70, zorder=0)
    ax1.axvspan(20.0, 34.5, color='#F4F6F7', alpha=0.65, zorder=0)
    ax1.axvline(20.0, color='#222222', linestyle='--', linewidth=1.2, zorder=2)

    ax1.text(12.1, 0.960, r'Feasible ($\mathrm{DV} \leq 20\%$)', fontsize=8.4, fontweight='bold', color='#1E8449', ha='left', va='top')
    ax1.text(20.5, 0.960, r'Violates $\delta_{\mathrm{dl}}=20\%$', fontsize=8.4, fontweight='bold', color='#555555', ha='left', va='top')

    specs = [
        ('DynaOrch fast path', '#C0392B', 'o', 7.8, 'DynaOrch', (-2.8, +0.025), 'center'),
        ('Online LP (adapted)', '#2E8B57', '^', 6.5, 'Online LP', (+2.2, +0.036), 'left'),
        ('Analytic queue-aware', '#1F4E79', 's', 6.2, 'Analytic', (+3.8, -0.004), 'left'),
        ('IRT-Router', '#7F5539', 'P', 6.5, 'IRT-Router', (-1.6, +0.048), 'center'),
        ('MixLLM', '#E67E22', 'v', 6.5, 'MixLLM', (+2.0, -0.040), 'left'),
        ('BEST-Route', '#6C3483', 'D', 5.8, 'BEST-Route', (+2.4, -0.015), 'left'),
        ('Least-loaded', '#7F8C8D', 'X', 6.8, 'Least-loaded', (+0.8, +0.058), 'left'),
    ]

    for method, col, mk, ms, short_name, (dx, dy), ha in specs:
        row = df_text.loc[method]
        x = float(row['dv_pct'])
        y = float(row['u_mean'])
        hw = float(row['u_cm_ci95_hw'])
        lbl = f'{short_name}\n({y:.4f})'
        is_dyna = method == 'DynaOrch fast path'
        ax1.errorbar(
            x, y, yerr=hw, fmt=mk, color=col, markerfacecolor=col,
            markeredgecolor='#000000', markeredgewidth=0.85 if is_dyna else 0.7,
            markersize=ms, elinewidth=1.4, capsize=3.2, capthick=1.1,
            zorder=6 if is_dyna else 4,
        )
        ax1.annotate(
            lbl,
            xy=(x, y),
            xytext=(x + dx, y + dy),
            ha=ha,
            va='center',
            fontsize=8.0 if not is_dyna else 8.4,
            fontweight='bold' if is_dyna else 'normal',
            color=col if not is_dyna else '#A93226',
            arrowprops=dict(arrowstyle='-', color=col, lw=0.85, shrinkA=1, shrinkB=4),
            zorder=7,
        )

    ax1.set_xlim(11.5, 34.5)
    ax1.set_ylim(0.54, 0.98)
    ax1.set_xlabel('Deadline Violation Rate, DV (%)')
    ax1.set_ylabel(r'Empirical Eq. (5) Objective, $\overline{U}$')
    ax1.set_title('(a) Common text: objective vs. DV', loc='left', pad=6)
    ax1.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax1.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax1.grid(True, linestyle='--', linewidth=0.5, color='#CCCCCC', alpha=0.6)

    # Panel (b): GSM8K decomposition cohort
    dec_order = [
        ('HybridFlow', 'HybridFlow', '#7F8C8D'),
        ('Analytic queue-aware', 'Analytic', '#1F4E79'),
        ('DynaOrch fast path', 'DynaOrch', '#C0392B'),
    ]
    xs = np.arange(len(dec_order), dtype=float)
    vals = [float(df_dec.loc[m, 'u_mean']) for m, _, _ in dec_order]
    hws = [float(df_dec.loc[m, 'u_cm_ci95_hw']) for m, _, _ in dec_order]
    cols = [c for _, _, c in dec_order]
    lbls = [l for _, l, _ in dec_order]
    n_dec = int(round(float(df_dec['n'].iloc[0])))

    ax2.bar(xs, vals, width=0.56, color=cols, edgecolor='#000000', linewidth=1.0, zorder=3)
    ax2.errorbar(
        xs, vals, yerr=hws, fmt='none', ecolor='#000000', elinewidth=1.35,
        capsize=4.0, capthick=1.1, zorder=5,
    )
    for idx_b, (v, hw) in enumerate(zip(vals, hws)):
        ax2.text(
            xs[idx_b], v + hw + 0.025, f'{v:.4f}',
            ha='center', va='bottom', fontsize=8.8, fontweight='bold',
            color='#A93226' if idx_b == 2 else '#222222',
        )

    ax2.set_xticks(xs)
    ax2.set_xticklabels(lbls, fontsize=9.2, fontweight='bold')
    ax2.set_ylim(0.0, max(1.07, max(v + hw for v, hw in zip(vals, hws)) + 0.12))
    ax2.set_ylabel(r'Empirical Eq. (5) Objective, $\overline{U}$')
    ax2.set_xlabel(f'Router (GSM8K Decomp., n={n_dec})')
    ax2.set_title('(b) Decomposition cohort', loc='left', pad=6)
    ax2.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax2.grid(axis='y', linestyle='--', linewidth=0.5, color='#CCCCCC', alpha=0.6)

    for ext in ('pdf', 'png'):
        kwargs = {'dpi': 300} if ext == 'png' else {}
        fig.savefig(HERE / f'fig_overall_objective.{ext}', **kwargs)
    plt.close(fig)
    print(f'Saved {HERE / "fig_overall_objective.pdf"} and .png')


if __name__ == '__main__':
    main()
