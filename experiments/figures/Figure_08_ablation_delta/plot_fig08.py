#!/usr/bin/env python3
"""Figure 8 (fig:ablation-delta): Paired ablation effect (OT pp) and controller overhead (ms).

Reads:  DynaOrch_4_3_Ablation_CI95.csv (in the same folder as this script)
Writes: fig_ablation_delta.pdf, fig_ablation_delta.png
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
        'xtick.labelsize': 10.0,
        'ytick.labelsize': 10.0,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.06,
    })


def main() -> None:
    configure_style()
    df = pd.read_csv(HERE / 'DynaOrch_4_3_Ablation_CI95.csv')
    full_row = df.loc[df['variant'] == 'DynaOrch-Full'].iloc[0]
    full_ms = float(full_row['mean_decision_ms'])
    full_cvar = float(full_row['cvar95_s'])

    sub = df[df['delta_pp'].notna()].copy()
    sub['short'] = sub['variant'].str.replace('DynaOrch-', '', regex=False)
    sub = sub.iloc[::-1].reset_index(drop=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 4.6), sharey=True)
    plt.subplots_adjust(wspace=0.14, left=0.22, right=0.98, top=0.87, bottom=0.13)

    y = np.arange(len(sub))
    deltas = sub['delta_pp'].astype(float).to_numpy()
    d_lo = deltas - sub['delta_ci95_low'].astype(float).to_numpy()
    d_hi = sub['delta_ci95_high'].astype(float).to_numpy() - deltas

    ax1.axvline(0.0, color='#222222', linestyle='-', linewidth=1.1, zorder=2)
    for idx_r in range(len(sub)):
        d = deltas[idx_r]
        short = str(sub.loc[idx_r, 'short'])
        col = '#C0392B' if d < -0.05 else ('#1F4E79' if d > 0.05 else '#7F8C8D')
        ax1.errorbar(
            d, y[idx_r], xerr=[[d_lo[idx_r]], [d_hi[idx_r]]],
            fmt='o', color=col, markerfacecolor=col, markeredgecolor='#000000', markeredgewidth=0.75,
            markersize=6.2, elinewidth=1.4, capsize=3.2, capthick=1.1, zorder=4,
        )
        if d < 0:
            ax1.text(
                d - d_lo[idx_r] - 0.16, y[idx_r], f'{d:+.2f}',
                va='center', ha='right', fontsize=8.3, fontweight='bold', color=col,
            )
        else:
            extra = ''
            if short == 'NoCVaR':
                dv = float(sub.loc[idx_r, 'deadline_violation_pct'])
                extra = f' (DV {dv:.2f}%)'
            elif short == 'NoResidual':
                dcvar = float(sub.loc[idx_r, 'cvar95_s']) - full_cvar
                extra = f' (CVaR {dcvar:+.2f}s)'
            ax1.text(
                d + d_hi[idx_r] + 0.28, y[idx_r], f'{d:+.2f}{extra}',
                va='center', ha='left', fontsize=7.9, fontweight='bold', color=col,
            )

    ax1.set_yticks(y)
    ax1.set_yticklabels(sub['short'], fontsize=9.2, fontweight='bold')
    ax1.set_xlim(min(-6.8, float(np.min(deltas - d_lo)) - 1.8), max(8.8, float(np.max(deltas + d_hi)) + 6.0))
    ax1.set_xlabel(r'$\Delta$ OT (pp, 95% paired CI)')
    ax1.set_title('(a) Paired ablation effect', loc='left', pad=6)
    ax1.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax1.grid(axis='x', linestyle='--', linewidth=0.55, color='#CCCCCC', alpha=0.65)

    ms = sub['mean_decision_ms'].astype(float).to_numpy()
    ms_lo = ms - sub['decision_ms_ci95_low'].astype(float).to_numpy()
    ms_hi = sub['decision_ms_ci95_high'].astype(float).to_numpy() - ms
    ax2.axvline(full_ms, color='#C0392B', linestyle='--', linewidth=1.2, zorder=2, label=f'Full ({full_ms:.2f} ms)')
    for idx_r in range(len(sub)):
        ax2.errorbar(
            ms[idx_r], y[idx_r], xerr=[[ms_lo[idx_r]], [ms_hi[idx_r]]],
            fmt='s', color='#1E8449', markerfacecolor='#2E8B57', markeredgecolor='#000000', markeredgewidth=0.75,
            markersize=5.8, elinewidth=1.4, capsize=3.0, capthick=1.1, zorder=4,
        )
        ax2.text(
            ms[idx_r] + ms_hi[idx_r] + 0.18, y[idx_r], f'{ms[idx_r]:.2f}',
            va='center', ha='left', fontsize=8.3,
        )

    ax2.set_xlim(min(4.8, float(np.min(ms - ms_lo)) - 0.8), max(11.4, float(np.max(ms + ms_hi)) + 1.3))
    ax2.set_xlabel('Decision Time (ms, 95% CI)')
    ax2.set_title('(b) Controller overhead', loc='left', pad=6)
    ax2.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax2.grid(axis='x', linestyle='--', linewidth=0.55, color='#CCCCCC', alpha=0.65)
    ax2.legend(loc='upper right', bbox_to_anchor=(1.0, 1.14), fontsize=8.6, frameon=True, edgecolor='#BBBBBB')

    for ext in ('pdf', 'png'):
        kwargs = {'dpi': 300} if ext == 'png' else {}
        fig.savefig(HERE / f'fig_ablation_delta.{ext}', **kwargs)
    plt.close(fig)
    print(f'Saved {HERE / "fig_ablation_delta.pdf"} and .png')


if __name__ == '__main__':
    main()
