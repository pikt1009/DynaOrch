#!/usr/bin/env python3
"""Figure 9 (fig:shortlist-regret): Shortlist regret comparison (Analytic vs. RSSM).

Pure matplotlib implementation (no reportlab or pdftoppm required).
Reads:  e1_summary.csv (in the same folder as this script)
Writes: fig_shortlist_regret.pdf, fig_shortlist_regret.png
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
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'DejaVu Sans'],
    'mathtext.fontset': 'stixsans',
    'font.size': 8.2,
    'axes.labelsize': 8.8,
    'axes.labelweight': 'bold',
    'xtick.labelsize': 8.0,
    'ytick.labelsize': 7.8,
    'axes.linewidth': 0.9,
    'axes.edgecolor': '#111111',
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.top': True,
    'ytick.right': True,
    'xtick.major.size': 3.5,
    'ytick.major.size': 3.5,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,
})

C_NAVY = '#1F4E79'
C_RED  = '#B2182B'


def main() -> None:
    df = pd.read_csv(HERE / 'e1_summary.csv')
    sub = df[(df['domain'] == 'shortlist') & (df['metric'] == 'U4')].copy()

    samples = ['original', 'validation', 'exploratory']
    labels = ['Common text', 'Validation', 'Validation (tuned)']

    ana_vals, rssm_vals = [], []
    for s in samples:
        ra = sub[(sub['sample'] == s) & (sub['method'] == 'Analytic')]['regret'].iloc[0]
        rr = sub[(sub['sample'] == s) & (sub['method'] == 'RSSM')]['regret'].iloc[0]
        ana_vals.append(float(ra) * 1000.0)
        rssm_vals.append(float(rr) * 1000.0)

    fig, ax = plt.subplots(figsize=(5.4, 2.55))
    x = np.arange(len(samples), dtype=float)
    bw = 0.255
    gap = 0.02

    b_ana = ax.bar(
        x - (bw / 2 + gap / 2), ana_vals, width=bw, color=C_NAVY,
        edgecolor='#111111', linewidth=0.85, label='Analytic predictor', zorder=3,
    )
    b_rssm = ax.bar(
        x + (bw / 2 + gap / 2), rssm_vals, width=bw, color=C_RED,
        edgecolor='#111111', linewidth=0.85, label='RSSM', zorder=3,
    )

    for b, v in zip(b_ana, ana_vals):
        ax.text(
            b.get_x() + b.get_width() / 2, v + 1.4, f'{v:.2f}',
            ha='center', va='bottom', fontsize=8.0, fontweight='bold', color=C_NAVY,
            bbox=dict(facecolor='white', edgecolor='none', pad=0.6), zorder=5,
        )
    for b, v in zip(b_rssm, rssm_vals):
        ax.text(
            b.get_x() + b.get_width() / 2, v + 1.4, f'{v:.2f}',
            ha='center', va='bottom', fontsize=8.0, fontweight='bold', color=C_RED,
            bbox=dict(facecolor='white', edgecolor='none', pad=0.6), zorder=5,
        )

    y_top = max(60.0, np.ceil((max(ana_vals + rssm_vals) + 12.0) / 10.0) * 10.0)
    ax.set_ylim(0.0, y_top)
    ax.set_yticks(np.arange(0, y_top + 0.1, 10))
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontweight='bold')
    ax.set_ylabel(r'Mean regret ($\times 10^{-3}$)')
    ax.set_xlim(-0.55, 2.55)
    ax.grid(axis='y', linestyle='--', linewidth=0.55, color='#ADADAD', alpha=0.85, zorder=1)
    ax.legend(
        loc='upper right', ncol=2, frameon=True, facecolor='white',
        edgecolor='#999999', fontsize=7.8, columnspacing=1.1, handlelength=1.1,
    )

    for ext in ('pdf', 'png'):
        kwargs = {'dpi': 300} if ext == 'png' else {}
        fig.savefig(HERE / f'fig_shortlist_regret.{ext}', **kwargs)
    plt.close(fig)
    print(f'Saved {HERE / "fig_shortlist_regret.pdf"} and .png')


if __name__ == '__main__':
    main()
