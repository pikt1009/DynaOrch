#!/usr/bin/env python3
"""Figure 12 (fig:factorial): Quantized 16 GiB pool & pure lookahead interaction.

Reads:  factorial_traces.csv, factorial_effects.csv (in the same folder as this script)
Writes: fig_factorial_interaction_corner.pdf, fig_factorial_interaction_corner.png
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
C_ORNG = '#E69F00'
C_GRAY = '#6E7781'
C_DARK = '#24292F'


def main() -> None:
    ft = pd.read_csv(HERE / 'factorial_traces.csv')
    fe = pd.read_csv(HERE / 'factorial_effects.csv')

    n_rep = int(ft[(ft['cohort'] == 'replication') & (ft['router'] == 'Lookahead') & (ft['mode'] == 'Quant-CostAware')].shape[0])
    n_new = int(ft[(ft['cohort'] == 'new') & (ft['router'] == 'Lookahead') & (ft['mode'] == 'Quant-CostAware')].shape[0])
    cohorts = [('replication', f'Replication\n($n={n_rep}$)'), ('new', f'New traces\n($n={n_new}$)')]
    combos = [
        ('H1risk', 'Quant-CostAware', 'H1-risk + Quant-CA', C_ORNG),
        ('Myopic', 'Quant-CostAware', 'Myopic + Quant-CA', C_VERM),
        ('Lookahead', 'Quant-CostAware', 'Lookahead + Quant-CA', C_BLUE),
    ]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.1, 2.7), gridspec_kw={'width_ratios': [1.15, 1.0]}
    )
    fig.subplots_adjust(wspace=0.45)

    x = np.arange(len(cohorts))
    w = 0.24
    for j, (rt, md, lbl, col) in enumerate(combos):
        vals, lo_e, hi_e = [], [], []
        for ck, _ in cohorts:
            arr = ft[(ft['cohort'] == ck) & (ft['router'] == rt) & (ft['mode'] == md)]['post_ot_pct'].astype(float).to_numpy()
            m = float(arr.mean())
            se = float(arr.std(ddof=1) / np.sqrt(len(arr)))
            vals.append(m)
            lo_e.append(1.96 * se)
            hi_e.append(1.96 * se)
        pos = x + (j - 1) * w
        bars = ax1.bar(
            pos, vals, width=w * 0.92, color=col, edgecolor='white', linewidth=0.6,
            yerr=[lo_e, hi_e], capsize=2.2, error_kw={'elinewidth': 0.9, 'ecolor': C_DARK}, label=lbl,
        )
        for b, v, he in zip(bars, vals, hi_e):
            ax1.text(b.get_x() + b.get_width() / 2, v + he + 1.1, f'{v:.1f}', ha='center', va='bottom', fontsize=6.4)

    fix_rep = float(ft[(ft['cohort'] == 'replication') & (ft['mode'] == 'Fixed')]['post_ot_pct'].mean())
    fix_new = float(ft[(ft['cohort'] == 'new') & (ft['mode'] == 'Fixed')]['post_ot_pct'].mean())
    ax1.axhline(fix_rep, color=C_GRAY, linestyle=':', linewidth=0.9, xmax=0.48)
    ax1.axhline(fix_new, color=C_GRAY, linestyle=':', linewidth=0.9, xmin=0.52)
    ax1.text(
        0, fix_rep + 2.2, f'Fixed: {fix_rep:.1f}%', ha='center', fontsize=6.2, color=C_DARK,
        bbox=dict(facecolor='white', alpha=0.90, edgecolor='#D0D7DE', linewidth=0.5, pad=1.4),
    )
    ax1.text(
        1, fix_new + 2.2, f'Fixed: {fix_new:.1f}%', ha='center', fontsize=6.2, color=C_DARK,
        bbox=dict(facecolor='white', alpha=0.90, edgecolor='#D0D7DE', linewidth=0.5, pad=1.4),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels([c[1] for c in cohorts])
    ax1.set_ylabel('Post-drift OT (%)')
    ax1.set_ylim(0, 96)
    ax1.grid(axis='y', alpha=0.8)
    ax1.set_title('(a) Quantized $16$ GiB pool (shared estimator)')
    # Upper-left corner legend matching the compiled paper figure (fig_factorial_interaction_corner.pdf)
    ax1.legend(
        loc='upper left', frameon=True, facecolor='white',
        framealpha=0.94, edgecolor='#D0D7DE', fontsize=6.4,
    )

    items = [
        ('new', 'H1risk', 'post_ot_pct', 'New: vs. H1-risk'),
        ('replication', 'H1risk', 'post_ot_pct', 'Rep.: vs. H1-risk'),
        ('new', 'Myopic', 'post_ot_pct', 'New: vs. Myopic'),
        ('replication', 'Myopic', 'post_ot_pct', 'Rep.: vs. Myopic'),
    ]
    y = np.arange(len(items))[::-1]
    ax2.axvline(0.0, color=C_DARK, linestyle='--', linewidth=0.9)
    hi_all = []
    for i, (ck, ctrl, met, _lbl) in enumerate(items):
        r = fe[(fe['cohort'] == ck) & (fe['control'] == ctrl) & (fe['metric'] == met)].iloc[0]
        m, lo, hi = float(r['mean']), float(r['lo']), float(r['hi'])
        hi_all.append(hi)
        col = C_BLUE if ctrl == 'Myopic' else C_TEAL
        ax2.errorbar(
            m, y[i], xerr=[[m - lo], [hi - m]],
            fmt='o', color=col, markersize=4.8, capsize=3.0, linewidth=1.4,
        )
        ax2.text(
            hi + 0.22, y[i], f"{m:+.2f} pp\n({int(r['positive'])}/{int(r['negative'])})",
            va='center', ha='left', fontsize=6.2, color=C_DARK,
        )

    ax2.set_yticks(y)
    ax2.set_yticklabels([it[3] for it in items])
    ax2.set_xlabel(r'Paired $\Delta_{\mathrm{int}}$ Post-drift OT (pp, 95% CI)')
    ax2.set_xlim(-0.5, max(11.8, max(hi_all) + 3.2))
    ax2.set_ylim(-0.55, 3.60)
    ax2.grid(axis='x', alpha=0.8)
    ax2.set_title('(b) Pure lookahead interaction (win/loss)')

    for ext in ('pdf', 'png'):
        kwargs = {'dpi': 260} if ext == 'png' else {}
        fig.savefig(HERE / f'fig_factorial_interaction_corner.{ext}', **kwargs)
    plt.close(fig)
    print(f'Saved {HERE / "fig_factorial_interaction_corner.pdf"} and .png')


if __name__ == '__main__':
    main()
