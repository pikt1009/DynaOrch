#!/usr/bin/env python3
"""Figure 5 (fig:holdout): Held-out closed-loop policy comparison and paired differences.

Reads:  closed_mean.csv, closed_effects.csv (in the same folder as this script)
Writes: fig_holdout_policies.pdf, fig_holdout_policies.png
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
    'font.size': 8.8,
    'axes.titlesize': 9.8,
    'axes.titleweight': 'bold',
    'axes.labelsize': 9.0,
    'axes.labelweight': 'bold',
    'xtick.labelsize': 8.2,
    'ytick.labelsize': 8.2,
    'legend.fontsize': 7.8,
    'axes.linewidth': 0.9,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.top': False,
    'ytick.right': False,
    'grid.color': '#CBD5E1',
    'grid.linewidth': 0.6,
    'grid.linestyle': '--',
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,
})

C_BLUE = '#0072B2'
C_VERM = '#D55E00'
C_ORNG = '#E69F00'
C_DARK = '#111827'


def fmt_signed(val: float) -> str:
    s = f'{val:+.2f}'
    return s.replace('-', '\u2212')


def main() -> None:
    cm = pd.read_csv(HERE / 'closed_mean.csv', dtype={'rho': str})
    ce = pd.read_csv(HERE / 'closed_effects.csv')

    load_rhos = ['0.6', '0.9', '1.2']
    x_load = np.array([0.0, 1.0, 2.0])
    x_pool = 3.1

    arms = [
        ('paper_RSSM', 'DynaOrch', C_BLUE, 'o', '-'),
        ('ref_Analytic', 'Analytic queue-aware', C_VERM, 'D', '-.'),
        ('ref_OnlineLP', 'Online LP', C_ORNG, 'v', '--'),
    ]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.15, 2.95), gridspec_kw={'width_ratios': [1.10, 1.12]}
    )
    fig.subplots_adjust(wspace=0.40)

    all_ot = []
    for arm, label, col, mk, ls in arms:
        sub = cm[cm['arm'] == arm].set_index('rho')
        y_load = sub.loc[load_rhos, 'OT'].astype(float).to_numpy()
        y_pool = float(sub.loc['all', 'OT'])
        all_ot.extend(y_load.tolist() + [y_pool])
        ax1.plot(
            x_load, y_load, color=col, marker=mk, linestyle=ls,
            markersize=5.2, linewidth=1.6, label=label, zorder=4,
        )
        ax1.plot(
            [x_pool], [y_pool], color=col, marker=mk, linestyle='None',
            markersize=5.6, zorder=4,
        )

    ax1.axvline(2.55, color='#94A3B8', linestyle='--', linewidth=0.9, zorder=1)
    y_min = min(45.0, np.floor((min(all_ot) - 2.0) / 5.0) * 5.0)
    y_max = max(65.0, np.ceil((max(all_ot) + 2.0) / 5.0) * 5.0)
    ax1.set_ylim(y_min, y_max)
    ax1.set_xlim(-0.28, 3.45)
    ax1.set_xticks([0.0, 1.0, 2.0, x_pool])
    ax1.set_xticklabels(['0.6', '0.9', '1.2', 'Pooled'])
    ax1.set_xlabel(r'Offered load ($\rho$)')
    ax1.set_ylabel('On-time correctness (%)')
    ax1.set_title('(a) Historical holdout', pad=8)
    ax1.grid(axis='y', alpha=0.85)
    ax1.legend(loc='lower left', frameon=False, handlelength=2.1, labelspacing=0.35)

    contrasts = [
        ('paper_RSSM', 'ref_OnlineLP', 'OT', r'$\mathbf{\Delta OT}$ vs.' + '\nOnline LP'),
        ('paper_RSSM', 'ref_Analytic', 'OT', r'$\mathbf{\Delta OT}$ vs.' + '\nAnalytic'),
        ('paper_RSSM', 'ref_Analytic', 'DV', r'$\mathbf{\Delta DV}$ vs.' + '\nAnalytic'),
        ('paper_RSSM', 'ref_OnlineLP', 'DV', r'$\mathbf{\Delta DV}$ vs.' + '\nOnline LP'),
    ]
    ys = np.arange(len(contrasts), dtype=float)[::-1]
    ax2.axvline(0.0, color=C_DARK, linewidth=1.1, linestyle='--', zorder=2)

    xs_all = []
    for idx, (arm, ctrl, met, _lbl) in enumerate(contrasts):
        yi = ys[idx]
        rp = ce[(ce['arm'] == arm) & (ce['control'] == ctrl) & (ce['metric'] == met) & (ce['cluster'] == 'problem')].iloc[0]
        re_ = ce[(ce['arm'] == arm) & (ce['control'] == ctrl) & (ce['metric'] == met) & (ce['cluster'] == 'episode')].iloc[0]
        d_p, lo_p, hi_p = float(rp['delta']), float(rp['lo']), float(rp['hi'])
        d_e, lo_e, hi_e = float(re_['delta']), float(re_['lo']), float(re_['hi'])
        xs_all.extend([lo_p, hi_p, lo_e, hi_e])

        ax2.errorbar(
            d_p, yi + 0.14, xerr=[[d_p - lo_p], [hi_p - d_p]],
            fmt='o', color=C_BLUE, markersize=4.6, capsize=2.8, capthick=1.1, linewidth=1.45,
            label='Problem' if idx == 0 else None, zorder=4,
        )
        ax2.errorbar(
            d_e, yi - 0.14, xerr=[[d_e - lo_e], [hi_e - d_e]],
            fmt='s', color=C_VERM, markersize=4.2, capsize=2.8, capthick=1.1, linewidth=1.45,
            label='Episode' if idx == 0 else None, zorder=4,
        )

        txt = fmt_signed(d_p)
        if d_p >= 0:
            ax2.text(max(hi_p, hi_e) + 0.45, yi, txt, va='center', ha='left', fontsize=8.0, color=C_DARK)
        else:
            ax2.text(min(lo_p, lo_e) - 0.45, yi, txt, va='center', ha='right', fontsize=8.0, color=C_DARK)

    xlim_lo = min(-12.0, min(xs_all) - 2.6)
    xlim_hi = max(10.0, max(xs_all) + 2.8)
    ax2.set_xlim(xlim_lo, xlim_hi)
    ax2.set_ylim(-0.55, 3.55)
    ax2.set_yticks(ys)
    ax2.set_yticklabels([c[3] for c in contrasts], fontsize=8.1)
    ax2.set_xlabel(r'$\Delta$OT or $\Delta$DV (pp, 95% CI)')
    ax2.set_title('(b) Paired policy differences', pad=8)
    ax2.grid(axis='x', alpha=0.85)
    ax2.legend(loc='lower right', frameon=False, handletextpad=0.5, labelspacing=0.35)

    for ext in ('pdf', 'png'):
        kwargs = {'dpi': 300} if ext == 'png' else {}
        fig.savefig(HERE / f'fig_holdout_policies.{ext}', **kwargs)
    plt.close(fig)
    print(f'Saved {HERE / "fig_holdout_policies.pdf"} and .png')


if __name__ == '__main__':
    main()
