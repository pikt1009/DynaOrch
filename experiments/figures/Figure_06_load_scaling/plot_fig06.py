#!/usr/bin/env python3
"""Figure 6 (fig:load-scaling): Offered-load scaling and overall performance (95% CI).

Reads:  DynaOrch_4_2_Load_CI95.csv (in the same folder as this script)
Writes: fig_load_full_ci.pdf, fig_load_full_ci.png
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
        'font.size': 9.8,
        'axes.labelsize': 10.6,
        'axes.labelweight': 'bold',
        'axes.titlesize': 10.8,
        'axes.titleweight': 'bold',
        'axes.linewidth': 1.1,
        'axes.edgecolor': '#111827',
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'xtick.top': True,
        'ytick.right': True,
        'xtick.major.size': 4.0,
        'ytick.major.size': 4.0,
        'xtick.minor.size': 2.0,
        'ytick.minor.size': 2.0,
        'xtick.labelsize': 9.2,
        'ytick.labelsize': 9.2,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.06,
    })


def main() -> None:
    configure_style()
    df = pd.read_csv(HERE / 'DynaOrch_4_2_Load_CI95.csv', dtype={'rho': str})
    rhos = ['0.6', '0.9', '1.2', 'all']
    methods = [
        ('DynaOrch fast path', '#D62728', 'o', 'DynaOrch'),
        ('Analytic queue-aware', '#1F4E79', 's', 'Analytic'),
        ('Online LP (adapted)', '#2E8B57', '^', 'Online LP'),
        ('MixLLM', '#E67E22', 'v', 'MixLLM'),
        ('BEST-Route', '#6C3483', 'D', 'BEST-Route'),
        ('IRT-Router', '#7F5539', 'P', 'IRT-Router'),
        ('Least-loaded', '#7F8C8D', 'X', 'Least-loaded'),
    ]
    offsets = np.linspace(-0.29, 0.29, len(methods))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.2, 6.0), sharex=True)
    plt.subplots_adjust(hspace=0.25, left=0.10, right=0.98, top=0.87, bottom=0.10)

    x_base = np.arange(len(rhos), dtype=float)
    handles = []
    max_p95_hi = 0.0
    for idx_m, (m_full, col, mk, m_short) in enumerate(methods):
        sub = df[df['method'] == m_full].set_index('rho').loc[rhos]
        xs = x_base + offsets[idx_m]

        ot = sub['ot_pct'].astype(float).to_numpy()
        ot_err = np.vstack([
            ot - sub['ot_ci95_low'].astype(float).to_numpy(),
            sub['ot_ci95_high'].astype(float).to_numpy() - ot,
        ])
        h = ax1.errorbar(
            xs, ot, yerr=ot_err, fmt=mk, color=col, markerfacecolor=col,
            markeredgecolor='#000000', markeredgewidth=0.75,
            markersize=6.2 if idx_m == 0 else 5.5,
            elinewidth=1.4, capsize=3.0, capthick=1.1,
            zorder=5 if idx_m == 0 else 3, label=m_short,
        )
        handles.append(h)

        p95 = sub['p95_s'].astype(float).to_numpy()
        p95_hi = sub['p95_ci95_high'].astype(float).to_numpy()
        max_p95_hi = max(max_p95_hi, float(np.max(p95_hi)))
        p95_err = np.vstack([
            p95 - sub['p95_ci95_low'].astype(float).to_numpy(),
            p95_hi - p95,
        ])
        ax2.errorbar(
            xs, p95, yerr=p95_err, fmt=mk, color=col, markerfacecolor=col,
            markeredgecolor='#000000', markeredgewidth=0.75,
            markersize=6.2 if idx_m == 0 else 5.5,
            elinewidth=1.4, capsize=3.0, capthick=1.1,
            zorder=5 if idx_m == 0 else 3,
        )

    ax1.axvline(2.5, color='#6B7280', linestyle=':', linewidth=1.1, zorder=1)
    ax2.axvline(2.5, color='#6B7280', linestyle=':', linewidth=1.1, zorder=1)
    ax1.set_ylim(38.0, 87.5)
    ax1.set_ylabel('OT (%)')
    ax1.set_title('(a) On-time correctness', loc='left', pad=7)
    ax1.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax1.grid(axis='y', linestyle='--', linewidth=0.55, color='#CBD5E1', alpha=0.8)

    ax2.axhline(15.0, color='#111827', linestyle='--', linewidth=1.2, zorder=2)
    ax2.text(3.42, 15.6, 'Deadline (15 s)', ha='right', va='bottom', fontsize=8.8, fontweight='bold', color='#111827')
    ax2.set_ylim(13.5, max(46.5, max_p95_hi + 3.0))
    ax2.set_ylabel('P95 latency (s)')
    ax2.set_xlabel(r'Offered load $\rho$ (arrivals)')
    ax2.set_title('(b) End-to-end P95 latency', loc='left', pad=7)

    # Build x-tick labels dynamically from CSV sample counts n
    n_map = {}
    for r in rhos:
        n_vals = df.loc[df['rho'] == r, 'n']
        n_map[r] = int(round(float(n_vals.iloc[0]))) if len(n_vals) else 0
    xt_labels = [
        f'0.6 ({n_map["0.6"]})',
        f'0.9 ({n_map["0.9"]})',
        f'1.2 ({n_map["1.2"]})',
        f'Overall ({n_map["all"]})',
    ]
    ax2.set_xticks(x_base)
    ax2.set_xticklabels(xt_labels, fontweight='bold', fontsize=9.4)
    ax2.set_xlim(-0.48, 3.48)
    ax2.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax2.grid(axis='y', linestyle='--', linewidth=0.55, color='#CBD5E1', alpha=0.8)

    fig.legend(
        handles=handles,
        loc='upper center',
        bbox_to_anchor=(0.53, 0.99),
        ncol=4,
        fontsize=9.2,
        frameon=False,
        columnspacing=2.0,
        handletextpad=0.35,
    )

    for ext in ('pdf', 'png'):
        kwargs = {'dpi': 300} if ext == 'png' else {}
        fig.savefig(HERE / f'fig_load_full_ci.{ext}', **kwargs)
    plt.close(fig)
    print(f'Saved {HERE / "fig_load_full_ci.pdf"} and .png')


if __name__ == '__main__':
    main()
