#!/usr/bin/env python3
r"""
Generate 5 publication-grade vector PDF figures (and 260 DPI preview PNGs)
from strictly verified experimental data in F:\特刊\dynaorch_final_20261220\data\.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

DATA = Path(r'F:\特刊\dynaorch_final_20261220\data')
OUT = Path(r'F:\特刊\dynaorch_final_20261220\figures')
OUT.mkdir(parents=True, exist_ok=True)

# Clean IEEE/SPE/OriginPro typography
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

# Okabe-Ito colorblind-safe palette
C_BLUE = '#0072B2'
C_VERM = '#D55E00'
C_TEAL = '#009E73'
C_ORNG = '#E69F00'
C_PURP = '#884EA0'
C_SKY  = '#56B4E9'
C_GRAY = '#6E7781'
C_DARK = '#24292F'


def save_fig(fig, stem: str) -> None:
    fig.savefig(OUT / f'{stem}.pdf')
    fig.savefig(OUT / f'{stem}.png', dpi=260)
    plt.close(fig)
    print(f'Saved {stem}.pdf / .png')


def fig1_holdout_closed_loop() -> None:
    cm = pd.read_csv(DATA / 'closed_mean.csv')
    ce = pd.read_csv(DATA / 'closed_effects.csv')

    rhos = ['0.6', '0.9', '1.2', 'all']
    x_labels = [r'$\rho=0.6$', r'$\rho=0.9$', r'$\rho=1.2$', 'Pooled\n($n=5{,}457$)']
    arms = [
        ('paper_RSSM', 'DynaOrch (World Model)', C_BLUE, 'o', '-'),
        ('ref_Analytic', 'Analytic (w/o WM)', C_VERM, 'D', '-.'),
        ('ref_OnlineLP', 'Online LP', C_ORNG, 'v', '--'),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.75), gridspec_kw={'width_ratios': [1.18, 1.05]})
    fig.subplots_adjust(wspace=0.40)

    x = np.arange(len(rhos))
    for arm, label, col, mk, ls in arms:
        sub = cm[cm['arm'] == arm].set_index('rho').loc[rhos]
        ax1.plot(x, sub['OT'].values, color=col, marker=mk, linestyle=ls,
                 markersize=4.5, linewidth=1.45, label=label)
    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels)
    ax1.set_ylabel('On-time correctness (%)')
    ax1.set_ylim(45.0, 64.8)
    ax1.grid(axis='y', alpha=0.8)
    ax1.set_title('(a) Held-out closed-loop OT (%)')
    ax1.legend(loc='lower left', frameon=True, facecolor='white', framealpha=0.92,
               edgecolor='#D0D7DE', ncol=1, handlelength=1.9)

    # Panel (b): world-model ablation paired delta OT & DV (pp) with clustered 95% CIs
    contrasts = [
        ('paper_RSSM', 'ref_OnlineLP', 'OT', r'$\Delta$OT vs.' + '\nOnline LP'),
        ('paper_RSSM', 'ref_Analytic', 'OT', r'$\Delta$OT vs.' + '\nAnalytic (w/o WM)'),
        ('paper_RSSM', 'ref_Analytic', 'DV', r'$\Delta$DV vs.' + '\nAnalytic (w/o WM)'),
        ('paper_RSSM', 'ref_OnlineLP', 'DV', r'$\Delta$DV vs.' + '\nOnline LP'),
    ]
    y = np.arange(len(contrasts))[::-1]
    ax2.axvline(0.0, color=C_DARK, linewidth=0.9, linestyle='--', zorder=1)
    for idx, (arm, ctrl, met, lbl) in enumerate(contrasts):
        yi = y[idx]
        rp = ce[(ce['arm'] == arm) & (ce['control'] == ctrl) & (ce['metric'] == met) & (ce['cluster'] == 'problem')].iloc[0]
        re_ = ce[(ce['arm'] == arm) & (ce['control'] == ctrl) & (ce['metric'] == met) & (ce['cluster'] == 'episode')].iloc[0]
        ax2.errorbar(rp['delta'], yi + 0.13, xerr=[[rp['delta'] - rp['lo']], [rp['hi'] - rp['delta']]],
                     fmt='o', color=C_BLUE, markersize=4.2, capsize=2.5, linewidth=1.3,
                     label='Problem CI ($n=1{,}819$)' if idx == 0 else None)
        ax2.errorbar(re_['delta'], yi - 0.13, xerr=[[re_['delta'] - re_['lo']], [re_['hi'] - re_['delta']]],
                     fmt='s', color=C_VERM, markersize=3.6, capsize=2.3, linewidth=1.1,
                     label='Episode CI ($n=171$)' if idx == 0 else None)
        if rp['delta'] >= 0:
            ax2.text(max(rp['hi'], re_['hi']) + 0.25, yi, f"{rp['delta']:+.2f}",
                     va='center', ha='left', fontsize=6.8, color=C_DARK)
        else:
            ax2.text(min(rp['lo'], re_['lo']) - 0.25, yi, f"{rp['delta']:+.2f}",
                     va='center', ha='right', fontsize=6.8, color=C_DARK)

    ax2.set_yticks(y)
    ax2.set_yticklabels([c[3] for c in contrasts])
    ax2.set_xlabel(r'Paired $\Delta$OT / $\Delta$DV (pp, 95% CI)')
    ax2.set_xlim(-10.5, 8.6)
    ax2.grid(axis='x', alpha=0.8)
    ax2.set_title(r'(b) Paired $\Delta$OT & $\Delta$DV (95% CIs)')
    ax2.legend(loc='lower right', frameon=True, facecolor='white', framealpha=0.92, edgecolor='#D0D7DE')

    save_fig(fig, 'fig_holdout_closed_loop')


def fig2_factorial_interaction() -> None:
    ft = pd.read_csv(DATA / 'factorial_traces.csv')
    fe = pd.read_csv(DATA / 'factorial_effects.csv')

    cohorts = [('replication', 'Replication\n($n=100$)'), ('new', 'New traces\n($n=100$)')]
    combos = [
        ('H1risk', 'Quant-CostAware', 'H1-risk + Quant-CA', C_ORNG),
        ('Myopic', 'Quant-CostAware', 'Myopic + Quant-CA', C_VERM),
        ('Lookahead', 'Quant-CostAware', 'Lookahead + Quant-CA', C_BLUE),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.7), gridspec_kw={'width_ratios': [1.15, 1.0]})
    fig.subplots_adjust(wspace=0.45)

    x = np.arange(len(cohorts))
    w = 0.24
    for j, (rt, md, lbl, col) in enumerate(combos):
        vals, lo_e, hi_e = [], [], []
        for ck, _ in cohorts:
            arr = ft[(ft['cohort'] == ck) & (ft['router'] == rt) & (ft['mode'] == md)]['post_ot_pct'].to_numpy()
            m = float(arr.mean())
            se = float(arr.std(ddof=1) / np.sqrt(len(arr)))
            vals.append(m)
            lo_e.append(1.96 * se)
            hi_e.append(1.96 * se)
        pos = x + (j - 1) * w
        bars = ax1.bar(pos, vals, width=w * 0.92, color=col, edgecolor='white', linewidth=0.6,
                       yerr=[lo_e, hi_e], capsize=2.2, error_kw={'elinewidth': 0.9, 'ecolor': C_DARK},
                       label=lbl)
        for b, v, he in zip(bars, vals, hi_e):
            ax1.text(b.get_x() + b.get_width() / 2, v + he + 1.1, f'{v:.1f}', ha='center', va='bottom', fontsize=6.4)

    # Annotate Fixed-residency baseline reference
    fix_rep = ft[(ft['cohort'] == 'replication') & (ft['mode'] == 'Fixed')]['post_ot_pct'].mean()
    fix_new = ft[(ft['cohort'] == 'new') & (ft['mode'] == 'Fixed')]['post_ot_pct'].mean()
    ax1.axhline(fix_rep, color=C_GRAY, linestyle=':', linewidth=0.9, xmax=0.48)
    ax1.axhline(fix_new, color=C_GRAY, linestyle=':', linewidth=0.9, xmin=0.52)
    ax1.text(0, fix_rep + 2.2, f'Fixed: {fix_rep:.1f}%', ha='center', fontsize=6.2, color=C_DARK,
             bbox=dict(facecolor='white', alpha=0.90, edgecolor='#D0D7DE', linewidth=0.5, pad=1.4))
    ax1.text(1, fix_new + 2.2, f'Fixed: {fix_new:.1f}%', ha='center', fontsize=6.2, color=C_DARK,
             bbox=dict(facecolor='white', alpha=0.90, edgecolor='#D0D7DE', linewidth=0.5, pad=1.4))

    ax1.set_xticks(x)
    ax1.set_xticklabels([c[1] for c in cohorts])
    ax1.set_ylabel('Post-drift OT (%)')
    ax1.set_ylim(0, 86)
    ax1.grid(axis='y', alpha=0.8)
    ax1.set_title('(a) Quantized $16$ GiB pool (shared estimator)')
    ax1.legend(loc='lower center', bbox_to_anchor=(0.5, 0.25), frameon=True,
               facecolor='white', framealpha=0.94, edgecolor='#D0D7DE', fontsize=6.4)

    # Panel (b): interaction Delta Post OT (pp) and Delta P95 (s)
    items = [
        ('new', 'H1risk', 'post_ot_pct', 'New: vs. H1-risk'),
        ('replication', 'H1risk', 'post_ot_pct', 'Rep.: vs. H1-risk'),
        ('new', 'Myopic', 'post_ot_pct', 'New: vs. Myopic'),
        ('replication', 'Myopic', 'post_ot_pct', 'Rep.: vs. Myopic'),
    ]
    y = np.arange(len(items))[::-1]
    ax2.axvline(0.0, color=C_DARK, linestyle='--', linewidth=0.9)
    for i, (ck, ctrl, met, lbl) in enumerate(items):
        r = fe[(fe['cohort'] == ck) & (fe['control'] == ctrl) & (fe['metric'] == met)].iloc[0]
        col = C_BLUE if ctrl == 'Myopic' else C_TEAL
        ax2.errorbar(r['mean'], y[i], xerr=[[r['mean'] - r['lo']], [r['hi'] - r['mean']]],
                     fmt='o', color=col, markersize=4.8, capsize=3.0, linewidth=1.4)
        ax2.text(r['hi'] + 0.22, y[i], f"{r['mean']:+.2f} pp\n({int(r['positive'])}/{int(r['negative'])})",
                 va='center', ha='left', fontsize=6.2, color=C_DARK)

    ax2.set_yticks(y)
    ax2.set_yticklabels([it[3] for it in items])
    ax2.set_xlabel(r'Paired $\Delta_{\mathrm{int}}$ Post-drift OT (pp, 95% CI)')
    ax2.set_xlim(-0.5, 11.8)
    ax2.grid(axis='x', alpha=0.8)
    ax2.set_title('(b) Pure lookahead interaction (win/loss)')

    save_fig(fig, 'fig_factorial_interaction')


def fig3_whole_trace_residency() -> None:
    wt = pd.read_csv(DATA / 'whole_traces.csv')
    we = pd.read_csv(DATA / 'whole_effects.csv')

    cohorts = [('paper', 'Paper ($n=20$)'), ('new', 'New ($n=100$)')]
    policies = [
        ('fixed', 'Fixed', C_GRAY),
        ('queue_threshold', 'Queue-thresh', C_VERM),
        ('no_hysteresis', 'No-hysteresis', C_ORNG),
        ('full_cost_aware', 'Cost-aware', C_BLUE),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.75), gridspec_kw={'width_ratios': [1.15, 1.05]})
    fig.subplots_adjust(wspace=0.48)

    # Panel (a): Whole-trace strict-deadline net utility (Eq. 5 net_deadline) & full net utility annotation
    x = np.arange(len(cohorts))
    w = 0.19
    for j, (pol, lbl, col) in enumerate(policies):
        vals, errs = [], []
        for ck, _ in cohorts:
            arr = wt[(wt['cohort'] == ck) & (wt['policy'] == pol)]['net_deadline'].to_numpy()
            vals.append(float(arr.mean()))
            errs.append(1.96 * float(arr.std(ddof=1) / np.sqrt(len(arr))))
        pos = x + (j - 1.5) * w
        bars = ax1.bar(pos, vals, width=w * 0.90, color=col, edgecolor='white', linewidth=0.6,
                       yerr=errs, capsize=2.0, error_kw={'elinewidth': 0.85, 'ecolor': C_DARK}, label=lbl)
        for b, v, er in zip(bars, vals, errs):
            ax1.text(b.get_x() + b.get_width() / 2, v + er + 0.015, f'{v:.2f}', ha='center', va='bottom', fontsize=6.0)

    ax1.set_xticks(x)
    ax1.set_xticklabels([c[1] for c in cohorts])
    ax1.set_ylabel('Whole-trace net utility\n(strict-deadline, Eq. 5)')
    ax1.set_ylim(0, 1.00)
    ax1.grid(axis='y', alpha=0.8)
    ax1.set_title('(a) Net utility after migration cost')
    ax1.legend(loc='upper center', frameon=True, facecolor='white', framealpha=0.92,
               edgecolor='#D0D7DE', ncol=2, fontsize=6.5, columnspacing=0.8)

    # Panel (b): Transition unavailability savings (Cost-aware vs baselines, 95% bootstrap CI)
    items = [
        ('paper', 'queue_threshold', 'unavail', 'Paper: vs. Queue-thresh'),
        ('paper', 'no_hysteresis', 'unavail', 'Paper: vs. No-hyst.'),
        ('new', 'queue_threshold', 'unavail', 'New: vs. Queue-thresh'),
        ('new', 'no_hysteresis', 'unavail', 'New: vs. No-hyst.'),
    ]
    y = np.arange(len(items))[::-1]
    ax2.axvline(0.0, color=C_DARK, linestyle='--', linewidth=0.9)
    for i, (ck, base, met, lbl) in enumerate(items):
        r = we[(we['cohort'] == ck) & (we['baseline'] == base) & (we['metric'] == met)].iloc[0]
        sw = we[(we['cohort'] == ck) & (we['baseline'] == base) & (we['metric'] == 'sw')].iloc[0]
        col = C_TEAL if r['hi'] < 0 else C_GRAY
        ax2.errorbar(r['mean'], y[i], xerr=[[r['mean'] - r['lo']], [r['hi'] - r['mean']]],
                     fmt='o', color=col, markersize=4.8, capsize=3.0, linewidth=1.4)
        ax2.text(r['lo'] - 0.35, y[i], f"{r['mean']:.1f} s\n({sw['mean']:+.2f} sw)",
                 va='center', ha='right', fontsize=6.2, color=C_DARK)

    ax2.set_yticks(y)
    ax2.set_yticklabels([it[3] for it in items])
    ax2.set_xlabel(r'$\Delta$ Unavailability (s, lower is better)')
    ax2.set_ylim(-0.55, 3.65)
    ax2.set_xlim(-24.0, 2.2)
    ax2.grid(axis='x', alpha=0.8)
    ax2.set_title('(b) Staging unavailability & switch savings')

    save_fig(fig, 'fig_whole_trace_residency')


def fig4_slo_feasibility() -> None:
    fs = pd.read_csv(DATA / 'feasibility_sweep.csv')
    sub = fs[fs['rho'] == 'all'].copy()

    dls = [10.0, 12.0, 15.0, 20.0]
    variants = [
        ('DynaOrch-Full', 'DynaOrch-Full', C_BLUE, 'o', '-'),
        ('DynaOrch-NoCVaR', 'DynaOrch-NoCVaR', C_VERM, 's', '--'),
        ('DynaOrch-FixedPenalty', 'FixedPenalty', C_TEAL, '^', ':'),
        ('Analytic', 'Analytic', C_GRAY, 'D', '-.'),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.7), gridspec_kw={'width_ratios': [1.05, 1.05]})
    fig.subplots_adjust(wspace=0.31)

    for vk, lbl, col, mk, ls in variants:
        s = sub[sub['variant'] == vk].set_index('deadline_s').loc[dls]
        ax1.plot(dls, s['dv_pct'].values, color=col, marker=mk, linestyle=ls,
                 markersize=4.5, linewidth=1.45, label=lbl)
    ax1.axhline(20.0, color='#B42318', linestyle='--', linewidth=1.0, label=r'$\delta_{\mathrm{dl}}=20\%$ cap')
    ax1.axhspan(0, 20.0, color='#E6F4EA', alpha=0.45, zorder=0)
    ax1.text(19.7, 1.8, 'Feasible region', ha='right', va='bottom', fontsize=6.6, color='#1E6E3A', fontweight='bold')
    ax1.set_xticks(dls)
    ax1.set_xlabel('Deadline $D$ (s)')
    ax1.set_ylabel('Deadline violation DV (%)')
    ax1.set_ylim(0, 38)
    ax1.grid(axis='y', alpha=0.8)
    ax1.set_title('(a) SLO feasibility frontier')
    ax1.legend(loc='upper right', frameon=True, facecolor='white', framealpha=0.92, edgecolor='#D0D7DE', fontsize=6.5)

    for vk, lbl, col, mk, ls in variants:
        s = sub[sub['variant'] == vk].set_index('deadline_s').loc[dls]
        ax2.plot(dls, s['cvar95_s'].values, color=col, marker=mk, linestyle=ls,
                 markersize=4.5, linewidth=1.45, label=lbl)
    ax2.annotate(r'$-2.23$ s' + '\n' + r'($-8.6\%$)', xy=(10.0, 23.62), xytext=(11.45, 22.95),
                 arrowprops=dict(arrowstyle='->', color=C_BLUE, lw=0.8),
                 fontsize=6.5, color=C_BLUE, fontweight='bold')
    ax2.set_xticks(dls)
    ax2.set_xlabel('Deadline $D$ (s)')
    ax2.set_ylabel(r'Tail latency $\mathrm{CVaR}_{0.95}$ (s)')
    ax2.set_ylim(22.4, 26.6)
    ax2.grid(axis='y', alpha=0.8)
    ax2.set_title(r'(b) Tail latency across deadlines')
    ax2.legend(loc='upper right', frameon=True, facecolor='white', framealpha=0.92, edgecolor='#D0D7DE', fontsize=6.5)

    save_fig(fig, 'fig_slo_feasibility')


def fig5_rsvqa_stress() -> None:
    rs = pd.read_csv(DATA / 'rsvqa_stress.csv')
    sub = rs[rs['compression'] == '5x'].copy()
    dls = [0.25, 0.5, 1.0, 2.0, 30.0]
    x = np.arange(len(dls))
    dl_labels = ['0.25 s', '0.5 s', '1.0 s', '2.0 s', '30 s']

    methods = [
        ('Fixed VL-4B', 'Fixed VL-4B', C_VERM, 's', '--'),
        ('Fixed VL-2B', 'Fixed VL-2B', C_GRAY, '^', ':'),
        ('Analytic', 'Analytic', C_ORNG, 'D', '-.'),
        ('DynaOrch (vision)', 'DynaOrch (vision)', C_BLUE, 'o', '-'),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.68), gridspec_kw={'width_ratios': [1.05, 1.05]})
    fig.subplots_adjust(wspace=0.33)

    for mk_name, lbl, col, mk, ls in methods:
        s = sub[sub['method'] == mk_name].set_index('deadline_s').loc[dls]
        ax1.plot(x, s['ot_pct'].values, color=col, marker=mk, linestyle=ls,
                 markersize=4.5, linewidth=1.45, label=lbl)
    ax1.annotate('+8.96 pp\nvs. VL-4B', xy=(0, 67.5), xytext=(0.45, 62.6),
                 arrowprops=dict(arrowstyle='->', color=C_BLUE, lw=0.8),
                 fontsize=6.6, color=C_BLUE, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(dl_labels)
    ax1.set_xlabel('Deadline $D$ ($5\\times$ bursty arrival rate)')
    ax1.set_ylabel('On-time correctness (%)')
    ax1.set_ylim(56, 71)
    ax1.grid(axis='y', alpha=0.8)
    ax1.set_title('(a) RSVQA-LR official test OT (%)')
    ax1.legend(loc='center right', bbox_to_anchor=(0.98, 0.56), frameon=True, facecolor='white', framealpha=0.92, edgecolor='#D0D7DE', fontsize=6.5)

    # Panel (b): Tail latency CVaR_95 (s) under 1x vs 5x compression at D=0.25s + tier split text
    m_order = ['Fixed VL-4B', 'Fixed VL-2B', 'Least-loaded', 'Analytic', 'DynaOrch (vision)']
    m_short = ['VL-4B', 'VL-2B', 'Least-\nloaded', 'Analytic', 'DynaOrch\n(vision)']
    s1 = rs[(rs['compression'] == '1x') & (rs['deadline_s'] == 0.25)].set_index('method').loc[m_order]
    s5 = rs[(rs['compression'] == '5x') & (rs['deadline_s'] == 0.25)].set_index('method').loc[m_order]
    xb = np.arange(len(m_order))
    bw = 0.34
    b1 = ax2.bar(xb - bw / 2, s1['cvar95_s'].values, width=bw, color=C_SKY, edgecolor='white', label='Nominal ($1\\times$)')
    b5 = ax2.bar(xb + bw / 2, s5['cvar95_s'].values, width=bw, color=C_BLUE, edgecolor='white', label='Bursty ($5\\times$)')
    for b, v in zip(b5, s5['cvar95_s'].values):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.008, f'{v:.2f}', ha='center', va='bottom', fontsize=6.1)
    ax2.annotate(r'$-42.6\%$ tail', xy=(4 + bw / 2, 0.258), xytext=(2.6, 0.340),
                 arrowprops=dict(arrowstyle='->', color=C_TEAL, lw=0.8),
                 fontsize=6.7, color=C_TEAL, fontweight='bold')
    ax2.set_xticks(xb)
    ax2.set_xticklabels(m_short)
    ax2.set_ylabel(r'$\mathrm{CVaR}_{0.95}$ latency (s, $D=0.25$ s)')
    ax2.set_ylim(0, 0.465)
    ax2.grid(axis='y', alpha=0.8)
    ax2.set_title('(b) Tail latency under bursty arrivals')
    ax2.legend(loc='upper right', frameon=True, facecolor='white', framealpha=0.92, edgecolor='#D0D7DE', fontsize=6.5)

    save_fig(fig, 'fig_rsvqa_stress')


if __name__ == '__main__':
    fig1_holdout_closed_loop()
    fig2_factorial_interaction()
    fig3_whole_trace_residency()
    fig4_slo_feasibility()
    fig5_rsvqa_stress()
    print('ALL 5 FIGURES GENERATED SUCCESSFULLY.')
