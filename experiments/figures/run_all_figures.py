#!/usr/bin/env python3
"""Regenerate all 8 experimental data figures (Figures 5-12) in the final DynaOrch paper."""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

SCRIPTS = [
    ROOT / 'Figure_05_holdout_policies' / 'plot_fig05.py',
    ROOT / 'Figure_06_load_scaling' / 'plot_fig06.py',
    ROOT / 'Figure_07_overall_objective' / 'plot_fig07.py',
    ROOT / 'Figure_08_ablation_delta' / 'plot_fig08.py',
    ROOT / 'Figure_09_shortlist_regret' / 'plot_fig09.py',
    ROOT / 'Figure_10_slo_feasibility' / 'plot_fig10.py',
    ROOT / 'Figure_11_residency_drift' / 'plot_fig11.py',
    ROOT / 'Figure_12_factorial_interaction' / 'plot_fig12.py',
]


def main() -> None:
    t0 = time.perf_counter()
    print(f'Running {len(SCRIPTS)} figure scripts from {ROOT} ...\n')
    for idx, script in enumerate(SCRIPTS, start=1):
        ts = time.perf_counter()
        subprocess.run([sys.executable, str(script)], cwd=str(script.parent), check=True)
        dt = time.perf_counter() - ts
        print(f'[{idx:02d}/{len(SCRIPTS):02d}] OK  {script.parent.name}/{script.name} ({dt:.2f}s)')
    print(f'\nDONE: All {len(SCRIPTS)} manuscript data figures (Figures 5-12) regenerated in {time.perf_counter() - t0:.2f}s.')


if __name__ == '__main__':
    main()
