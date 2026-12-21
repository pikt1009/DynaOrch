"""
Export verified Section 4.2 Table 1, Table 2, and Figure 1 CSVs combining
existing verified baselines with the newly re-measured Section 3.2 DynaOrch
parquets in /root/autodl-tmp/dynaorch_section42_v2.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import pandas as pd

from export_verified42 import KEYS, stats


def main() -> None:
    sec_old = Path('/root/autodl-tmp/dynaorch_section42_8gNW0q')
    sec_new = Path('/root/autodl-tmp/dynaorch_section42_v2')
    out_csv_dir = sec_new / 'csv_exports'
    out_csv_dir.mkdir(parents=True, exist_ok=True)

    text_load = {int(k): v for k, v in json.loads((sec_old / 'text_episode_loads.json').read_text()).items()}
    ref_text = pd.read_parquet(sec_old / 'analytic_quality_queue.parquet')
    ref_sub = pd.read_parquet(sec_old / 'hybrid_subset_analytic.parquet')

    # Verify baselines + new DynaOrch Section 3.2 text
    text_specs = [
        ('Least-loaded', sec_old / 'least_loaded_wait.parquet'),
        ('解析队列感知', sec_old / 'analytic_quality_queue.parquet'),
        ('IRT-Router（适配）', sec_old / 'irt_router_local.parquet'),
        ('MixLLM（适配）', sec_old / 'mixllm_supervised_local.parquet'),
        ('BEST-Route（适配）', sec_old / 'best_route_adapted.parquet'),
        ('Online LP（适配）', sec_old / 'online_lp_adapted.parquet'),
        ('DynaOrch（快路径）', sec_new / 'dynaorch_s32_text.parquet'),
    ]

    t1_rows = []
    fig1_rows = []
    for method, p in text_specs:
        df = pd.read_parquet(p)
        pd.testing.assert_frame_equal(df[KEYS], ref_text[KEYS], check_dtype=False, rtol=0, atol=0)
        s = stats(df)
        src = 'DynaOrch_section_4_2_v2_verified.csv' if 'dynaorch_s32' in p.name else 'DynaOrch_section_4_2_verified.csv'
        t1_rows.append({
            '对应表号': '表 1',
            '请求组': '固定驻留文本回放',
            '数据集': 'GSM8K + MBPP',
            '方法': method,
            '截止时间（秒）': 15.0,
            '到达请求数': s['parents'],
            '独立请求数': s['unique_requests'],
            '按时答对次数': s['on_time_correct_parents'],
            '严格答对次数': s['correct_parents'],
            '按时正确率（%）': s['on_time_correct_pct'],
            '严格正确率（%）': s['strict_correct_pct'],
            'P95 端到端延迟（秒）': s['p95_s'],
            'CVaR₀.₉₅ 端到端延迟（秒）': s['cvar95_s'],
            '数据来源': src,
        })

        ep_load = df['episode'].map(text_load)
        assert ep_load.notna().all()
        for lv in sorted(set(text_load.values())):
            sub = df[ep_load == lv]
            sl = stats(sub)
            fig1_rows.append({
                '对应图号': '图 1',
                '请求组': '固定驻留文本回放',
                '数据集': 'GSM8K + MBPP',
                '提供负载 ρ（横轴）': lv,
                '方法': method,
                '截止时间（秒）': 15.0,
                '到达请求数': sl['parents'],
                '按时答对次数': sl['on_time_correct_parents'],
                '图 1(a) 按时正确率（%）': sl['on_time_correct_pct'],
                '图 1(b) P95 端到端延迟（秒）': sl['p95_s'],
                '数据来源': src,
            })

    # Table 2: GSM8K decomposition cohort + RSVQA-LR official test cohort
    t2_rows = []
    decomp_specs = [
        ('解析队列感知', sec_old / 'hybrid_subset_analytic.parquet'),
        ('DynaOrch（快路径）', sec_new / 'dynaorch_s32_gsm8k_subset.parquet'),
        ('HybridFlow（适配）', sec_old / 'hybridflow_adapted.parquet'),
    ]
    for method, p in decomp_specs:
        df = pd.read_parquet(p)
        pd.testing.assert_frame_equal(df[KEYS], ref_sub[KEYS], check_dtype=False, rtol=0, atol=0)
        s = stats(df)
        src = 'DynaOrch_section_4_2_v2_verified.csv' if 'dynaorch_s32' in p.name else 'DynaOrch_section_4_2_verified.csv'
        t2_rows.append({
            '对应表号': '表 2',
            '请求组': 'GSM8K 分解组',
            '数据集': 'GSM8K',
            '方法': method,
            '截止时间（秒）': 15.0,
            '到达请求数': s['parents'],
            '独立请求数': s['unique_requests'],
            '按时答对次数': s['on_time_correct_parents'],
            '严格答对次数': s['correct_parents'],
            '按时正确率（%）': s['on_time_correct_pct'],
            '严格正确率（%）': s['strict_correct_pct'],
            'P95 端到端延迟（秒）': s['p95_s'],
            'CVaR₀.₉₅ 端到端延迟（秒）': s['cvar95_s'],
            '数据来源': src,
        })

    vdec = pd.read_parquet(sec_old / 'visual42_test_decisions.parquet')
    ref_vis = vdec[vdec['method'] == 'fixed_2b'].reset_index(drop=True)
    vis_baseline_specs = [
        ('fixed_2b', '固定 Qwen3-VL-2B'),
        ('fixed_4b', '固定 Qwen3-VL-4B'),
        ('least_loaded', 'Least-loaded'),
        ('analytic_queue_aware', '解析队列感知'),
    ]
    for key, method in vis_baseline_specs:
        df = vdec[vdec['method'] == key].reset_index(drop=True)
        pd.testing.assert_frame_equal(df[KEYS], ref_vis[KEYS], check_dtype=False, rtol=0, atol=0)
        s = stats(df)
        t2_rows.append({
            '对应表号': '表 2',
            '请求组': 'RSVQA-LR 独立测试',
            '数据集': 'RSVQA-LR',
            '方法': method,
            '截止时间（秒）': 30.0,
            '到达请求数': s['parents'],
            '独立请求数': s['unique_requests'],
            '按时答对次数': s['on_time_correct_parents'],
            '严格答对次数': s['correct_parents'],
            '按时正确率（%）': s['on_time_correct_pct'],
            '严格正确率（%）': s['strict_correct_pct'],
            'P95 端到端延迟（秒）': s['p95_s'],
            'CVaR₀.₉₅ 端到端延迟（秒）': s['cvar95_s'],
            '数据来源': 'DynaOrch_section_4_2_verified.csv',
        })

    df_vis_new = pd.read_parquet(sec_new / 'dynaorch_s32_visual_test.parquet')
    pd.testing.assert_frame_equal(df_vis_new[KEYS], ref_vis[KEYS], check_dtype=False, rtol=0, atol=0)
    sv = stats(df_vis_new)
    t2_rows.append({
        '对应表号': '表 2',
        '请求组': 'RSVQA-LR 独立测试',
        '数据集': 'RSVQA-LR',
        '方法': 'DynaOrch（视觉快路径）',
        '截止时间（秒）': 30.0,
        '到达请求数': sv['parents'],
        '独立请求数': sv['unique_requests'],
        '按时答对次数': sv['on_time_correct_parents'],
        '严格答对次数': sv['correct_parents'],
        '按时正确率（%）': sv['on_time_correct_pct'],
        '严格正确率（%）': sv['strict_correct_pct'],
        'P95 端到端延迟（秒）': sv['p95_s'],
        'CVaR₀.₉₅ 端到端延迟（秒）': sv['cvar95_s'],
        '数据来源': 'DynaOrch_section_4_2_v2_verified.csv',
    })

    df_t1 = pd.DataFrame(t1_rows)
    df_t2 = pd.DataFrame(t2_rows)
    df_f1 = pd.DataFrame(fig1_rows)

    # Consistency check: Figure 1 sums match Table 1 counts
    agg = df_f1.groupby('方法', as_index=False).agg(arr=('到达请求数', 'sum'), ot=('按时答对次数', 'sum'))
    merged = df_t1[['方法', '到达请求数', '按时答对次数']].merge(agg, on='方法', how='inner')
    assert (merged['到达请求数'] == merged['arr']).all() and (merged['按时答对次数'] == merged['ot']).all()

    df_t1.to_csv(out_csv_dir / 'DynaOrch_4_2_Table1_Text.csv', index=False, encoding='utf-8-sig', quoting=csv.QUOTE_ALL)
    df_t2.to_csv(out_csv_dir / 'DynaOrch_4_2_Table2_Decomposition_RSVQA.csv', index=False, encoding='utf-8-sig', quoting=csv.QUOTE_ALL)
    df_f1.to_csv(out_csv_dir / 'DynaOrch_4_2_Figure1_Load.csv', index=False, encoding='utf-8-sig', quoting=csv.QUOTE_ALL)
    print('Exported 3 verified CSVs to', out_csv_dir)
    print(df_t1[['方法', '按时正确率（%）', '严格正确率（%）', 'P95 端到端延迟（秒）', 'CVaR₀.₉₅ 端到端延迟（秒）']].to_string(index=False))
    print()
    print(df_t2[['请求组', '方法', '按时正确率（%）', '严格正确率（%）', 'P95 端到端延迟（秒）', 'CVaR₀.₉₅ 端到端延迟（秒）']].to_string(index=False))


if __name__ == '__main__':
    main()
