# -*- coding: utf-8 -*-
"""方向②: Entry quality 标签「多思路精修」探索。

判据: 中位 Δ夏普>0 且 ≥2/3 筛选腿同向且 OOS 同向; 且**非 argmax 噪声**(需邻域/结构一致性)。
用法:
    python 进一步研究20261020/lab/exp_label.py --run
    python 进一步研究20261020/lab/exp_label.py --run --arms q1 q3
    python 进一步研究20261020/lab/exp_label.py --report
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

WORKER = os.path.join(C.LAB, 'worker_label.py')
ARMS = [
    ('q1_cur',   {}),                                # 基准(与主策略 build_entry_labels 相同)
    ('q2_end',   {'TS_LABEL_VARIANT': 'q2'}),       # 终点位移
    ('q3_eff',   {'TS_LABEL_VARIANT': 'q3'}),       # 路径效率
    ('q4_risk',  {'TS_LABEL_VARIANT': 'q4'}),       # 风险调整
    ('q6_multi', {'TS_LABEL_VARIANT': 'q6'}),       # 多尺度
]


def run(arms, legs):
    out = []
    for aid, env in arms:
        d = os.path.join(C.RESULTS, 'exp_label', aid)
        m = C.run_arm(WORKER, d, legs, env_extra={'TS_LABEL_VARIANT': 'q1', **env}, label=aid)
        if m:
            out.append((aid, m))
    report(out)


def report(out=None):
    import json
    base = os.path.join(C.RESULTS, 'exp_label')
    if out is None:
        out = []
        for aid, _ in ARMS:
            p = os.path.join(base, aid, 'portfolio', 'metrics.json')
            if os.path.exists(p):
                with open(p, encoding='utf-8') as f:
                    out.append((aid, json.load(f)))
    if not out:
        print('[exp_label] 无结果')
        return
    ref = dict(out).get('q1_cur')
    print('\n=== 方向② Entry 标签精修 (筛选场组合) ===')
    print(f"{'标签变体':<12} {'夏普':>7} {'Δ夏普':>7} {'回撤':>8} {'卡玛':>6} {'OOS夏普':>8} {'累计':>9}")
    for aid, m in out:
        d = (m['sharpe'] - ref['sharpe']) if ref else float('nan')
        print(f"{aid:<12} {m['sharpe']:>7.3f} {d:>+7.3f} {m['max_dd']:>8.2%} "
              f"{m['calmar']:>6.2f} {m['oos_sharpe']:>8.3f} {m['cum']:>9.1%}")


def main():
    ap = argparse.ArgumentParser(description='方向② Entry 标签精修')
    ap.add_argument('--run', action='store_true')
    ap.add_argument('--report', action='store_true')
    ap.add_argument('--arms', nargs='*', default=None)
    ap.add_argument('--legs', type=int, nargs='*', default=None)
    a = ap.parse_args()
    legs = a.legs or C.SCREEN_LEGS
    if a.run:
        arms = [x for x in ARMS if (a.arms is None or x[0] in a.arms)]
        run(arms, legs)
    if a.report or not a.run:
        report()


if __name__ == '__main__':
    main()
