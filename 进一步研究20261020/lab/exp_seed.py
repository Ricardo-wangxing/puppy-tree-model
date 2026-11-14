# -*- coding: utf-8 -*-
"""方向①: Entry 装袋「多 seed / 多棵数」探索（低成本、纯风险侧）。

命题: 定稿已证 Entry 装袋 B=30 有效(组合夏普 +0.049 / 回撤 −2.10pp / OOS +0.050), 机制是"可压缩的装袋方差"。
      若收益真来自方差压缩, 则 (a) 随 B↑ 指标应**单调改善并饱和**; (b) 跨 seed 的**离散度应随 B↑ 收敛**;
      若只有个别 seed 大幅为正、其余为负 → 属 argmax 噪声, 不采纳。

用法(工作目录任意, 脚本自行定位):
    python 进一步研究20261020/lab/exp_seed.py --run                # 跑全部臂(默认筛选场 3 腿)
    python 进一步研究20261020/lab/exp_seed.py --run --arms b1 b30_s0 --legs 1 2 3
    python 进一步研究20261020/lab/exp_seed.py --report             # 只汇总已有结果
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

WORKER = os.path.join(C.LAB, 'worker.py')

# (arm_id, env 覆盖)
ARMS = [
    ('b1',          {'TS_ENTRY_BAG': 1}),
    ('b10_s12345',  {'TS_ENTRY_BAG': 10, 'TS_BAG_SEED': 12345}),
    ('b30_s12345',  {'TS_ENTRY_BAG': 30, 'TS_BAG_SEED': 12345}),   # 定稿 = 基准
    ('b30_s0',      {'TS_ENTRY_BAG': 30, 'TS_BAG_SEED': 0}),
    ('b30_s7',      {'TS_ENTRY_BAG': 30, 'TS_BAG_SEED': 7}),
    ('b30_s2024',   {'TS_ENTRY_BAG': 30, 'TS_BAG_SEED': 2024}),
    ('b100_s12345', {'TS_ENTRY_BAG': 100, 'TS_BAG_SEED': 12345}),
    ('b300_s12345', {'TS_ENTRY_BAG': 300, 'TS_BAG_SEED': 12345}),
]


def run(arms, legs):
    out = []
    for aid, env in arms:
        d = os.path.join(C.RESULTS, 'exp_seed', aid)
        m = C.run_arm(WORKER, d, legs, env_extra=env, label=aid)
        if m:
            out.append((aid, m))
    report(out)


def report(out=None):
    import json
    base = os.path.join(C.RESULTS, 'exp_seed')
    if out is None:
        out = []
        for aid, _ in ARMS:
            p = os.path.join(base, aid, 'portfolio', 'metrics.json')
            if os.path.exists(p):
                with open(p, encoding='utf-8') as f:
                    m = json.load(f)
                out.append((aid, m))
    if not out:
        print('[exp_seed] 无结果')
        return
    ref = None
    for aid, m in out:
        if aid == 'b30_s12345':
            ref = m
    print('\n=== 方向① 装袋多 seed / 多棵数 (筛选场组合) ===')
    print(f"{'arm':<12} {'夏普':>7} {'Δ夏普':>7} {'回撤':>8} {'Δ回撤':>8} {'卡玛':>6} {'OOS夏普':>8} {'累计':>9}")
    for aid, m in out:
        d = (m['sharpe'] - ref['sharpe']) if ref else float('nan')
        dd = (m['max_dd'] - ref['max_dd']) if ref else float('nan')
        print(f"{aid:<12} {m['sharpe']:>7.3f} {d:>+7.3f} {m['max_dd']:>8.2%} {dd:>+8.2%} "
              f"{m['calmar']:>6.2f} {m['oos_sharpe']:>8.3f} {m['cum']:>9.1%}")
    # seed 离散度(B=30 各 seed)
    s30 = [m['sharpe'] for aid, m in out if aid.startswith('b30_')]
    if len(s30) >= 2:
        import numpy as np
        print(f"\nB=30 各 seed 夏普: {[round(x, 3) for x in s30]} | "
              f"均值 {np.mean(s30):.3f} | 标准差 {np.std(s30, ddof=1):.4f} | "
              f"极差 {max(s30)-min(s30):.4f}")


def main():
    ap = argparse.ArgumentParser(description='方向① Entry 装袋多 seed/多棵数')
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
