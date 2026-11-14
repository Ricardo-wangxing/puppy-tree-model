# -*- coding: utf-8 -*-
"""方向④: 滚动训练窗长度 + 「冻结旧模型」稳定性压力测试。

臂:
  w2y / w3y / w5y  : 训练窗长度 2/3/5 年(年度 refit, 验证1年, 测试1年)——TS_TRAIN_YEARS
  frozen2018/2021/2023 : 只用 [y0-3, y0) 训练**一次**, 之后不再重训, 直接用于 y0..2026
       → 直接检验"很久以前训练的模型用在很久之后的行情的盈利能力"(策略稳定性/非过拟合)。
       注意: 冻结臂 y0 之前不交易, 故其组合指标看 y0 起的子窗(驱动侧 oos_split=y0-01-01)。

判据:
  - 窗长度: 中位 Δ夏普>0 且 ≥2/3 腿同向且 OOS 同向;
  - 冻结: 逐年收益是否随时间**单调塌陷**(若缓慢退化 → 收益来自"结构"而非"拟合近期风格")。

用法:
    python 进一步研究20261020/lab/exp_cadence.py --run
    python 进一步研究20261020/lab/exp_cadence.py --report
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

WORKER_NATIVE = os.path.join(C.LAB, 'worker.py')          # 窗长度: 主策略原生支持
WORKER_FROZEN = os.path.join(C.LAB, 'worker_cadence.py')  # 冻结模型: 专用补丁

ARMS = [
    ('w2y',        WORKER_NATIVE, {}, '2021-01-01'),
    ('w3y',        WORKER_NATIVE, {'TS_TRAIN_YEARS': 3}, '2021-01-01'),
    ('w5y',        WORKER_NATIVE, {'TS_TRAIN_YEARS': 5}, '2021-01-01'),
    ('frozen2018', WORKER_FROZEN, {'TS_FROZEN_FROM': 2018}, '2018-01-01'),
    ('frozen2021', WORKER_FROZEN, {'TS_FROZEN_FROM': 2021}, '2021-01-01'),
    ('frozen2023', WORKER_FROZEN, {'TS_FROZEN_FROM': 2023}, '2023-01-01'),
]


def run(arms, legs):
    out = []
    for aid, worker, env, split in arms:
        d = os.path.join(C.RESULTS, 'exp_cadence', aid)
        m = C.run_arm(worker, d, legs, env_extra=env, label=aid, oos_split=split)
        if m:
            out.append((aid, m))
    report(out)


def report(out=None):
    base = os.path.join(C.RESULTS, 'exp_cadence')
    if out is None:
        out = []
        for aid, *_ in ARMS:
            p = os.path.join(base, aid, 'portfolio', 'metrics.json')
            if os.path.exists(p):
                with open(p, encoding='utf-8') as f:
                    out.append((aid, json.load(f)))
    if not out:
        print('[exp_cadence] 无结果')
        return
    print('\n=== 方向④ 训练窗长度 / 冻结旧模型 (筛选场组合) ===')
    print(f"{'arm':<12} {'全窗夏普':>8} {'全窗回撤':>9} {'OOS夏普':>8} {'OOS区间累计':>12} "
          f"{'OOS回撤':>9}")
    for aid, m in out:
        print(f"{aid:<12} {m['sharpe']:>8.3f} {m['max_dd']:>9.2%} {m['oos_sharpe']:>8.3f} "
              f"{m['oos_cum']:>12.1%} {m['oos_max_dd']:>9.2%}")
    print('\n--- 冻结臂逐年收益(看是否随时间塌陷) ---')
    for aid, m in out:
        if aid.startswith('frozen'):
            ys = m.get('yearly', {})
            print(f"{aid}: " + ', '.join(f'{y}:{v*100:.1f}' for y, v in ys.items()))


def main():
    ap = argparse.ArgumentParser(description='方向④ 训练窗/冻结模型')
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
