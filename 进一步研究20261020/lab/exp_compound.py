# -*- coding: utf-8 -*-
"""方向③: 复利时机与程度（放大本金）。

现状 = 固定名义(单利)。候选(全部因果: 每交易日末按当日盯市权益更新风险预算, 见主策略 TS_COMPOUND):
  c1_full      名义 ∝ 当前权益(全复利)
  c2_gamma05   名义 ∝ CAPITAL×(权益/CAPITAL)^0.5(半复利)
  c2_gamma075  名义 ∝ CAPITAL×(权益/CAPITAL)^0.75
  c4_voltarget 名义 ∝ CAPITAL×clip(0.20/近20日已实现日波动, 0.25, 3.0)(波动目标)
  c5_ddstop    名义 ∝ CAPITAL×clip(1−回撤/0.10, 0.25, 3.0)(回撤刹车)
判据: 夏普/卡玛不劣化(尺度不变), 再看 CAGR、最大回撤、水下期、**保证金占用(均值/极值)**。

用法:
    python 进一步研究20261020/lab/exp_compound.py --run
    python 进一步研究20261020/lab/exp_compound.py --report
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

WORKER = os.path.join(C.LAB, 'worker.py')
ARMS = [
    ('c0_off',       {}),
    ('c1_full',      {'TS_COMPOUND': 'full'}),
    ('c2_gamma05',   {'TS_COMPOUND': 'gamma', 'TS_COMPOUND_GAMMA': 0.5}),
    ('c2_gamma075',  {'TS_COMPOUND': 'gamma', 'TS_COMPOUND_GAMMA': 0.75}),
    ('c4_voltarget', {'TS_COMPOUND': 'voltarget', 'TS_COMPOUND_TARGET_VOL': 0.20}),
    ('c5_ddstop',    {'TS_COMPOUND': 'ddstop', 'TS_COMPOUND_DDSTOP': 0.10}),
]


def _risk_diag(arm_dir, legs):
    """从各腿 intraday.csv 汇总组合级"名义/占用保证金"的均值与极值(跨腿等权平均)。"""
    lev, mg = [], []
    for k in legs:
        p = os.path.join(arm_dir, f'leg_{k}', 'intraday.csv')
        if not os.path.exists(p):
            continue
        d = pd.read_csv(p, usecols=['ts', 'notional', 'margin'])
        if len(d):
            lev.append(d.set_index('ts')['notional'])
            mg.append(d.set_index('ts')['margin'])
    out = {'lev_mean': np.nan, 'lev_p95': np.nan, 'lev_max': np.nan,
           'mg_mean': np.nan, 'mg_p95': np.nan, 'mg_max': np.nan}
    if lev:
        ts = pd.DatetimeIndex(sorted(set().union(*[set(x.index) for x in lev])))
        L = sum(x.reindex(ts).ffill().fillna(0.0) for x in lev) / len(lev)
        M = sum(x.reindex(ts).ffill().fillna(0.0) for x in mg) / len(mg)
        out.update({'lev_mean': float(L.mean()), 'lev_p95': float(L.quantile(.95)),
                    'lev_max': float(L.max()), 'mg_mean': float(M.mean()),
                    'mg_p95': float(M.quantile(.95)), 'mg_max': float(M.max())})
    return out


def run(arms, legs):
    out = []
    for aid, env in arms:
        d = os.path.join(C.RESULTS, 'exp_compound', aid)
        m = C.run_arm(WORKER, d, legs, env_extra=env, label=aid)
        if m:
            out.append((aid, m))
    report(out)


def report(out=None):
    base = os.path.join(C.RESULTS, 'exp_compound')
    if out is None:
        out = []
        for aid, _ in ARMS:
            p = os.path.join(base, aid, 'portfolio', 'metrics.json')
            if os.path.exists(p):
                with open(p, encoding='utf-8') as f:
                    out.append((aid, json.load(f)))
    if not out:
        print('[exp_compound] 无结果')
        return
    print('\n=== 方向③ 复利时机/程度 (筛选场组合, 腿资金100万) ===')
    print(f"{'arm':<13} {'累计':>9} {'年化':>8} {'夏普':>7} {'回撤':>8} {'卡玛':>6} "
          f"{'水下':>5} {'名义均值':>9} {'名义p95':>9} {'名义max':>9} {'保证金max':>9}")
    for aid, m in out:
        rd = _risk_diag(os.path.join(base, aid), LEGS_USED)
        print(f"{aid:<13} {m['cum']:>9.1%} {m['annual_return']:>8.1%} {m['sharpe']:>7.3f} "
              f"{m['max_dd']:>8.2%} {m['calmar']:>6.2f} {m['underwater_days']:>5} "
              f"{rd['lev_mean']/1e4:>9.1f} {rd['lev_p95']/1e4:>9.1f} {rd['lev_max']/1e4:>9.1f} "
              f"{rd['mg_max']/1e4:>9.1f}")
    print('（名义/保证金单位: 万元/腿; 组合=各腿等权平均）')


LEGS_USED = C.SCREEN_LEGS


def main():
    ap = argparse.ArgumentParser(description='方向③ 复利时机与程度')
    ap.add_argument('--run', action='store_true')
    ap.add_argument('--report', action='store_true')
    ap.add_argument('--arms', nargs='*', default=None)
    ap.add_argument('--legs', type=int, nargs='*', default=None)
    a = ap.parse_args()
    global LEGS_USED
    LEGS_USED = a.legs or C.SCREEN_LEGS
    if a.run:
        arms = [x for x in ARMS if (a.arms is None or x[0] in a.arms)]
        run(arms, LEGS_USED)
    if a.report or not a.run:
        report()


if __name__ == '__main__':
    main()
