# -*- coding: utf-8 -*-
"""对照工具: 比较两个结果目录(各含 leg_k/ 或单腿目录)的逐日权益与逐笔交易。

用法:
    python _audit/compare_run.py <A_dir> <B_dir> [--legs 0 1 2]
判据: 逐日权益最大差 = 0.000000 且 笔数相同 → 两口径在该腿逐分钱一致。
"""
import argparse
import os

import numpy as np
import pandas as pd


def _equity(p):
    d = pd.read_csv(p, parse_dates=['date'])
    d['td'] = pd.DatetimeIndex(d['date']).normalize()
    return d.groupby('td')['equity_net'].last()


def _one(a_dir, b_dir, name):
    a = os.path.join(a_dir, name, 'daily_account.csv')
    b = os.path.join(b_dir, name, 'daily_account.csv')
    if not (os.path.exists(a) and os.path.exists(b)):
        print(f'  {name}: 缺文件 (A={os.path.exists(a)}, B={os.path.exists(b)})')
        return
    ea, eb = _equity(a), _equity(b)
    common = ea.index.intersection(eb.index)
    diff = float((ea.reindex(common) - eb.reindex(common)).abs().max()) if len(common) else np.nan
    ta = pd.read_csv(os.path.join(a_dir, name, 'trades.csv'))
    tb = pd.read_csv(os.path.join(b_dir, name, 'trades.csv'))
    pa = float(pd.to_numeric(ta['pnl'], errors='coerce').fillna(0).sum())
    pb = float(pd.to_numeric(tb['pnl'], errors='coerce').fillna(0).sum())
    ea_last = float(ea.iloc[-1]); eb_last = float(eb.iloc[-1])
    print(f'  {name}: 共同日 {len(common)} | 逐日权益最大差 {diff:.6f} | '
          f'末日权益 A {ea_last:,.0f} vs B {eb_last:,.0f} (差 {ea_last-eb_last:,.0f}) | '
          f'笔数 A {len(ta)} vs B {len(tb)} | 逐笔pnl合计差 {pa-pb:.4f}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('a'); ap.add_argument('b')
    ap.add_argument('--legs', type=int, nargs='*', default=None)
    args = ap.parse_args()
    names = [f'leg_{k}' for k in (args.legs if args.legs is not None else range(10))]
    print(f'[compare] A={args.a}\n          B={args.b}')
    for n in names:
        _one(args.a, args.b, n)


if __name__ == '__main__':
    main()
