# -*- coding: utf-8 -*-
"""数据时段过滤的单变量影响: 关闭 A/B(装袋/仓位)只开过滤, 跑 leg0, 与含脏数据基线(_idem)对比。

- _idem/leg_0 = 过滤 OFF + 装袋 OFF + 静态仓位(= 与定稿 leg0 逐分钱一致)
- _clean_base/leg_0 = 过滤 ON + 装袋 OFF + 静态仓位
→ 两者之差 = "时段过滤(剔除脏 bar)" 的单独影响。
"""
import os
import sys

import pandas as pd

_H = os.path.dirname(os.path.abspath(__file__))
os.environ['TS_ENTRY_BAG'] = '0'
os.environ['TS_SIZING'] = 'fixed'
os.environ['TS_SESSION_FILTER'] = '1'
os.environ['TS_XROOT'] = os.path.join(_H, '_clean_base')
for _p in (_H, os.path.join(_H, '_deps')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import trend_ts_bag_atr as S     # noqa: E402
import puppy_core as P           # noqa: E402
S.N_LEGS = 1


def _eq(path):
    d = pd.read_csv(path, parse_dates=['date'])
    d['td'] = pd.DatetimeIndex(d['date']).normalize()
    return d.groupby('td')['equity_net'].last()


def main():
    S.run_legs(exec_mode='mkt', main_only=False)
    a = _eq(os.path.join(_H, '_clean_base', 'leg_0', 'daily_account.csv'))
    b = _eq(os.path.join(_H, '_idem', 'leg_0', 'daily_account.csv'))
    common = a.index.intersection(b.index)
    print(f'[FILTER-IMPACT] 共同交易日 {len(common)} | 逐日权益最大差 '
          f'{float((a.reindex(common) - b.reindex(common)).abs().max()):.2f}')
    for nm, x in (('过滤ON(干净)', a), ('过滤OFF(含脏bar)', b)):
        m = P.compute_metrics(x, 1_000_000, None)
        print(f'[FILTER-IMPACT] {nm:14s} 累计{m.get("cum", float("nan")):+.2%} '
              f'夏普{m.get("sharpe", float("nan")):.3f} '
              f'回撤{m.get("max_dd", float("nan")):.2%} '
              f'卡玛{m.get("calmar", float("nan")):.2f}')


if __name__ == '__main__':
    main()
