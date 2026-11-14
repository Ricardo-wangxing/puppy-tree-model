# -*- coding: utf-8 -*-
"""占用保证金诊断(不改策略本体): 由各腿 trades.csv 重建每日持仓簿, 叠加逐合约保证金率。

目的: `leverage.csv` 记的是"名义额/腿资金"; 本脚本回答"真实运行下占用保证金"的
      平均值与极值(以腿资金 100 万为分母)。

方法(与定稿模拟层同源的近似, 供审计):
  1. 从 con15 缓存取逐合约日收盘 dclose(symbol, trade_date) → 持仓名义额;
  2. 从 <DATA_DIR>\\limit.csv 取逐合约日保证金率 m_ratio(%);
  3. 逐腿遍历 trades.csv: open 累加、close 扣减 → 重建每日持仓簿(合约级带符号手数);
     占用保证金 = Σ_合约 |手数| × 乘数 × 当日收盘 × m_ratio%;
  4. 保真度校验: 重建的逐品种净名义额/腿资金 应与 weights.csv 逐日一致(否则重建有误)。

输出: 各腿与组合(10腿等权, 归一到 1 倍腿资金)的占用保证金 平均/中位/p95/p99/最大。
运行: python _margin_diag.py
"""
import os
import pickle
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.join(_HERE, '_deps')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import data_layer as DL                                                # noqa: E402

CAPITAL = 1_000_000
N_LEGS = 10
XROOT = os.path.join(_HERE, 'ts_xsec')
LIMIT_CSV = r'<DATA_DIR>\limit.csv'
UNITS = DL.TRADE_UNITS


def load_dclose(symbols):
    """从 con15 缓存取 {symbol: Series(close, index=交易日)}; 仅需要的合约。"""
    with open(os.path.join(_HERE, 'cache', 'con15.pkl'), 'rb') as f:
        daily = pickle.load(f)['daily']
    daily = daily[daily['symbol'].isin(symbols)]
    out = {}
    for s, g in daily.groupby('symbol', sort=False):
        out[s] = pd.Series(g['close'].values,
                           index=pd.DatetimeIndex(g['trade_date'])).sort_index()
    return out


def load_margin(symbols):
    """从 limit.csv 取 {symbol: Series(m_ratio%/100, index=交易日)}; 仅需要的合约。"""
    keep = {str(s) for s in symbols}
    parts = []
    for ch in pd.read_csv(LIMIT_CSV, chunksize=3_000_000,
                          usecols=['trade_date', 'symbol', 'm_ratio'],
                          dtype={'symbol': str}):
        v = ch['symbol'].str.lower()
        ch = ch[v.isin({k.lower() for k in keep})]
        if not ch.empty:
            parts.append(ch)
    df = pd.concat(parts, ignore_index=True)
    df['td'] = pd.to_datetime(df['trade_date'], errors='coerce')
    df = df[df['td'].notna()]
    df['symbol'] = DL.norm_zce_symbol(df['symbol'].values, years=df['td'].dt.year.values)
    df = df.drop_duplicates(['symbol', 'td'])
    df['rate'] = pd.to_numeric(df['m_ratio'], errors='coerce') / 100.0
    out = {}
    for s, g in df.groupby('symbol', sort=False):
        out[s] = pd.Series(g['rate'].values,
                           index=pd.DatetimeIndex(g['td'])).sort_index()
    return out


def main():
    leg_dirs = [os.path.join(XROOT, f'leg_{k}') for k in range(N_LEGS)]
    # ---- 1) 收集全部涉及合约 ----
    trs = {}
    syms = set()
    for k, d in enumerate(leg_dirs):
        t = pd.read_csv(os.path.join(d, 'trades.csv'))
        t['date'] = pd.to_datetime(t['date'])
        t['delta'] = np.where(t['action'] == 'open',
                              np.where(t['direction'] == 'long', 1, -1) * t['quantity'],
                              -np.where(t['direction'] == 'long', 1, -1) * t['quantity'])
        trs[k] = t
        syms |= set(t['symbol'].astype(str))
    close_by_sym = load_dclose(syms)
    margin_by_sym = load_margin(syms)
    print(f'[margin] 涉及合约 {len(syms)} | 有收盘 {len(close_by_sym)} | '
          f'有保证金率 {len(margin_by_sym)}', flush=True)

    def sval(sym, day, series_map, ffill_cache):
        ser = series_map.get(sym)
        if ser is None or len(ser) == 0:
            return np.nan
        v = ser.reindex([day]).values[0]
        if np.isfinite(v):
            ffill_cache[sym] = v
            return v
        return ffill_cache.get(sym, np.nan)

    all_summary = {}
    port_daily = None
    port_dates = None
    recon_bad = 0
    recon_tot = 0
    for k in range(N_LEGS):
        d = leg_dirs[k]
        w = pd.read_csv(os.path.join(d, 'weights.csv'), index_col=0, parse_dates=True)
        w.index = pd.DatetimeIndex(w.index).normalize()
        dates = w.index
        if port_dates is None:
            port_dates = dates
        by_date = defaultdict(list)
        for r in trs[k].itertuples():
            by_date[r.date].append((r.symbol, r.variety, r.delta))
        held = {}                      # symbol -> [variety, qty_signed]
        cf, mf = {}, {}                # 收盘/保证金率 ffill 缓存
        marg_day = pd.Series(0.0, index=dates)
        not_day = pd.Series(0.0, index=dates)
        for day in dates:
            for (s, v, dl) in by_date.get(day, []):
                cur = held.get(s)
                if cur is None:
                    held[s] = [v, dl]
                else:
                    cur[1] += dl
            nv = defaultdict(float)
            m = 0.0
            tot = 0.0
            for s, (v, q) in held.items():
                if q == 0:
                    continue
                c = sval(s, day, close_by_sym, cf)
                unit = UNITS.get(v)
                if not (np.isfinite(c) and unit):
                    continue
                n = q * unit * c
                nv[v] += n
                tot += abs(n)
                rate = sval(s, day, margin_by_sym, mf)
                if np.isfinite(rate):
                    m += abs(n) * rate
            marg_day[day] = m
            not_day[day] = tot
            # 保真度校验(仅在有持仓日抽查)
            if tot > 0:
                wv = w.loc[day]
                recon_tot += 1
                # 逐品种净名义额/capital vs weights
                recon = pd.Series({vv: nv[vv] / CAPITAL for vv in nv})
                diff = (recon.reindex(w.columns).fillna(0.0) - wv).abs().max()
                if diff > 1e-6:
                    recon_bad += 1
        s = {
            'leg': k,
            'avg': float(marg_day.mean()),
            'pct_avg': float(marg_day.mean() / CAPITAL),
            'med': float(marg_day.median()),
            'p95': float(marg_day.quantile(0.95)),
            'p99': float(marg_day.quantile(0.99)),
            'max': float(marg_day.max()),
            'max_day': str(marg_day.idxmax().date()),
            'notional_avg': float(not_day.mean()),
            'notional_max': float(not_day.max()),
        }
        all_summary[k] = s
        print(f'[leg{k}] 占用保证金 平均 {s["avg"]:>12,.0f} ({s["pct_avg"]*100:>5.2f}%) | '
              f'中位 {s["med"]:>12,.0f} | p95 {s["p95"]:>12,.0f} | '
              f'p99 {s["p99"]:>12,.0f} | max {s["max"]:>12,.0f} @ {s["max_day"]}',
              flush=True)
        # 组合=各腿等权均值(归一到1倍腿资金)
        if port_daily is None:
            port_daily = marg_day.copy()
            port_not = not_day.copy()
        else:
            port_daily = port_daily.add(marg_day, fill_value=0.0)
            port_not = port_not.add(not_day, fill_value=0.0)
    port_daily /= N_LEGS
    port_not /= N_LEGS

    print(f'\n[校验] 重建保真度: {recon_bad}/{recon_tot} 个有持仓日与 weights.csv 不一致',
          flush=True)

    def blk(name, ser, lev=None):
        a = float(ser.mean())
        print(f'== {name} ==')
        print(f'  平均  {a:>12,.0f}  ({a/CAPITAL*100:.2f}% of 腿资金)')
        print(f'  中位  {float(ser.median()):>12,.0f}  ({float(ser.median())/CAPITAL*100:.2f}%)')
        print(f'  p95   {float(ser.quantile(0.95)):>12,.0f}  ({float(ser.quantile(0.95))/CAPITAL*100:.2f}%)')
        print(f'  p99   {float(ser.quantile(0.99)):>12,.0f}  ({float(ser.quantile(0.99))/CAPITAL*100:.2f}%)')
        print(f'  最大  {float(ser.max()):>12,.0f}  ({float(ser.max())/CAPITAL*100:.2f}%)'
              f'  @ {ser.idxmax().date()}')
        print(f'  最小  {float(ser.min()):>12,.0f}  ({float(ser.min())/CAPITAL*100:.2f}%)')

    print()
    blk('组合(10腿等权, 归一到 1 倍腿资金=100万) 占用保证金', port_daily)
    print()
    print(f'组合 名义额(保证金前) 平均 {float(port_not.mean()):,.0f} / '
          f'最大 {float(port_not.max()):,.0f} '
          f'(平均杠杆 {float(port_not.mean())/CAPITAL:.3f})')

    # 各腿汇总表
    tab = pd.DataFrame([{**v, 'leg': k} for k, v in all_summary.items()]).set_index('leg')
    tab.to_csv(os.path.join(_HERE, '_margin', 'margin_by_leg.csv'))
    port_daily.rename('margin').to_csv(os.path.join(_HERE, '_margin',
                                                    'margin_portfolio_daily.csv'),
                                       index_label='date')
    print('\n[margin] 明细已写 _margin/ (margin_by_leg.csv, margin_portfolio_daily.csv)')


if __name__ == '__main__':
    os.makedirs(os.path.join(_HERE, '_margin'), exist_ok=True)
    main()
