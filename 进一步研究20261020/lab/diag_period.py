# -*- coding: utf-8 -*-
"""⑥-D / ⑥-E 纯诊断(不改策略, 零过拟合风险):

  ⑥-D 容量/成本: 由组合 trades.csv 计算年化换手、平均持仓天数、成本拖累; 由平方根冲击模型给出
                 容量口径(AUM_max ≈ X·ADV·250/Turnover, 需 ADV 数据)。
  ⑥-E 共同因子 vs 个体成分的 VR(q) 结构: 用池内等权日收益作共同因子 f_t, 残差作 idio;
                 分别算 VR(q), 检验"共同因子在中尺度趋势性(VR>1)、个体成分均值回复(VR<1)"。

用法: python 进一步研究20261020/lab/diag_period.py [--xroot ../ts_xsec] [--out <报告路径>]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import puppy_core as P  # noqa: E402

CAPITAL = 1_000_000.0


def turnover_report(xroot, legs):
    """由各腿 trades.csv 汇总: 年化换手、平均持仓天数、总成本拖累(夏普单位近似)。"""
    rows = []
    tot_cost = 0.0
    tot_tr = 0
    pos_days = 0.0
    n_days = 0
    for k in legs:
        tp = os.path.join(xroot, f'leg_{k}', 'trades.csv')
        dp = os.path.join(xroot, f'leg_{k}', 'daily_account.csv')
        if not os.path.exists(tp):
            continue
        t = pd.read_csv(tp)
        t['date'] = pd.to_datetime(t['date'], format='mixed')
        t['unit'] = t['variety'].map(lambda v: P.TRADE_UNITS.get(v, np.nan))
        t['notional'] = t['quantity'] * t['price'] * t['unit']
        t['cost'] = pd.to_numeric(t['commission'], errors='coerce').fillna(0) + \
            pd.to_numeric(t['slippage'], errors='coerce').fillna(0)
        tot_cost += float(t['cost'].sum())
        tot_tr += len(t)
        yr = t.groupby(t['date'].dt.year)['notional'].sum() / CAPITAL
        if os.path.exists(dp):
            d = pd.read_csv(dp, parse_dates=['date'])
            n_days = max(n_days, int(pd.DatetimeIndex(d['date']).normalize().nunique()))
            pos_days += float(pd.to_numeric(d['positions'], errors='coerce').fillna(0).sum())
        for y, v in yr.items():
            rows.append((k, int(y), float(v)))
    df = pd.DataFrame(rows, columns=['leg', 'year', 'turnover'])
    g = df.groupby('year')['turnover'].mean() if len(df) else pd.Series(dtype=float)
    n_legs = len([k for k in legs if os.path.exists(os.path.join(xroot, f'leg_{k}', 'trades.csv'))])
    print('\n--- ⑥-D 换手 / 成本诊断(各腿等权平均; 单边换手 = 名义/初始资金) ---')
    print(f'腿数 {n_legs} | 总成交 {tot_tr} 笔 | 总成本 {tot_cost/1e4:,.0f} 万元 '
          f'(= 组合年均 {tot_cost/n_legs/ (n_days/250) /CAPITAL:.1%} 腿资金)')
    if len(g):
        print('逐年单边换手: ' + ', '.join(f'{int(y)}:{v:.1f}' for y, v in g.items()))
        print(f'全期年均单边换手 ≈ {g.mean():.1f} 次/年 → 隐含平均持仓 ≈ '
              f'{250/max(g.mean(),1e-9):.1f} 个交易日(单边口径)')
    if n_legs and n_days:
        print(f'总持仓天数 {pos_days:,.0f} | 总平仓 {tot_tr} → 平均持仓 ≈ '
              f'{pos_days/max(tot_tr,1):.2f} 个腿-日')
    print('容量口径(资料 C15): AUM_max ≈ X · ADV · 250 / Turnover；若取 X=5%(单边占 ADV)、'
          'Turnover≈上式年均值, 则 AUM_max ≈ 每品种 ADV × 常数(需 ADV 数据代入)')
    lines = ['## ⑥-D 换手/成本诊断', '',
             f'- 腿数 {n_legs} | 总成交 {tot_tr} 笔 | 总成本 {tot_cost/1e4:,.0f} 万元 '
             f'(≈ 组合年均 {tot_cost/n_legs/(n_days/250)/CAPITAL:.1%} 腿资金)']
    if len(g):
        lines.append('- 逐年单边换手: ' + ', '.join(f'{int(y)}:{v:.1f}' for y, v in g.items()))
        lines.append(f'- 全期年均单边换手 ≈ **{g.mean():.1f} 次/年** → 隐含平均持仓 ≈ '
                     f'**{250/max(g.mean(),1e-9):.1f} 个交易日**(单边口径)')
    lines.append('- 容量口径: `AUM_max ≈ X · ADV · 250 / Turnover`（需 ADV 代入；'
                 '可结合已有滑点敏感性 1/2/3/5 tick 结论）')
    return lines


def vr_profile(qs=(2, 5, 10, 20, 60), win=120, start='2015-01-01', end='2026-09-02'):
    """⑥-E: 池内等权共同因子 vs 个体成分的 VR(q) 曲线(日频, 滚动 win)。"""
    import ts_data as D
    print('\n[diag] 载入 1min 指数面板(用于日线收盘, ≈3GB) ...', flush=True)
    panels = D.load_index_1m()
    close = panels['close']
    idx = close.index
    m = (idx >= pd.Timestamp(start)) & (idx <= pd.Timestamp(end) + pd.Timedelta(days=1))
    close = close.loc[m]
    td = pd.DatetimeIndex(P.map_trade_date(close.index))
    dc = close.groupby(td).last()
    dc.index = pd.DatetimeIndex(dc.index)
    r = np.log(dc.where(dc > 0)).diff().iloc[1:]
    r = r.dropna(how='all')
    f = r.mean(axis=1)                      # 共同因子(池内等权日收益)
    idio = r.sub(f, axis=0)                 # 个体成分

    def _vr_full(x, q):
        """标准方差比(Lo–MacKinlay 重叠样本口径): VR(q)=σ_c²(q)/(q·σ_a²)。

        σ_a² = 单期收益样本方差; σ_c²(q) = 重叠 q 期和的样本方差(除以 M=n-q+1)。
        边界: 样本不足 → NaN。说明: 不用"逐窗比值再平均"(那是比值的均值, 有偏)。
        """
        v = x.dropna().values
        n = len(v)
        if n < q + 20:
            return np.nan
        mu = v.mean()
        dev = v - mu
        sa2 = (dev ** 2).sum() / (n - 1)
        cs = np.concatenate([[0.0], np.cumsum(v)])
        o = cs[q:] - cs[:-q]
        oc = o - q * mu
        sc2 = (oc ** 2).sum() / len(o)
        return float(sc2 / (q * sa2)) if sa2 > 0 else np.nan

    out = {'factor': {}, 'idio': {}}
    for q in qs:
        out['factor'][q] = _vr_full(f, q)
        vals = [_vr_full(idio[c], q) for c in idio.columns if idio[c].notna().sum() > q + 20]
        out['idio'][q] = float(np.nanmean(vals)) if vals else np.nan
    print('\n--- ⑥-E VR(q) 结构(日频, 全样本标准口径, 池内等权) ---')
    print(f"{'q':>4} {'共同因子 VR':>12} {'个体成分 VR':>12}")
    for q in qs:
        print(f'{q:>4} {out["factor"][q]:>12.3f} {out["idio"][q]:>12.3f}')
    mk = [v for v in out['factor'].values() if np.isfinite(v)]
    iv = [v for v in out['idio'].values() if np.isfinite(v)]
    if mk and iv:
        print(f'共同因子 均值 {(sum(mk)/len(mk)):.3f} | 个体成分 均值 {(sum(iv)/len(iv)):.3f} '
              f'(资料预期: 因子中尺度>1、个体<1 且随 q 递减)')
    return out


def main():
    ap = argparse.ArgumentParser(description='⑥-D/E 纯诊断')
    ap.add_argument('--xroot', default=os.path.join(C.ROOT, 'ts_xsec'))
    ap.add_argument('--legs', type=int, nargs='*', default=None)
    ap.add_argument('--out', default=os.path.join(C.RESULTS, 'diag_period_report.md'))
    a = ap.parse_args()
    legs = a.legs or list(range(10))
    print(f'[diag] xroot={a.xroot}')
    tlines = turnover_report(a.xroot, legs)
    res = vr_profile()
    lines = ['# ⑥-D/E 纯诊断报告（换手·容量 + VR(q) 结构）', '',
             f'> 数据源: `{a.xroot}` 与 `ts_data.load_index_1m()`（只读）。', '',
             *tlines, '',
             '## ⑥-E VR(q)：共同因子 vs 个体成分（日频, 全样本标准口径）', '',
             '| q | 共同因子 VR | 个体成分 VR |', '|---|---|---|']
    for q in (2, 5, 10, 20, 60):
        lines.append(f'| {q} | {res["factor"][q]:.3f} | {res["idio"][q]:.3f} |')
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'[diag] 报告已写 {a.out}')


if __name__ == '__main__':
    main()
