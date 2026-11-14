# -*- coding: utf-8 -*-
"""专用 worker: Entry 标签变体（方向②）——读 TS_LABEL_VARIANT, 打补丁后跑单腿。

变体（全部保持"只用未来 HORIZON 根 2h bar + Episode 内排序 Top20/Bottom20"的因果骨架）:
  q1 现状      : quality = MFE/ATR − |MAE|/ATR（未来 12 根 2h 的方向化振幅差）
  q2 终点位移  : quality = dir×(C_{t+H}−C_t)/ATR（只看终点、少看路径）
  q3 路径效率  : quality = dir×(C_{t+H}−C_t) / Σ|ΔC|（净位移/总行程, 趋势纯度）
  q4 风险调整  : quality = MFE / (|MAE| + ATR)
  q6 多尺度    : quality = Σ_{H∈{6,12,24}} (MFE_H/ATR − |MAE_H|/ATR)（要求三者齐全）
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

VARIANT = os.environ.get('TS_LABEL_VARIANT', 'q1')
H = 12


def _excursion(c, h, l, d, HH):
    """未来 HH 根 2h bar 的方向化 MFE/MAE（与主策略 build_entry_labels 同口径）。"""
    mfe = pd.Series(np.nan, index=c.index)
    mae = pd.Series(np.nan, index=c.index)
    for k in range(1, HH + 1):
        fh = h.shift(-k) - c
        fl = l.shift(-k) - c
        mfe = (fh * d).combine(mfe, np.fmax)
        mae = (fl * d).combine(mae, np.fmin)
    return mfe, mae


def _quality(variant, c, h, l, a, d):
    """按变体计算 quality Series（与 c 同索引; 边界: 未来不足 → NaN）。"""
    if variant == 'q1':
        mfe, mae = _excursion(c, h, l, d, H)
        return (mfe / a) - (-mae / a)
    if variant == 'q2':
        return d * (c.shift(-H) - c) / a
    if variant == 'q3':
        s = c.diff().abs()
        path = pd.concat([s.shift(-k) for k in range(1, H + 1)],
                         axis=1).sum(axis=1, min_count=H)
        return d * (c.shift(-H) - c) / path.replace(0, np.nan)
    if variant == 'q4':
        mfe, mae = _excursion(c, h, l, d, H)
        return mfe / ((-mae) + a).replace(0, np.nan)
    if variant == 'q6':
        q = None
        for HH in (6, 12, 24):
            mfe, mae = _excursion(c, h, l, d, HH)
            qh = (mfe / a) - (-mae / a)
            q = qh if q is None else q.add(qh)      # 任一缺失→NaN(要求三尺度齐全)
        return q
    raise ValueError(f'未知标签变体: {variant}')


def build_labels(data, feats, variant):
    """按变体构造 Entry 训练标签（Episode 内 rank(pct) → ≤20% 记 0 / ≥80% 记 1 / 其余 NaN）。"""
    import puppy_core as PS
    b2h = data['b2h']
    close2, high2, low2, atr2 = b2h['close'], b2h['high'], b2h['low'], b2h['atr']
    ep_id_by_day = data['episode']['ep_id']
    labs = {}
    for v in close2.columns:
        c = close2[v].dropna()
        if c.empty:
            labs[v] = pd.Series(dtype=float)
            continue
        ixv = c.index
        h = high2[v].reindex(ixv)
        l = low2[v].reindex(ixv)
        a = atr2[v].reindex(ixv)
        d = feats[v]['_dir']
        q = _quality(variant, c, h, l, a, d)
        td = pd.DatetimeIndex(PS.map_trade_date(ixv))
        epv = pd.Series(ep_id_by_day[v].reindex(td).values, index=ixv)
        lab = pd.Series(np.nan, index=ixv)
        m = q.notna() & (epv.values >= 0) & (d.notna()).values
        sub = pd.DataFrame({'q': q[m], 'ep': epv[m]})
        if len(sub):
            pct = sub.groupby('ep')['q'].rank(pct=True)
            lab[m] = np.where(pct <= 0.2, 0.0, np.where(pct >= 0.8, 1.0, np.nan))
        labs[v] = lab
    return pd.DataFrame(labs)


if __name__ == '__main__':
    C.import_strategy()                    # 先把策略/依赖 import 完(含 trend_strategy)
    import trend_strategy as T
    T.build_entry_labels = lambda data, feats: build_labels(data, feats, VARIANT)
    print(f'[worker_label] 变体={VARIANT}', flush=True)
    C.worker_main()
