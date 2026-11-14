# -*- coding: utf-8 -*-
"""专用 worker: 训练窗长度(TS_TRAIN_YEARS, 由主策略原生支持) + 「冻结旧模型」稳定性。

冻结模型(TS_FROZEN_FROM=y0>0): 只用 [y0-3, y0-1) 训练 Entry 树、[y0-1, y0) 定阈值、[y0-3, y0) 训练
  Danger 树, 之后 **不再重训**, 把同一套模型直接用到 y0..2026 的所有 bar 上。
  目的: 若"很久以前训练的老模型"用在很久之后的行情上仍能稳定盈利 → 收益来自"结构/普适的因果",
        而非"拟合近期风格"(直接回应"策略稳定性/非过拟合"的质疑)。
  注意: 冻结口径下 y0 之前的年份不交易 → 组合指标应看 y0 起的子窗(驱动侧用 oos_split=y0-01-01)。
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

FROZEN_FROM = int(os.environ.get('TS_FROZEN_FROM', '0'))


def _folds_frozen(S, T, data, feats, labels, liq2h, y0):
    """冻结口径的前推: 单套模型用于 [y0, end)。返回与 run_folds_aw 同形的 5 元组。"""
    idx30 = data['b30']['close'].index
    vars_list = list(feats.keys())
    tr0, tr1 = pd.Timestamp(f'{y0 - 3}-01-01'), pd.Timestamp(f'{y0 - 1}-01-01')
    va0, va1 = tr1, pd.Timestamp(f'{y0}-01-01')
    model, n_tr = S.train_entry_aw(feats, labels, tr0, tr1)
    prob = S.prob_series_aw(feats, model)
    pv = []
    for v in feats:
        f = feats[v]
        lb = labels[v].reindex(f.index)
        m = lb.notna() & (f.index >= va0) & (f.index < va1)
        if S.LABEL_PURGE:
            le = pd.Series(f.index, index=f.index).shift(-T.HORIZON)
            m = m & (le < va1)
        if m.any():
            pv.append(pd.DataFrame({'p': prob[v][m], 'y': lb[m]}))
    thr = 0.5
    if pv:
        pv = pd.concat(pv)
        g = pv.loc[pv['y'] == 1, 'p']
        if len(g):
            thr = float(np.nanmedian(g))
    sel_all, p30_all = {}, {}
    for v in vars_list:
        p = prob[v]
        dv = feats[v]['_dir'].reindex(p.index)
        base = (p >= thr) & dv.notna() & (dv != 0)
        if liq2h is not None and len(liq2h) and v in liq2h.columns:
            lqv = liq2h[v].reindex(p.index).fillna(False).astype(bool)
        else:
            lqv = pd.Series(True, index=p.index)
        sel_all[v] = (base & lqv).fillna(False).astype(bool)
        p30_all[v] = prob[v].reindex(idx30).values
    gate = {v: (prob[v].reindex(feats[v].index) >= thr).fillna(False) for v in feats}
    X, y, names = T._collect_danger_samples(
        data, feats, {'leaf_ok': gate}, train_end=va1, train_start=tr0,
        purge_bars=(T.HORIZON if S.LABEL_PURGE else 0))
    from sklearn.tree import DecisionTreeClassifier
    dm = DecisionTreeClassifier(max_depth=3, min_samples_leaf=max(30, len(X) // 200),
                                random_state=0).fit(X, y)
    years = [Y for Y in T.WF_YEARS if Y >= y0]
    eok = {Y: {v: sel_all[v] for v in vars_list} for Y in years}
    dbad = {Y: {'model': dm, 'feat_names': names} for Y in years}
    p30 = {Y: dict(p30_all) for Y in years}
    info = {Y: {'n_train': n_tr, 'thr': round(thr, 3), 'frozen_from': y0, 'danger_n': len(X)}
            for Y in years}
    diag = {'imp': pd.DataFrame(), 'thr': {y0: thr}, 'sel_prob': pd.Series(dtype=float),
            'liq_drop': 0}
    print(f'[frozen] from={y0} | Entry训练 {n_tr} | thr {thr:.3f} | Danger样本 {len(X)}',
          flush=True)
    return eok, dbad, info, diag, p30


if __name__ == '__main__':
    S = C.import_strategy()
    if FROZEN_FROM > 0:
        import trend_strategy as T
        S.run_folds_aw = (lambda data, feats, labels, liq2h=None:
                          _folds_frozen(S, T, data, feats, labels, liq2h, FROZEN_FROM))
        print(f'[worker_cadence] 冻结模型口径 from={FROZEN_FROM}', flush=True)
    else:
        print(f'[worker_cadence] 训练窗长度 TS_TRAIN_YEARS={os.environ.get("TS_TRAIN_YEARS","2")}',
              flush=True)
    C.worker_main()
