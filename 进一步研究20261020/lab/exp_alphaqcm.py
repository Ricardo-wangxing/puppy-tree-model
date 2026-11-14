# -*- coding: utf-8 -*-
"""方向⑤ · Stage-1 轻量原型：候选因子搜索 + 替代 reward + 安慰剂臂 + 过拟合温度计。

设计取舍（与 `docs/方向⑤_...过拟合论证.md` 的对应关系，务必如实记录）:
  - 本原型**不做 RL**，先用"算子枚举 + 随机采样"做候选生成（论证第 §4 步）。
  - **替代 reward（重要偏差，已声明）**: 真实 reward 应为"策略组合夏普增量"(需完整回测, 每个候选≈10分钟,
    不可用于搜索)。Stage-1 改用 **Entry 模型在"搜索-验证段"的 AUC 增量**（ΔAUC）作为替代 —— 它正是
    树要优化的判别量, 且**廉价**(每候选仅一次 depth-3 树拟合, 秒级)。真实 ΔSharpe 的验证留给 Stage-2
    (对 top-K 候选做 3 腿回测)。
  - **严格三段**: 因子搜索/训练只用 [2016,2020)；模型取舍只用 [2020,2021)；**测试年不参与任何选择**。
  - **安慰剂臂**: 同规模地评估"把候选因子随机打乱(跨品种/跨时间)"的候选, 作为噪声基准。
  - **过拟合温度计**: 同时记录**训练段 AUC**与**验证段 AUC**; 若随搜索推进 train 单调升而 val 先升后降 → 过拟合。

用法: python 进一步研究20261020/lab/exp_alphaqcm.py --stage1 [--n 400] [--out ...]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

S = None
T = None
TR0, TR1 = pd.Timestamp('2016-01-01'), pd.Timestamp('2020-01-01')
VA0, VA1 = pd.Timestamp('2020-01-01'), pd.Timestamp('2021-01-01')

# ---- 基元(仅用该品种自身、已完成 bar; 与主策略同相位口径) ----
PRIMS = ['r2', 'atr_pct', 'er', 'root_age', 'lag_dstar', 'lag_root_er',
         'aligned_ma_dev', 'pullback', 'move', 'rv6', 'mom3', 'mom6', 'mom12']
ROLLS = (3, 6, 12)


def _load_bars():
    """轻量数据: 仅 1min 指数面板 → 信号层(不加载合约层, 省 5.3GB)。"""
    import ts_data as D
    print('[⑤-1] 载入 1min 指数面板(≈3GB) ...', flush=True)
    p1m = D.load_index_1m()
    data = S.build_signal_layer(0, p1m)
    return data


def _primitives(data, feats):
    """构造每品种的基元表(index=该品种 2h bar)。"""
    b2h = data['b2h']
    c, a = b2h['close'], b2h['atr']
    out = {}
    for v in c.columns:
        f = feats[v]
        cc = c[v].dropna()
        if len(cc) < 200:
            continue
        ix = cc.index
        av = a[v].reindex(ix)
        d = f['_dir'].reindex(ix)
        df = pd.DataFrame(index=ix)
        r2 = np.log(cc.where(cc > 0)).diff()
        df['r2'] = r2
        df['atr_pct'] = av / cc
        df['er'] = f['er'].reindex(ix)
        df['root_age'] = f['root_age'].reindex(ix)
        df['lag_dstar'] = f['lag_dstar'].reindex(ix)
        df['lag_root_er'] = f['lag_root_er'].reindex(ix)
        df['aligned_ma_dev'] = f['aligned_ma_dev'].reindex(ix)
        df['pullback'] = f['pullback'].reindex(ix)
        df['move'] = f['move'].reindex(ix)
        df['rv6'] = r2.rolling(6, min_periods=4).std()
        df['mom3'] = d * (cc - cc.shift(3)) / av
        df['mom6'] = d * (cc - cc.shift(6)) / av
        df['mom12'] = d * (cc - cc.shift(12)) / av
        out[v] = df
    return out


def _cand_pool(n, rng):
    """候选生成: {双基元算子} ∪ {单基元滚动算子} ∪ {比例/差分}。返回 [(name, fn)]。"""
    ops2 = {'add': lambda x, y: x + y, 'sub': lambda x, y: x - y,
            'mul': lambda x, y: x * y, 'div': lambda x, y: x / y.replace(0, np.nan),
            'ratio': lambda x, y: x / (x.abs() + y.abs()).replace(0, np.nan)}
    pool = []
    for i, p in enumerate(PRIMS):
        for j, q in enumerate(PRIMS):
            if j <= i:
                continue
            for on, fn in ops2.items():
                pool.append((f'{on}({p},{q})', (lambda df, fn=fn, p=p, q=q: fn(df[p], df[q]))))
    for p in PRIMS:
        for k in ROLLS:
            pool.append((f'z_{p}_{k}',
                         (lambda df, p=p, k=k: (df[p] - df[p].rolling(k, min_periods=k // 2).mean()) /
                          df[p].rolling(k, min_periods=k // 2).std().replace(0, np.nan))))
            pool.append((f'd_{p}_{k}', (lambda df, p=p, k=k: df[p] - df[p].shift(k))))
    rng.shuffle(pool)
    return pool[:n]


def _fit_eval(prim, labels, use_cand=False):
    """在 [TR0,TR1) 训练 depth-3 树、在 [VA0,VA1) 评估; use_cand=True 时把 '__cand' 列并入特征。"""
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.metrics import roc_auc_score
    base = (S.XFEATS + ['__cand']) if use_cand else list(S.XFEATS)
    Xtr, ytr, Xva, yva = [], [], [], []
    for v, df in prim.items():
        lb = labels[v].reindex(df.index)
        le = pd.Series(df.index, index=df.index).shift(-T.HORIZON)   # 标签 embargo(与基准同口径)
        cols = base
        fm = df[cols].notna().all(axis=1) if all(c in df.columns for c in cols) else pd.Series(False, index=df.index)
        ok = lb.notna() & fm
        mtr = ok & (df.index >= TR0) & (df.index < TR1) & (le < TR1)
        mva = ok & (df.index >= VA0) & (df.index < VA1) & (le < VA1)
        if mtr.any():
            Xtr.append(df.loc[mtr, cols].values); ytr.append(lb[mtr].values)
        if mva.any():
            Xva.append(df.loc[mva, cols].values); yva.append(lb[mva].values)
    if not Xtr or not Xva:
        return None, None, 0, 0
    Xtr, ytr = np.vstack(Xtr), np.concatenate(ytr)
    Xva, yva = np.vstack(Xva), np.concatenate(yva)
    if len(np.unique(ytr)) < 2 or len(np.unique(yva)) < 2:
        return None, None, len(Xtr), len(Xva)
    m = DecisionTreeClassifier(max_depth=3, min_samples_leaf=max(30, len(Xtr) // 200),
                               random_state=0).fit(Xtr, ytr)
    return (float(roc_auc_score(ytr, m.predict_proba(Xtr)[:, 1])),
            float(roc_auc_score(yva, m.predict_proba(Xva)[:, 1])), len(Xtr), len(Xva))


def stage1(n=400, seed=0, out=None):
    rng = np.random.RandomState(seed)
    data = _load_bars()
    feats = S.build_features_aw(data)
    labels = T.build_entry_labels(data, feats)
    prim = _primitives(data, feats)
    print(f'[⑤-1] 基元表 {len(prim)} 品种', flush=True)
    a_tr, a_va, ntr, nva = _fit_eval(prim, labels)
    print(f'[⑤-1] 基线(7 维): trainAUC {a_tr:.4f} | valAUC {a_va:.4f} | 训练 {ntr} 验证 {nva}',
          flush=True)
    pool = _cand_pool(n, rng)
    recs = []
    t0 = time.time()
    for i, (name, fn) in enumerate(pool):
        try:
            cols = {}
            for v, df in prim.items():
                try:
                    cols[v] = fn(df)
                except Exception:                       # noqa: BLE001
                    cols[v] = pd.Series(np.nan, index=df.index)
            prim2 = {v: df.assign(__cand=cols[v]) for v, df in prim.items()}
            tr, va, _, _ = _fit_eval(prim2, labels, use_cand=True)
            if tr is None:
                continue
            recs.append({'name': name, 'train_auc': tr, 'val_auc': va,
                         'd_train': tr - a_tr, 'd_val': va - a_va})
        except Exception:                               # noqa: BLE001
            continue
        if (i + 1) % 50 == 0:
            print(f'  [⑤-1] 进度 {i+1}/{len(pool)} ({time.time()-t0:.0f}s)', flush=True)
    # 安慰剂臂: 随机打乱候选列(跨品种/时间)
    plc = []
    for name, fn in pool[:min(len(pool), 60)]:
        cols = {}
        for v, df in prim.items():
            s = fn(df)
            cols[v] = pd.Series(rng.permutation(s.values), index=df.index)
        prim2 = {v: df.assign(__cand=cols[v]) for v, df in prim.items()}
        tr, va, _, _ = _fit_eval(prim2, labels, use_cand=True)
        if tr is not None:
            plc.append({'name': 'PLACEBO:' + name, 'train_auc': tr, 'val_auc': va,
                        'd_train': tr - a_tr, 'd_val': va - a_va})
    df = pd.DataFrame(recs).sort_values('d_val', ascending=False)
    dp = pd.DataFrame(plc)
    print('\n--- 方向⑤ Stage-1: 候选因子搜索(替代 reward = 验证段 Entry AUC 增量) ---')
    print(f'试验次数 N_trials = {len(df)}（+ 安慰剂 {len(dp)}） | 基线 valAUC {a_va:.4f}')
    print(df.head(10).to_string(index=False))
    if len(dp):
        print(f'安慰剂: N={len(dp)} | Δval 均值 {dp["d_val"].mean():+.4f} | '
              f'最大 {dp["d_val"].max():+.4f} | Δtrain 均值 {dp["d_train"].mean():+.4f}')
    print(f'真实候选: Δval 均值 {df["d_val"].mean():+.4f} | 最大 {df["d_val"].max():+.4f} | '
          f'Δtrain 均值 {df["d_train"].mean():+.4f} | 最大 {df["d_train"].max():+.4f}')
    print('过拟合温度计: 若"真实候选 Δtrain 显著为正 而 Δval ≤ 安慰剂" → 判为拟合噪声。')
    if out:
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, 'w', encoding='utf-8') as f:
            json.dump({'base': {'train_auc': a_tr, 'val_auc': a_va, 'n_train': ntr, 'n_val': nva},
                       'n_trials': len(df), 'candidates': recs, 'placebo': plc},
                      f, ensure_ascii=False, indent=2)
        print(f'[⑤-1] 明细已写 {out}')
    return df, dp


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='方向⑤ Stage-1 轻量因子搜索原型')
    ap.add_argument('--stage1', action='store_true')
    ap.add_argument('--n', type=int, default=400)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    S = C.import_strategy()
    import trend_strategy as T  # noqa: E402,F811
    globals()['S'] = S
    globals()['T'] = T
    stage1(n=a.n, seed=a.seed,
           out=os.path.join(C.RESULTS, 'exp_alphaqcm', 'stage1_details.json'))
