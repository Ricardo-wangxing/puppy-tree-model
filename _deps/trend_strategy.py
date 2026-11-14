# -*- coding: utf-8 -*-
"""树模型趋势策略（Root – Entry – Dynamic Stop）· 复现（100万·框架口径）

复现自 puppy_strategy/十一课文档《树模型下的趋势策略》主干定稿:
  分层状态机: Daily Root(趋势环境) → 2h Entry MetaTree(Top1 Entry State) →
  Danger Tree 驱动 Dynamic Stop Path → Rev2 日线结构退出。

数据源/回测框架/可视化: 沿用 jesse 定稿（见 puppy_core.py）——同一 1min/15min
数据源、同一 metrics 口径(加法)、同一输出契约与同一套图表。

关键实现口径(与计划一致):
  - 研究价格 = KQ.i@ 持仓量加权指数(1min 指数缓存 → 派生 30min/2h)
  - 30min/2h K线: 1min 指数按交易日 resample(closed/label=right); 仅日盘
  - 品种池 = 文档29商品(TREND_POOL, 剔除贵金属/有色)
  - Root: ER(D)=|C_t-C_{t-D+1}|/Σ|ΔC|, D∈[20,120], ER≥0.5 取最大D*, 方向=净位移;
          day d 仅用 Root_{d-1}(因果)
  - Episode: 方向持续且 Root 有效则同一 episode, root_age 递增; 失效/翻向→新episode
  - Entry: 未来12根2h 的 MFE/MAE 构造 quality, Episode 内排序 Top20%=Good/Bottom20%=Bad,
           中60%不训练; DecisionTreeClassifier(max_depth=3); Top1=最优叶(Good占比最高)
  - Danger: 标签按未来事件先后(先推进MFE约1ATR→0; 先回吐 max(1ATR,50%MFE)→1)
  - Dynamic Stop: p分档推进 ≤0/0.10/0.25/0.50 ATR, 目标缓冲 ≈4/3/3/1.5 ATR; 单调
  - 执行: 2h 收盘确认 → 下一根30min开盘; 30min 内不利顺序优先; Rev2 两日反向收盘→次日30min开盘
  - 成本: 框架口径(手续费万1 + 市价腿1tick滑点); 合约级(真实主力/乘数/跳点/涨跌停)
  - 仓位: 每品种至多1仓; 名义=本金×LEV_PER_POS(10%); 动态止损管出场
  - 研究区间: 2016-01-05 ~ 2026-09-02(含训练段 2016-2021, 与文档一致, 不作OOS)

运行: python trend_strategy.py [--legs-only | --portfolio-only | --viz-only]
输出: ./leg_trend/ | ./portfolio/  (performance.png/execution.png/summary.txt/...)
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
# ★初稿就近复制版: puppy_core 已就近复制 → 仅指向本目录
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import puppy_core as P                                                # noqa: E402
from sklearn.tree import DecisionTreeClassifier                       # noqa: E402

# ---- 冻结参数 ----
D_MIN, D_MAX = 20, 120
ER_THR = 0.5
MA_WIN = 60
PB_WIN = 20            # pullback 窗口(2h根)
ER2H_WIN = 20          # 局部2h路径效率窗口
MOVE_WIN = 6           # aligned_move 窗口(2h根)
HORIZON = 12           # Entry/Danger 标签的前视2h根数
ATRN = 20
TRAIN_DATA_START = '2012-01-01'        # 训练可见数据最早(本地1min指数缓存自2012)
BACKTEST_START = '2015-01-01'          # 回测期与 jesse 定稿一致(2015-01-01~2026-09-02)
WF_YEARS = list(range(2015, 2027))     # 前推(扩展窗)重训: 交易年Y仅用 <Y-01-01 数据训练
COST_MODE = 'framework'                # 本地框架合约口径: 手续费万1 + 市价腿1tick滑点
CAPITAL = 1_000_000
USE_LIMITS = True                      # 涨跌停判定开关(True=启用; 仅用于幂等对照, 默认启用)
LEV_PER_POS = 0.10     # 单仓名义=本金×10%(合约级整数手; 开发者0.0456%风险预算为指数级, 合约级会退化)
STOP_ADV = {0: 0.0, 1: 0.10, 2: 0.25, 3: 0.50}    # 各档每次最多推进(ATR)
STOP_BUF = {0: 4.0, 1: 4.0, 2: 3.0, 3: 1.5}       # 目标缓冲(ATR, 相对MFE峰值锚)
END = P.END
OUT_ROOT = os.path.join(_HERE, 'leg_trend')
LEGS = [('trend', 'trend', None, 'close', CAPITAL)]
VI_COLS = sorted(set(P.C.TRADE_UNIVERSE) | set(P.TREND_POOL))   # 归因/权重输出列并集


def _atr(high, low, close, n=ATRN):
    """ATR(ewm span=n) 面板。

    Args: high/low/close(DataFrame 同形)
    Returns: DataFrame ATR
    算法: TR=max(H-L, |H-C1|, |L-C1|); ATR=TR.ewm(span=n, adjust=False).mean()
    边界: 首行 NaN 自然传导
    """
    pc = close.shift(1)
    tr = (high - low)
    tr = tr.where(tr >= (high - pc).abs(), (high - pc).abs())
    tr = tr.where(tr >= (low - pc).abs(), (low - pc).abs())
    return tr.ewm(span=n, adjust=False).mean()


def _atr_by_var(high, low, close, n=ATRN):
    """逐品种 ATR(在各自"非空bar序列"上计算, 避免联合索引空洞污染rolling/ewm)。

    Args: high/low/close(DataFrame 同形, 联合索引含品种空洞NaN), n(ewm span)
    Returns: DataFrame(同形) ATR
    算法: 对每品种取 close 非空子序列(该品种真实bar), 仅在其上算 TR/ATR, 再回填原索引
    边界: 品种全空→全NaN
    说明: 2h 联合索引每日含约6个clock桶, 单品种仅在其中约3桶有bar; 直接在全索引上
          做 shift/rolling 会跨空洞错位, 故必须逐品种计算。
    """
    res = pd.DataFrame(np.nan, index=close.index, columns=close.columns, dtype=float)
    for c in close.columns:
        cl = close[c].dropna()
        if cl.empty:
            continue
        ix = cl.index
        h = high[c].reindex(ix)
        l = low[c].reindex(ix)
        pc = cl.shift(1)
        tr = (h - l).abs()
        tr = tr.where(tr >= (h - pc).abs(), (h - pc).abs())
        tr = tr.where(tr >= (l - pc).abs(), (l - pc).abs())
        res[c] = tr.ewm(span=n, adjust=False).mean().reindex(close.index)
    return res


def _per_var_er(close2, win):
    """逐品种 2h 路径效率 ER(在各自非空序列上计算)。

    Args: close2(DataFrame 2h收盘, 联合索引含空洞), win(int)
    Returns: DataFrame 同形 ER; 边界: 非空bar不足win→NaN
    """
    res = pd.DataFrame(np.nan, index=close2.index, columns=close2.columns, dtype=float)
    for c in close2.columns:
        s = close2[c].dropna()
        if len(s) < win:
            continue
        res[c] = _er(s, win).reindex(close2.index)
    return res


def _er(close, win):
    """滚动路径效率 ER=|C_t-C_{t-win+1}| / Σ|ΔC|。

    Args: close(DataFrame), win(int); Returns: DataFrame ER
    算法: 分子=|close-close.shift(win-1)|, 分母=diff().abs().rolling(win-1).sum()
    边界: 分母0→NaN
    """
    num = (close - close.shift(win - 1)).abs()
    den = close.diff().abs().rolling(win - 1).sum()
    return num / den.replace(0, np.nan)


# ============================================================
# 涨跌停判定(照搬框架 data_layer.can_trade: 任一板触价即禁, 不论方向)
# ============================================================
def limit_ok(limits, sym, td, direction, price):
    """涨跌停可成交判定(与 jesse 框架 can_trade 完全同源, 保守口径)。

    Args:
        limits(dict|None): (合约, 交易日)→(up_limit, down_limit) 查找表
            (puppy_core.build_limits_lookup 构建); None/空 → fail-open
        sym(str): 合约代码; td(交易日 Timestamp); direction(+1=买/-1=卖)
        price(float): 拟成交价
    Returns:
        bool(True=可成交)
    算法:
        1. 取 (sym, td) 的 up_limit/down_limit(缺失 → 双 NaN);
        2. 调 P.can_trade(direction, price, up, dn): price>=up 或 price<=down 即禁
           (不论方向, 与框架既定设计一致);
    边界:
        - limits 缺失/price 非有限 → True(不拦截, fail-open, 保证"关闭对照"与冒烟可跑);
        - 双板 NaN(无当日涨跌停数据) → True(框架 can_trade 原生语义)。
    """
    if not USE_LIMITS or not limits or sym is None or not np.isfinite(price):
        return True
    up, dn = limits.get((str(sym), pd.Timestamp(td).normalize()),
                        (np.nan, np.nan))
    return bool(P.can_trade(int(direction), float(price), up, dn))


# ============================================================
# 数据加载
# ============================================================
def load_data():
    """加载本策略所需的全部数据。

    Args: 无
    Returns: dict(b30,b2h: dict的OHLC+atr; daily_close; root; episode;
                  con30_by_symbol; main_map; dclose)
    算法: 1) 派生 30min/2h 指数面板(TREND_POOL) + ATR
          2) daily_close=30min收盘按交易日last; Daily Root/Episode
          3) 30min 合约bar(全池) 按symbol切片; 主力映射; 每日合约收盘
    边界: 缺失品种自动落选
    """
    pool = P.TREND_POOL
    print('[data] 加载 30min/2h 指数面板 ...', flush=True)
    b30p = P.build_index_bars('30min', varieties=pool, start=TRAIN_DATA_START)
    b2hp = P.build_index_bars('2h', varieties=pool, start=TRAIN_DATA_START)
    b30 = {k: b30p[k] for k in ['open', 'high', 'low', 'close']}
    b2h = {k: b2hp[k] for k in ['open', 'high', 'low', 'close']}
    b30['atr'] = _atr_by_var(b30['high'], b30['low'], b30['close'])
    b2h['atr'] = _atr_by_var(b2h['high'], b2h['low'], b2h['close'])
    daily_close = P.daily_close_from_bars(b30['close'])
    daily_atr = _atr_by_var(daily_close, daily_close, daily_close)   # 日线ATR(简式)
    ma_daily = daily_close.apply(lambda s: s.rolling(MA_WIN).mean())  # 逐品种MA60
    print('[data] 计算 Daily Root ...', flush=True)
    root = compute_daily_root(daily_close)
    print('[data] 计算 Root Episode ...', flush=True)
    episode = compute_episodes(root)
    print('[data] 加载合约bar与主力映射 ...', flush=True)
    cache = P.load_grid_cache_ro()
    con30 = P.build_30min_contract_bars(cache)
    con30 = con30.assign(
        variety=con30['symbol'].str.extract(r'([A-Za-z]+)', expand=False)
                                .map(P._std_variety))
    con30 = con30[con30['variety'].isin(pool)]
    con30_by_symbol = {s: g.set_index('datetime').sort_index()
                       for s, g in con30.groupby('symbol')}
    dclose = con30.groupby(['symbol', 'trade_date'])['close'].last().to_dict()
    main_map = P.build_main_contract_map(cache, universe=pool)
    limits = P.build_limits_lookup(cache, symbols=set(con30['symbol'].unique()))
    return {'b30': b30, 'b2h': b2h, 'daily_close': daily_close,
            'daily_atr': daily_atr, 'ma_daily': ma_daily, 'root': root,
            'episode': episode, 'con30_by_symbol': con30_by_symbol,
            'main_map': main_map, 'dclose': dclose, 'cache': cache,
            'limits': limits, 'delist': cache.get('delist_map', {})}


# ============================================================
# 第一层: Daily Root
# ============================================================
def compute_daily_root(daily_close):
    """Daily Root: 每(交易日,品种)的 {valid, dstar, er, dir}。

    Args: daily_close(DataFrame index=交易日, cols=品种)
    Returns: dict{valid(DataFrame bool), dstar(DataFrame float), er, dir(DataFrame ±1/0)}
    算法: 对每个 D∈[20,120] 计算 ER 矩阵; 取满足 ER>=0.5 的最大 D 为 D*;
          方向 = sign(C_t - C_{t-D*+1}); 无满足→valid=False
    边界: 历史不足→NaN→valid False
    """
    cols = daily_close.columns
    idx = daily_close.index
    bestD = pd.DataFrame(np.nan, index=idx, columns=cols)
    bestER = pd.DataFrame(np.nan, index=idx, columns=cols)
    bestDir = pd.DataFrame(0.0, index=idx, columns=cols)
    for D in range(D_MIN, D_MAX + 1):
        er = _er(daily_close, D)
        disp = daily_close - daily_close.shift(D - 1)
        ok = (er >= ER_THR) & disp.notna()
        # 取最大D: 从大到小覆盖, 小D不覆盖大D已写入的有效值
        upd = ok & (bestD.isna())
        bestD = bestD.mask(upd, float(D))
        bestER = bestER.mask(upd, er)
        bestDir = bestDir.mask(upd, np.sign(disp))
    valid = bestD.notna()
    return {'valid': valid, 'dstar': bestD, 'er': bestER, 'dir': bestDir}


def compute_episodes(root):
    """在线维护 Root Episode(假设A1): 方向持续且Root有效→同一 episode, root_age递增。

    Args: root(compute_daily_root 结果)
    Returns: dict{ep_id(DataFrame int, -1=无episode), root_age(DataFrame int)}
    算法: 逐品种按交易日顺序: 当日 valid 且 方向==上日方向 → 延续(age+1);
          否则(失效或翻向)→ 新episode(若valid) age=0; 失效→ep_id=-1
    边界: 首日/无历史→无episode
    """
    valid, dirv = root['valid'], root['dir']
    idx = valid.index
    ep_id = pd.DataFrame(-1, index=idx, columns=valid.columns)
    age = pd.DataFrame(0, index=idx, columns=valid.columns)
    for c in valid.columns:
        cur_ep, cur_age = -1, 0
        vprev, dprev = False, 0.0
        ep_no = 0
        for t in idx:
            v, d = bool(valid.at[t, c]), float(dirv.at[t, c])
            if v:
                if cur_ep >= 0 and d == dprev and vprev:
                    cur_age += 1
                else:
                    ep_no += 1
                    cur_ep, cur_age = ep_no, 0
            else:
                cur_ep, cur_age = -1, 0
            ep_id.at[t, c] = cur_ep
            age.at[t, c] = cur_age if v else 0
            vprev, dprev = v, d
    return {'ep_id': ep_id, 'root_age': age}


# ============================================================
# 第二层: Entry 特征/标签/训练
# ============================================================
def _broadcast_daily_to_2h(daily_df, labels):
    """把日频因子按交易日广播到2h bar索引(用前一日已完成值, 因果)。

    Args: daily_df(DataFrame index=交易日), labels(2h bar DatetimeIndex)
    Returns: DataFrame(index=labels, cols同daily_df)
    算法: 先 shift(1)(仅用前一日已完成) → map_trade_date(labels) 取当日值
    边界: 无交易日→NaN
    """
    td = P.map_trade_date(labels)
    shifted = daily_df.shift(1)
    out = shifted.reindex(pd.DatetimeIndex(td))
    out.index = labels
    return out


def build_entry_features(data):
    """构造 Entry MetaTree 特征表(每品种, 每2h bar)。

    Args: data(load_data 结果)
    Returns: dict{variety: DataFrame(index=2h bar, cols=[root_age,lag_dstar,
             lag_root_er,aligned_ma_dev,pullback,er,move])}
    算法:
        root_age/ep_id: 按bar所属交易日(当日已完成Root, 但Entry用2h状态→用前一日Root,
          故整体 shift(1) 后再映射) —— 与本策略"day d 只用 Root_{d-1}"一致
        lag_dstar/lag_root_er: 前一日D*/ER → 等价当日映射 shifted
        aligned_ma_dev: 前一日 (MA60-close)/日ATR × 方向
        pullback: 2h 近PB_WIN根顺势回撤 / 2h ATR
        er: 2h 近ER2H_WIN根路径效率
        move: 方向 × 近MOVE_WIN根位移 / 2h ATR
    边界: 缺日因子→NaN
    """
    b2h, root, ep = data['b2h'], data['root'], data['episode']
    root_age_prev = _broadcast_daily_to_2h(ep['root_age'].astype(float), b2h['close'].index)
    dstar_prev = _broadcast_daily_to_2h(root['dstar'], b2h['close'].index)
    er_prev = _broadcast_daily_to_2h(root['er'], b2h['close'].index)
    dir_prev = _broadcast_daily_to_2h(root['dir'], b2h['close'].index)
    ma_dev = (data['ma_daily'] - data['daily_close']) / data['daily_atr']
    ma_dev_prev = _broadcast_daily_to_2h(ma_dev, b2h['close'].index)
    aligned_ma_dev = ma_dev_prev * dir_prev
    close2, high2, low2, atr2 = b2h['close'], b2h['high'], b2h['low'], b2h['atr']
    er2 = _per_var_er(close2, ER2H_WIN)
    out = {}
    for v in close2.columns:
        c = close2[v].dropna()                     # 该品种自身2h bar序列(去空洞)
        ixv = c.index
        h = high2[v].reindex(ixv)
        l = low2[v].reindex(ixv)
        a = atr2[v].reindex(ixv)
        dv = dir_prev[v].reindex(ixv)
        runmax = h.rolling(PB_WIN, min_periods=1).max()
        runmin = l.rolling(PB_WIN, min_periods=1).min()
        ext = runmax.where(dv.values == 1, runmin)
        pullback = ((ext - c) * dv) / a
        move = dv * (c - c.shift(MOVE_WIN)) / a
        f = pd.DataFrame({
            'root_age': root_age_prev[v].reindex(ixv),
            'lag_dstar': dstar_prev[v].reindex(ixv),
            'lag_root_er': er_prev[v].reindex(ixv),
            'aligned_ma_dev': aligned_ma_dev[v].reindex(ixv),
            'pullback': pullback, 'er': er2[v].reindex(ixv),
            'move': move}, index=ixv)
        f['_dir'] = dv
        out[v] = f
    return out


def build_entry_labels(data, feats):
    """构造 Entry 训练标签(未来HORIZON根2h MFE/MAE, Episode内排序 Top/Bottom20%)。

    Args: data, feats(build_entry_features)
    Returns: DataFrame(index=2h bar, cols=品种) 值∈{1.0(Good),0.0(Bad),NaN(不训练)}
    算法: 每品种: 未来HORIZON根close的 dir*(max/min excursions)/atr2 → quality=MFE-|MAE|
          → 按 episode_id 分组 rank(pct) → <=0.2 Bad, >=0.8 Good, 其余 NaN
    边界: 未来不足HORIZON→NaN
    """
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
        mfe = pd.Series(np.nan, index=ixv)
        mae = pd.Series(np.nan, index=ixv)
        for k in range(1, HORIZON + 1):
            fh = h.shift(-k) - c
            fl = l.shift(-k) - c
            mfe = (fh * d).combine(mfe, np.fmax)
            mae = (fl * d).combine(mae, np.fmin)
        quality = (mfe / a) - (-mae / a)
        td = pd.DatetimeIndex(P.map_trade_date(ixv))
        epv = pd.Series(ep_id_by_day[v].reindex(td).values, index=ixv)
        lab = pd.Series(np.nan, index=ixv)
        m = quality.notna() & (epv.values >= 0) & (d.notna()).values
        sub = pd.DataFrame({'q': quality[m], 'ep': epv[m]})
        if len(sub):
            pct = sub.groupby('ep')['q'].rank(pct=True)
            lab[m] = np.where(pct <= 0.2, 0.0, np.where(pct >= 0.8, 1.0, np.nan))
        labs[v] = lab
    return pd.DataFrame(labs)


def train_entry_tree(data, feats, labels, train_end, train_start=TRAIN_DATA_START):
    """训练 Entry MetaTree(max_depth=3)并给出 Top1 叶判定函数。

    Args: data, feats, labels(build_entry_labels), train_end(训练截止排他时间),
          train_start(训练起点, 默认TRAIN_DATA_START)
    Returns: dict{model, top1_leaf, leaf_good, feat_names, leaf_ok(dict v→bool Series)}
    算法: 取 [train_start, train_end) 且有标签样本 fit; 各叶 Good 比例; Top1=比例最高叶;
          对全部2h状态 predict 叶→是否Top1(用于各年OOS交易)
    边界: 样本<50→raise
    """
    feat_names = ['root_age', 'lag_dstar', 'lag_root_er', 'aligned_ma_dev',
                  'pullback', 'er', 'move']
    t0, t1 = pd.Timestamp(train_start), pd.Timestamp(train_end)
    Xs, ys = [], []
    for v in feats:
        f = feats[v]
        lb = labels[v].reindex(f.index)          # 对齐到该品种自身2h索引
        m = lb.notna() & f[feat_names].notna().all(axis=1)
        m &= (f.index >= t0) & (f.index < t1)
        if m.any():
            Xs.append(f.loc[m, feat_names].values)
            ys.append(lb[m].values)
    X = np.vstack(Xs)
    y = np.concatenate(ys)
    if len(X) < 50:
        raise RuntimeError(f'Entry 训练样本不足: {len(X)}')
    model = DecisionTreeClassifier(max_depth=3, min_samples_leaf=max(30, len(X) // 200),
                                   random_state=0).fit(X, y)
    leaf_train = model.apply(X)
    good = pd.DataFrame({'leaf': leaf_train, 'y': y}).groupby('leaf')['y'].mean()
    top1_leaf = int(good.idxmax())
    n_train = len(X)
    print(f'[Entry] 训练样本 {n_train} | 叶数 {len(good)} | Top1叶 {top1_leaf} '
          f'(Good比例 {good.max():.3f}) | 叶Good比例\n{good.to_string()}', flush=True)
    leaf_ok = {}
    for v in feats:
        f = feats[v]
        m = f[feat_names].notna().all(axis=1)
        ok = pd.Series(False, index=f.index)
        if m.any():
            lf = model.apply(f.loc[m, feat_names].values)
            ok[m] = (lf == top1_leaf)
        leaf_ok[v] = ok
    return {'model': model, 'top1_leaf': top1_leaf, 'leaf_good': good,
            'feat_names': feat_names, 'leaf_ok': leaf_ok}


# ============================================================
# 第三层: Danger 特征/标签/训练
# ============================================================
def danger_ctx_features(data, feats, v):
    """Danger Tree 的上下文特征(与持仓无关部分, 每2h bar)。

    Args: data, feats, v(品种)
    Returns: DataFrame(index=2h bar, cols=[move_2h,move_6h,move_12h,vol_ratio,
             root_age,lag_dstar,lag_root_er,local_er])
    算法(对齐开发者 feature_importance.csv 的特征名):
        move_kh = 方向 × (close2[t]-close2[t-k]) / atr2[t]
        vol_ratio = atr2 / atr2.rolling(24).mean()(短/长波动比)
        root_age/lag_dstar/lag_root_er/local_er 直接取 feats(已 lag1 因果)
    边界: NaN 保留(调用方过滤)
    """
    b2h = data['b2h']
    close2, atr2 = b2h['close'], b2h['atr']
    f = feats[v]
    c = close2[v].dropna()                  # 该品种自身2h序列
    ixv = c.index
    a = atr2[v].reindex(ixv)
    d = f['_dir']
    out = pd.DataFrame(index=ixv)
    for k in (2, 6, 12):
        out[f'move_{k}h'] = d * (c - c.shift(k)) / a
    out['vol_ratio'] = a / a.rolling(24, min_periods=8).mean()
    out['root_age'] = f['root_age']
    out['lag_dstar'] = f['lag_dstar']
    out['lag_root_er'] = f['lag_root_er']
    out['local_er'] = f['er']
    return out


# Danger Tree 特征(名称与顺序, 对齐开发者 feature_importance.csv)
DANGER_FEATS = ['retracement', 'mfe_atr', 'current_profit_atr', 'mae_atr',
                'age_2h', 'move_2h', 'move_6h', 'move_12h', 'vol_ratio',
                'root_age', 'lag_dstar', 'lag_root_er', 'local_er']


def _collect_danger_samples(data, feats, entry, train_end, train_start=TRAIN_DATA_START,
                            purge_bars=0):
    """第一遍模拟(仅Entry+Rev2)采集 Danger 训练样本(仅取训练窗内状态)。

    Args: data, feats, entry(train_entry_tree), train_end,
          purge_bars(★2026-10-20 审计修复: 标签 embargo 根数; 0=关闭。Danger 标签前视 HORIZON
                     根 2h bar, 若样本 i 的"第 purge_bars 根未来 bar"越过段上界 train_end →
                     该样本的标签用到了下一段(验证/测试)的未来信息 → 提前停止采集)
    Returns: (X(ndarray), y(ndarray))
    算法: 逐品种模拟: 被 Entry 叶命中且 Root 有效时建仓, 每完成2h bar 记录
          (DANGER_FEATS 13维: retracement/mfe_atr/current_profit_atr/mae_atr/age_2h
           + move_2h/6h/12h/vol_ratio/root_age/lag_dstar/lag_root_er/local_er) 与其未来事件标签:
          先到达 anchor+≈1ATR → 0; 先回吐 max(1ATR,50%MFE) → 1
    边界: 未来不足→丢弃; purge_bars>0 时剔除"标签窗口越界"的段尾样本
    """
    b2h = data['b2h']
    close2, high2, low2 = b2h['close'], b2h['high'], b2h['low']
    feats_names = list(DANGER_FEATS)
    Xs, ys = [], []
    for v in close2.columns:
        f = feats[v]
        ctx = danger_ctx_features(data, feats, v)
        ok = entry['leaf_ok'][v]
        c = close2[v].dropna()
        if c.empty:
            continue
        ixv = c.index
        h = high2[v].reindex(ixv)
        l = low2[v].reindex(ixv)
        a = b2h['atr'][v].reindex(ixv)
        idx = ixv
        tend = pd.Timestamp(train_end)          # 只采训练窗内状态(前推), 越界即停
        in_pos = False
        entry_price = anchor = mfe = mae = 0.0
        hold = 0
        for i in range(len(idx)):
            t = idx[i]
            if t >= tend:
                break
            if purge_bars and (i + purge_bars) < len(idx) and idx[i + purge_bars] >= tend:
                break                           # ★embargo: 段尾样本的标签窗口已越过段上界
            if not in_pos:
                d0 = f['_dir'].iloc[i]
                if bool(ok.iloc[i]) and np.isfinite(d0) and d0 != 0 \
                        and np.isfinite(c.iloc[i]):
                    in_pos = True
                    entry_price = float(c.iloc[i])
                    mfe = mae = 0.0
                    hold = 0
                continue
            d = float(f['_dir'].iloc[i]) if np.isfinite(f['_dir'].iloc[i]) else 0.0
            if d == 0:                       # Root 失效 → 平
                in_pos = False
                continue
            cur = d * (float(c.iloc[i]) - entry_price)
            mfe = max(mfe, d * (float(h.iloc[i]) - entry_price))
            mae = min(mae, d * (float(l.iloc[i]) - entry_price))
            anchor = entry_price + mfe * d
            hold += 1
            atr = float(a.iloc[i])
            # ---- 标签: 未来 HORIZON 根事件先后 ----
            fav_thr = mfe + 1.0 * atr                       # 再推进约1ATR
            danger_retr = max(1.0 * atr, 0.5 * mfe)
            dan_thr = mfe - danger_retr
            lab = np.nan
            fut_fav = h.iloc[i + 1:i + 1 + HORIZON]
            fut_adv = l.iloc[i + 1:i + 1 + HORIZON]
            if len(fut_fav):
                for k in range(len(fut_fav)):
                    reach_fav = d * (float(fut_fav.iloc[k]) - entry_price) >= fav_thr
                    reach_dan = d * (float(fut_adv.iloc[k]) - entry_price) <= dan_thr
                    if reach_fav and reach_dan:
                        lab = 1.0        # 同根不利优先
                        break
                    if reach_fav:
                        lab = 0.0
                        break
                    if reach_dan:
                        lab = 1.0
                        break
            vrow = {'retracement': (mfe - cur) / atr, 'mfe_atr': mfe / atr,
                    'current_profit_atr': cur / atr, 'mae_atr': -mae / atr,
                    'age_2h': float(hold)}
            if np.isfinite(lab) and (t >= pd.Timestamp(train_start)) \
                    and (t < pd.Timestamp(train_end)):
                ctxrow = ctx.loc[t].to_dict()
                vals, okall = [], True
                for k in DANGER_FEATS:
                    vv = vrow[k] if k in vrow else ctxrow.get(k, np.nan)
                    if not np.isfinite(vv):
                        okall = False
                        break
                    vals.append(vv)
                if okall:
                    Xs.append(vals)
                    ys.append(lab)
    if not Xs:
        raise RuntimeError('Danger 训练样本为空')
    return np.array(Xs), np.array(ys), feats_names


def train_danger_tree(data, feats, entry):
    """训练 Danger Tree(max_depth=3) 返回模型与特征名。

    Args: data, feats, entry; Returns: dict(model, feat_names)
    算法: _collect_danger_samples → fit DecisionTreeClassifier(depth=3)
    边界: 样本不足→raise
    """
    X, y, names = _collect_danger_samples(data, feats, entry)
    model = DecisionTreeClassifier(max_depth=3, min_samples_leaf=max(30, len(X) // 200),
                                   random_state=0).fit(X, y)
    print(f'[Danger] 训练样本 {len(X)} | 正类占比 {y.mean():.3f} | '
          f'训练集AUC≈{_auc(model.predict_proba(X)[:, 1], y):.3f}', flush=True)
    return {'model': model, 'feat_names': names}


def _auc(score, y):
    """简化AUC(Rank统计)。Args: score,y; Returns: float; 边界: 单类→NaN"""
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return np.nan
    order = np.argsort(score)
    ranks = np.empty(len(score), float)
    ranks[order] = np.arange(1, len(score) + 1)
    n1 = int(y.sum())
    n0 = len(y) - n1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


# ============================================================
# 模拟(逐品种 → 全局记账)
# ============================================================
def _next_30min_label(t30_index, t2h):
    """给定2h bar标签, 返回其后最近一根30min bar标签(执行点)。

    Args: t30_index(30min标签 DatetimeIndex 全局并集), t2h(Timestamp)
    Returns: Timestamp 或 None
    算法: searchsorted(right) 取第一个 > t2h
    边界: 无后续→None
    """
    pos = t30_index.searchsorted(t2h, side='right')
    return t30_index[pos] if pos < len(t30_index) else None


def _stop_hit(direction, stop, hi_idx, lo_idx, cbar):
    """保守止损命中判定(合约bar优先, 无则退指数bar)。

    Args: direction(±1), stop, hi_idx/lo_idx(指数bar高/低), cbar(合约bar (o,h,l,c)或None)
    Returns: 成交价(float) 或 None
    算法: 合约bar开盘已穿越→按开盘价(跳空); 否则bar内触及→按stop价; 同bar内优先开盘穿越
    边界: 无数据→None
    """
    if cbar is not None:
        op, ch, cl, cc = cbar
        if not np.isfinite(op):
            return None
        if direction == 1:
            if op <= stop:
                return op
            if np.isfinite(cl) and cl <= stop:
                return stop
        else:
            if op >= stop:
                return op
            if np.isfinite(ch) and ch >= stop:
                return stop
        return None
    if direction == 1 and np.isfinite(lo_idx) and lo_idx <= stop:
        return stop
    if direction == -1 and np.isfinite(hi_idx) and hi_idx >= stop:
        return stop
    return None


def danger_level(p):
    """DangerScore → 分档(文档冻结阈值 0.78/0.92/0.99)。

    Args: p(float, P(Danger=1)); Returns: int 0..3; 边界: NaN→0(pd比较得False→0)
    """
    return 0 if p < 0.78 else (1 if p < 0.92 else (2 if p < 0.99 else 3))


def danger_row(d, cur, mfe, mae, hold, atr, crow):
    """构造 Danger Tree 的特征向量(按 DANGER_FEATS 顺序)。

    Args: d(±1方向), cur(directional当前浮盈), mfe(峰值浮盈), mae(最大浮亏,≤0),
          hold(持仓2h根数), atr(2h ATR), crow(ctx.loc[t] Series: 上下文特征)
    Returns: list[float](13维) 或 None(有非有限值→该状态不评分)
    算法: 持仓态5项(retracement/mfe_atr/current_profit_atr/mae_atr/age_2h)
          + 上下文8项(move_2h/6h/12h/vol_ratio/root_age/lag_dstar/lag_root_er/local_er)
    边界: 任一非有限→None
    """
    vrow = {'retracement': (mfe - cur) / atr, 'mfe_atr': mfe / atr,
            'current_profit_atr': cur / atr, 'mae_atr': -mae / atr,
            'age_2h': float(hold)}
    vals = []
    for k in DANGER_FEATS:
        vv = vrow[k] if k in vrow else float(crow.get(k, np.nan))
        if not np.isfinite(vv):
            return None
        vals.append(vv)
    return vals


def simulate_variety(v, data, feats, entry_ok_by_year, danger_by_year, use_stop=True):
    """单品种事件驱动模拟, 返回事件列表(按年查表用当年OOS模型)。

    Args: v(品种), data, feats, entry_ok_by_year{dict Y→{品种→Top1叶bool Series}},
          danger_by_year{dict Y→{'model':...}}, use_stop(bool)
    Returns: (list[dict 事件], n_blocked:int 涨跌停触板被挡次数)
    算法: 逐30min bar顺序: 执行挂起动作(含涨跌停判定)→盘中保守止损(含判定)→2h边界
          更新状态/判Rev2/更新动态止损→无持仓则判Entry;
          其中 Entry/Danger 模型按该bar所属交易日年份取(前推OOS)
    边界:
        - 主力缺失/无合约bar→跳过; 该年无模型→不交易;
        - 成交价触板(任一板即禁, 不论方向)→ 该动作作废、持仓与止损位不动,
          待下一 bar / 下一 2h 边界 / 下一次止损复检自然重试(不新增 action 名);
        - limits 缺失 → fail-open(不拦任何成交)。
    """
    b30, b2h = data['b30'], data['b2h']
    c30, h30, l30 = b30['close'], b30['high'], b30['low']
    c2, h2, l2, a2 = b2h['close'], b2h['high'], b2h['low'], b2h['atr']
    main_map = data['main_map']
    con = data['con30_by_symbol']
    feat = feats[v]
    ctx = danger_ctx_features(data, feats, v)
    dirv = feat['_dir']
    a2v = a2[v]
    idx = c30.index
    dir30 = dirv.reindex(idx).values
    mv30 = feat['move'].reindex(idx).values      # aligned_move 对齐到30min轴(2h标签处有值)
    ok30_by = {Y: entry_ok_by_year[Y][v].reindex(idx).values
               for Y in entry_ok_by_year}         # 各年 Top1叶命中(30min轴)
    tds = P.map_trade_date(idx)
    t2h_v = set(pd.DatetimeIndex(c2[v].dropna().index))   # 该品种自身2h bar(避免联合索引空洞)
    ep_v = data['episode']['ep_id'][v]
    events = []
    pos = None
    pending = None
    stop = None
    mfe = mae = 0.0
    hold = 0
    entry_price = 0.0
    ep_entries = {}          # {episode: 已开仓次数}(主开)
    ep_stopped = {}          # {episode: 是否曾被Stop带出}
    ep_reentry_used = {}     # {episode: 重入是否已用}
    n_blocked = 0            # 涨跌停触板被挡次数(入场/出场/止损合计)

    def _main_sym(td):
        try:
            s = main_map.at[td, v]
        except KeyError:
            return None
        return s if isinstance(s, str) else None

    def _cbar(sym, t):
        """返回合约30min bar (open, high, low, close); 无→None。

        统一用真实合约bar: 成交价=open(可交易)、止损触发=high/low(与盯市同源),
        保证品种归因恒等式自洽。
        """
        df = con.get(sym)
        if df is None or t not in df.index:
            return None
        r = df.loc[t]
        return (float(r['open']), float(r['high']), float(r['low']), float(r['close']))

    def _emit_exit(td, action, px, ts):
        events.append({'date': td, 'ts': ts, 'variety': v, 'symbol': pos['symbol'],
                       'direction': pos['direction'], 'action': action, 'price': px,
                       'qty': pos['qty'], 'unit': pos['unit'], 'tick': pos['tick']})

    for i, t in enumerate(idx):
        td = tds[i]
        if td is pd.NaT or td is None:
            continue
        if t < pd.Timestamp(BACKTEST_START):        # 文档窗口前仅warmup, 不交易
            continue
        # ---- 1) 执行挂起动作 ----
        if pending is not None:
            sym = _main_sym(td)
            cb = _cbar(sym, t) if sym else None
            if cb is not None and np.isfinite(cb[0]):
                op = cb[0]
                # 涨跌停判定(照搬框架 can_trade): 入场=买(+d), 出场=卖(-持仓方向)
                _d = (int(pending[1]) if pending[0] == 'enter'
                      else (-pos['direction'] if pos is not None else 0))
                _lok = limit_ok(data.get('limits'), sym, td, _d, op)
                if not _lok:
                    n_blocked += 1        # 触板: 放弃本次动作(持仓/止损位不动, 下序自然重试)
                if pending[0] == 'enter' and pos is None and _lok:
                    unit, tick = P.contract_spec(sym, data['cache'])
                    if unit:
                        qty = int(CAPITAL * LEV_PER_POS / (op * unit))
                        if qty > 0:
                            d = pending[1]
                            epn = int(pending[2]) if len(pending) > 2 else \
                                int(ep_v.get(td, -1))
                            pos = {'symbol': sym, 'direction': d, 'qty': qty,
                                   'unit': unit, 'tick': tick,
                                   'ep': epn}
                            entry_price = op
                            mfe = mae = 0.0
                            hold = 0
                            stop = None      # 冻结版: 无初始硬止损(3ATR仅用于Sizing)
                            ep_entries[epn] = ep_entries.get(epn, 0) + 1
                            events.append({'date': td, 'ts': t, 'variety': v, 'symbol': sym,
                                           'direction': d, 'action': 'open',
                                           'price': op, 'qty': qty, 'unit': unit,
                                           'tick': tick})
                elif pending[0] == 'exit' and pos is not None and _lok:
                    _emit_exit(td, pending[1], op, t)
                    pos = None
                    stop = None
            pending = None
        # ---- 2) 盘中保守止损(旧stop) ----
        if pos is not None and use_stop and stop is not None:
            px = _stop_hit(pos['direction'], stop, h30.at[t, v], l30.at[t, v],
                           _cbar(pos['symbol'], t))
            if px is not None:
                if limit_ok(data.get('limits'), pos['symbol'], td,
                            -pos['direction'], px):
                    _emit_exit(td, 'stop_loss', px, t)
                    pos = None
                    stop = None
                else:
                    n_blocked += 1        # 触板: 本次止损不成交(持仓保留, next bar 复检重试)
        # ---- 3) 2h 边界 ----
        if t in t2h_v:
            if pos is not None:
                d = pos['direction']
                cur = d * (float(c2.at[t, v]) - entry_price)
                mfe = max(mfe, d * (float(h2.at[t, v]) - entry_price))
                mae = min(mae, d * (float(l2.at[t, v]) - entry_price))
                hold += 1
                atr = float(a2.at[t, v])
                if _rev2_fired(data, v, td, d):
                    pending = ('exit', 'close_no_signal')
                elif use_stop and np.isfinite(atr):
                    dy = danger_by_year.get(td.year)
                    vals = danger_row(d, cur, mfe, mae, hold, atr, ctx.loc[t]) \
                        if dy is not None else None
                    if vals is not None:
                        prob = float(dy['model'].predict_proba([vals])[0][1])
                        lvl = danger_level(prob)
                        if lvl >= 1:                       # p<0.78 时 Stop 不动(可仍为None)
                            anchor = entry_price + d * mfe     # 峰值锚(MFE)
                            desired = anchor - d * STOP_BUF[lvl] * atr
                            if stop is None:
                                stop = desired                 # 首次放置
                            else:
                                adv = max(0.0, min((desired - stop) * d,
                                                   STOP_ADV[lvl] * atr))
                                stop = stop + d * adv          # 单调收紧
                            # 同bar不利顺序: 先抬高stop再被打掉
                            px = _stop_hit(d, stop, h30.at[t, v], l30.at[t, v],
                                           _cbar(pos['symbol'], t))
                            if px is not None:
                                if limit_ok(data.get('limits'), pos['symbol'], td,
                                            -pos['direction'], px):
                                    _emit_exit(td, 'stop_loss', px, t)
                                    ep_stopped[pos['ep']] = True
                                    pos = None
                                    stop = None
                                else:
                                    n_blocked += 1   # 触板: 不成交且不计入"曾被Stop带出"
            # 开仓(Top1叶 + Root有效 + 无持仓): 每Episode至多1次主开 + 1次Stop后重入
            if pos is None and pending is None:
                d = dir30[i]
                oky = ok30_by.get(td.year)
                if np.isfinite(d) and d != 0 and oky is not None and bool(oky[i]):
                    e = ep_v.get(td, -1)
                    if e is not None and np.isfinite(e) and int(e) >= 0:
                        e = int(e)
                        am = mv30[i]
                        a0 = float(a2.at[t, v])
                        if ep_entries.get(e, 0) == 0:
                            pending = ('enter', int(d), e, a0)
                        elif (ep_stopped.get(e, False)
                              and not ep_reentry_used.get(e, False)
                              and np.isfinite(am) and am > 0):
                            ep_reentry_used[e] = True      # 同一Episode仅一次重入
                            pending = ('enter', int(d), e, a0)
    return events, n_blocked


def _rev2_fired(data, v, td, d):
    """Rev2 判定: 最近两日线收盘是否连续反向。

    Args: data, v, td(当前交易日), d(持仓方向)
    Returns: bool
    算法: dc=日线收盘序列; 需 dc[-1]<dc[-2]<dc[-3](多单) 或 反之(空单) 且当日为第二根
    边界: 历史不足→False
    """
    dc = data['daily_close'][v].dropna()
    if td not in dc.index:
        return False
    i = dc.index.get_loc(td)
    if i < 2:
        return False
    c0, c1, c2_ = dc.iloc[i], dc.iloc[i - 1], dc.iloc[i - 2]
    if d == 1:
        return bool(c0 < c1 and c1 < c2_)
    return bool(c0 > c1 and c1 > c2_)


def simulate_all(data, feats, entry_ok_by_year, danger_by_year, use_stop=True):
    """全品种模拟 → 合并事件(按日/序) → 全局记账 → LegLedger。

    Args: data, feats, entry_ok_by_year, danger_by_year, use_stop
    Returns: (ledger, trades_df)
    算法: 逐品种 simulate_variety(按年OOS模型); 事件按(ts, 先平后开)排序; 逐日:
          处理当日事件(open→close), 再 mark_day(用当日合约收盘)
    边界: 事件中平仓时持仓不存在→跳过(防御)
    """
    all_ev = []
    n_blocked = 0
    for v in data['b30']['close'].columns:
        ev_v, n_blk = simulate_variety(v, data, feats, entry_ok_by_year,
                                       danger_by_year, use_stop=use_stop)
        all_ev.extend(ev_v)
        n_blocked += n_blk
    ev = pd.DataFrame(all_ev)
    led = P.LegLedger(CAPITAL, trade_varieties=VI_COLS, cost_mode=COST_MODE)
    led.limit_blocked = int(n_blocked)
    if ev.empty:
        return led, ev
    # 按精确bar时间戳排序(同ts先平后开, 避免同日 open 覆盖旧仓)
    ev['_ord'] = np.where(ev['action'] == 'open', 1, 0)
    ev = ev.sort_values(['ts', 'variety', '_ord']).reset_index(drop=True)
    dclose = data['dclose']
    # 逐"全交易日子"记账(非仅有成交日): 保证日频收益序列完整、年化口径正确
    idx = data['b30']['close'].index
    days = pd.DatetimeIndex(sorted(set(P.map_trade_date(idx))))
    days = days[(days >= pd.Timestamp(BACKTEST_START)) & (days <= pd.Timestamp(END))]
    ev_by_day = {td: g for td, g in ev.groupby('date', sort=False)}
    for td in days:
        grp = ev_by_day.get(td)
        if grp is not None:
            for _, r in grp.iterrows():
                c = dclose.get((r['symbol'], td), np.nan)
                if r['action'] == 'open':
                    led.open_position(td, r['variety'], r['symbol'],
                                      int(r['direction']), r['price'], r['qty'],
                                      r['unit'], r['tick'], close_today=c)
                else:
                    led.close_position(td, r['variety'], r['price'], r['action'],
                                       close_today=c)
        cc = {}
        for vv, p in led.positions.items():
            c = dclose.get((p['symbol'], td), np.nan)
            if np.isfinite(c):
                cc[p['symbol']] = c
        led.mark_day(td, cc)
    return led, ev


# ============================================================
# 流程
# ============================================================
def build_wf_models(data, feats, labels):
    """前推(扩展窗)构建各交易年的 Entry/Danger 树(交易年Y仅用 <Y-01-01 数据训练)。

    Args: data, feats, labels
    Returns: (entry_ok_by_year, danger_by_year, summary)
      entry_ok_by_year{Y: {品种: Top1叶bool Series}}; danger_by_year{Y: {'model','feat_names'}}
    算法(严格OOS, 非训练集拼接):
        对 Y∈WF_YEARS: cutoff=Y-01-01
          entry_Y ← train_entry_tree(train_end=cutoff)      # 只用 <cutoff 的已标注样本
          danger_Y ← _collect_danger_samples(<cutoff, entry_Y) 后用其样本fit
        当年交易只查当年模型 → 每年都为该模型的样本外前推段
    边界: 训练样本不足的早年→该年模型为空(不交易该年)
    """
    entry_ok_by_year, danger_by_year, summary = {}, {}, {}
    for Y in WF_YEARS:
        cutoff = pd.Timestamp(f'{Y}-01-01')
        try:
            ent = train_entry_tree(data, feats, labels, train_end=cutoff)
        except RuntimeError as e:
            print(f'[WF {Y}] Entry 训练不可用({e}) → 该年不交易', flush=True)
            entry_ok_by_year[Y] = {v: pd.Series(False, index=feats[v].index)
                                   for v in feats}
            danger_by_year[Y] = None
            summary[Y] = {'entry_n': 0, 'danger_n': 0, 'top1_leaf': None}
            continue
        X, y, names = _collect_danger_samples(data, feats, ent, train_end=cutoff)
        dm = DecisionTreeClassifier(max_depth=3, min_samples_leaf=max(30, len(X) // 200),
                                    random_state=0).fit(X, y)
        entry_ok_by_year[Y] = ent['leaf_ok']
        danger_by_year[Y] = {'model': dm, 'feat_names': names}
        summary[Y] = {'entry_n': len(X), 'danger_n': len(X), 'top1_leaf': ent['top1_leaf'],
                      'entry_train_n': getattr(ent, 'n_train', None)}
        print(f'[WF {Y}] Entry Top1叶 {ent["top1_leaf"]} | Danger样本 {len(X)} '
              f'正类占比 {y.mean():.3f}', flush=True)
    return entry_ok_by_year, danger_by_year, summary


def run_legs():
    """前推OOS: 逐年前推重训 + 全品种模拟 + 输出(断点续跑: meta.json 存在则跳过)。

    Returns: None
    算法: load_data → feats → labels → build_wf_models(按年) → simulate_all(按年查表)
          → LegLedger.finalize; 回测期为 BACKTEST_START~END(2015-01-01~2026-09-02)
    边界: meta.json 存在则跳过
    """
    if os.path.exists(os.path.join(OUT_ROOT, 'meta.json')):
        print('[trend] 已完成, 跳过', flush=True)
        return
    t0 = time.time()
    data = load_data()
    feats = build_entry_features(data)
    labels = build_entry_labels(data, feats)
    print(f'[WF] 前推扩展窗重训 {WF_YEARS[0]}~{WF_YEARS[-1]} ...', flush=True)
    entry_ok_by_year, danger_by_year, wf_sum = build_wf_models(data, feats, labels)
    print(f'[模拟] 全品种前推OOS回测 (累计 {time.time()-t0:.0f}s) ...', flush=True)
    led, ev = simulate_all(data, feats, entry_ok_by_year, danger_by_year, use_stop=True)
    led.finalize(OUT_ROOT, '树模型趋势策略(Root-Entry-DynamicStop, 前推OOS)',
                 extra_meta={'pool': P.TREND_POOL, 'wf_years': WF_YEARS,
                             'window': [BACKTEST_START, str(END)],
                             'training': 'walk-forward expanding: year Y uses data < Y-01-01',
                             'wf_summary': {str(k): v for k, v in wf_sum.items()}})
    print(f'[trend] 完成 累计{time.time()-t0:.0f}s', flush=True)


def append_blocked_line(port_dir, legs):
    """在组合 summary.txt 追加一行"触板被挡"(自各腿 meta.json 汇总)。

    Args: port_dir(组合结果目录), legs([(name, leg_dir, capital)])
    Returns: 无
    算法: 读各腿 meta.json 的 limit_blocked 求和 → 追加一行到 port_dir/summary.txt
          (不修改 jesse 框架的 assemble_portfolio, 保持其只读)
    边界: summary.txt 缺失 / 已含该行 / trades.csv 缺失(笔数记 0) → 安全跳过或按 0 计
    """
    sp = os.path.join(port_dir, 'summary.txt')
    if not os.path.exists(sp):
        return
    with open(sp, encoding='utf-8') as f:
        txt = f.read()
    if '触板被挡' in txt:
        return
    import json
    n = 0
    for _nm, d, _c in legs:
        mp = os.path.join(d, 'meta.json')
        if os.path.exists(mp):
            try:
                with open(mp, encoding='utf-8') as f:
                    n += int(json.load(f).get('limit_blocked', 0) or 0)
            except (ValueError, OSError, TypeError):
                pass
    tp = os.path.join(port_dir, 'trades.csv')
    n_tr = 0
    if os.path.exists(tp):
        try:
            n_tr = len(pd.read_csv(tp))
        except (ValueError, OSError):
            n_tr = 0
    with open(sp, 'a', encoding='utf-8') as f:
        f.write('触板被挡: ' + P._limit_blocked_line(n, n_tr) + '\n')


def run_portfolio():
    """单腿聚合为组合(供同一可视化消费)。"""
    from assemble import assemble_portfolio
    out = os.path.join(_HERE, 'portfolio')
    legs = [('trend', OUT_ROOT, CAPITAL)]
    assemble_portfolio(legs, out, label='树模型趋势策略(单腿)')
    append_blocked_line(out, legs)


def run_visualization():
    """可视化(每腿绩效+执行; 单腿策略跳过腿对比; 组合绩效)。"""
    P.run_visualization(_HERE, LEGS, single_leg=True)


def main():
    """CLI: 默认全流程; --legs-only/--portfolio-only/--viz-only。"""
    ap = argparse.ArgumentParser(description='树模型趋势策略复现')
    ap.add_argument('--legs-only', action='store_true')
    ap.add_argument('--portfolio-only', action='store_true')
    ap.add_argument('--viz-only', action='store_true')
    a = ap.parse_args()
    if not a.portfolio_only and not a.viz_only:
        run_legs()
    if not a.legs_only and not a.viz_only:
        run_portfolio()
    run_visualization()
    print(f'\n[trend] 全部完成 → {OUT_ROOT}', flush=True)


if __name__ == '__main__':
    main()