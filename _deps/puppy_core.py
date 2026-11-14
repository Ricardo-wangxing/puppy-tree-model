# -*- coding: utf-8 -*-
"""puppy_strategy 共享基础设施（两策略复用）。

职责（复用 jesse 定稿框架，不修改其任何文件）:
  1) 数据层: 1min 指数缓存构建/加载 → 派生 30min/1h/2h 指数K线面板; 30min 合约bar
     (由15min缓存精确聚合); 每日主力合约映射(前一日5日滚动均OI排名, 因果)
  2) 记账与输出: LegLedger(现金净/毛、持仓盯市、逐日权益、权重/杠杆/品种归因) +
     write_leg_outputs(逐列对齐 jesse 契约, 供同一套可视化消费)
  3) 可视化: 移植 u1_strategy.py 的同一实现(16子图绩效总览/2×3执行层/腿对比/腿贡献)

数据源(与 jesse 同源):
  - 1min 指数: %USERPROFILE%\\Desktop\\index_min_data_wp.csv (KQ.i@ 持仓量加权指数)
  - 1min 合约: %USERPROFILE%\\Desktop\\min_data_wp.csv (真实合约bar)
  - 15min 指数/合约缓存: <LEGACY_PROJECT>/cache/grid_cache_u89.pkl (只读)
  - 日频/涨跌停/日历: <DATA_DIR>\\{daily,limit,calendar}.csv

口径: 仅日盘(09:00-15:00); 成本=框架口径(手续费万1 + 市价腿1tick滑点);
      合约级执行(真实主力合约/合约乘数/最小跳动/涨跌停)。
"""
import json
import os
import pickle
import re as _re
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
# ★初稿就近复制版: config/data_layer/metrics 均已随本文件就近复制 → 仅指向本目录
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import config as C                                                    # noqa: E402
from data_layer import (TICK_SIZES, TRADE_UNITS, map_trade_date,      # noqa: E402
                        can_trade, load_delist_map, identify_main_contract,
                        norm_zce_symbol, adjust_variety_column_vectorized,
                        adjust_symbol_variety_column_vectorized,
                        build_tick_sizes, build_trade_units)
from metrics import (compute_metrics, yearly_returns, oos_metrics,    # noqa: E402
                     metrics_summary_line)

# ---- 路径 ----
CACHE_DIR = os.path.join(HERE, 'cache')
os.makedirs(CACHE_DIR, exist_ok=True)
MIN_INDEX_1M_CSV = r'%USERPROFILE%\\Desktop\index_min_data_wp.csv'
MIN_1M_CSV = r'%USERPROFILE%\\Desktop\min_data_wp.csv'
GRID_CACHE = C.GRID_CACHE_U94                       # 研究框架 u94 15min 缓存(只读)

START = C.START_DATE                                # 2015-01-01
END = C.END_DATE                                    # 2026-09-02(排他: 含09-01完整日盘)
CACHE_START_1M = '2012-01-01'                       # 1min 缓存起点(Root warmup 富余)
PUPPY_POOL = list(C.TRADE_UNIVERSE)                 # 48 商品池(reversal 用; trend 为29子集)

# 树模型趋势策略的 29 商品池(文档明列, 剔除贵金属/有色)
TREND_POOL = ['CF', 'FG', 'MA', 'OI', 'RM', 'SA', 'SF', 'SM', 'SR', 'TA',
              'a', 'b', 'bu', 'c', 'eb', 'fu', 'hc', 'i', 'j', 'jd', 'jm',
              'l', 'm', 'p', 'pp', 'rb', 'ru', 'v', 'y']

# 王一鸣策略v1 的 25 活跃商品池(交易时段完全一致 → 截面/时序/期限结构信息可在池内对齐)
# 来源: 王一鸣策略v1/config.py#L71-72 TRADE_VARIETIES
WP_POOL = ['a', 'b', 'bu', 'c', 'CF', 'cs', 'FG', 'fu', 'hc', 'i', 'j', 'jm',
           'l', 'm', 'MA', 'OI', 'p', 'pp', 'rb', 'RM', 'ru', 'SR', 'TA', 'v', 'y']

# 1min 指数缓存品种集=两策略池并集(SF/SM/jd 在趋势池但不在框架48池) ∪ 王一鸣25池
CACHE_POOL = sorted(set(PUPPY_POOL) | set(TREND_POOL) | set(WP_POOL))

DAY_SESSION = ((9, 0), (15, 0))                     # 日盘时间窗(含端点15:00)


# ============================================================
# 通用工具
# ============================================================
def _is_day_session(dt_index):
    """日盘时段掩码(09:00 <= t <= 15:00)。

    Args: dt_index(DatetimeIndex)
    Returns: np.bool_ ndarray(同长)
    算法: 时:分转为分钟数, 落在 [540, 900]
    边界: 无
    """
    dt = pd.DatetimeIndex(dt_index)
    mins = dt.hour.values * 60 + dt.minute.values
    return (mins >= DAY_SESSION[0][0] * 60 + DAY_SESSION[0][1]) & \
           (mins <= DAY_SESSION[1][0] * 60 + DAY_SESSION[1][1])


def _std_variety(v):
    """品种码归一到 variety_book 标准大小写。

    Args: v(str)
    Returns: str; 算法: 小写→std_map 映射, 缺失原样; 边界: 未知品种原样
    """
    m = {k.lower(): k for k in TRADE_UNITS.keys()}
    return m.get(str(v).lower(), v)


# ============================================================
# 1) 数据层: 1min 指数缓存
# ============================================================
def build_1min_index_cache(varieties=None, start=CACHE_START_1M, end=END,
                           path=MIN_INDEX_1M_CSV):
    """流式构建 1min 指数面板缓存(只保留日盘 + 指定品种 + 窗口)。

    Args:
        varieties: 需要保留的品种(list, 默认 CACHE_POOL=两策略池并集); 大小写不敏感
        start/end: 时间窗(str, 含端点); path: 1min 指数CSV路径
    Returns: dict{'open','high','low','close','oi'}(各为 DataFrame, index=DatetimeIndex,
             columns=品种标准码, float32) 并落盘 CACHE_DIR/index_1m.pkl
    算法:
        1. 分块读(usecols=datetime,variety,open,high,low,close,open_interest);
           过滤 datetime>=start 且 日盘 且 variety.lower()∈目标集
        2. adjust_variety_column_vectorized 归一大写所(郑商所/中金所)
        3. 逐品种去重(同 datetime 取首) → pivot 五张宽表 → union 时间轴 → float32
    边界: 空块跳过; 首次约 5-15 分钟(读 9.4GB); 品种缺失自动落选
    """
    t0 = time.time()
    keep = {str(v).lower() for v in (varieties or CACHE_POOL)}
    out = os.path.join(CACHE_DIR, 'index_1m.pkl')
    chunks = []
    n_read = 0
    usecols = ['datetime', 'variety', 'open', 'high', 'low', 'close', 'open_interest']
    for ch in pd.read_csv(path, chunksize=2_000_000, usecols=usecols,
                          dtype={'variety': str}):
        n_read += len(ch)
        ch = ch[(ch['datetime'] >= start) & (ch['datetime'] <= end)]
        if ch.empty:
            continue
        ch = ch[ch['variety'].str.lower().isin(keep)]
        if ch.empty:
            continue
        ch['datetime'] = pd.to_datetime(ch['datetime'])
        # 保留全部交易时段(含夜盘 21:00-02:30): 开发者时间网格含夜盘, 2h整点对齐;
        # 交易日归属由 map_trade_date 处理(夜盘21:00-24:00→次交易日, 凌晨0:00-2:30→当日)
        ch = adjust_variety_column_vectorized(ch)
        chunks.append(ch[['datetime', 'variety', 'open', 'high', 'low',
                          'close', 'open_interest']])
        if n_read % 20_000_000 < 2_000_000:
            print(f'  [1min指数] 已读 {n_read/1e6:.0f}M 行 ({time.time()-t0:.0f}s)',
                  flush=True)
    if not chunks:
        raise RuntimeError(f'1min指数过滤后为空: {path}')
    df = pd.concat(chunks, ignore_index=True)
    df = df.drop_duplicates(['variety', 'datetime'])
    df['variety'] = df['variety'].map(_std_variety)
    panels = {}
    for src, key in [('open', 'open'), ('high', 'high'), ('low', 'low'),
                     ('close', 'close'), ('open_interest', 'oi')]:
        piv = df.dropna(subset=[src]).pivot_table(
            index='datetime', columns='variety', values=src, aggfunc='first'
        ).astype(np.float32).sort_index()
        panels[key] = piv
    uidx = panels['close'].index
    for k in panels:
        panels[k] = panels[k].reindex(uidx)
    meta = {'start': str(panels['close'].index[0]),
            'end': str(panels['close'].index[-1]),
            'n_datetimes': int(len(uidx)), 'varieties': list(panels['close'].columns),
            'built': time.strftime('%Y-%m-%d %H:%M:%S')}
    with open(out, 'wb') as f:
        pickle.dump({'panels': panels, 'meta': meta}, f, protocol=4)
    print(f'[1min指数缓存储存] {out} ({os.path.getsize(out)/1e6:.0f}MB) | '
          f'{len(uidx)}时间戳 × {panels["close"].shape[1]}品种 | 耗时 {time.time()-t0:.0f}s',
          flush=True)
    return panels


def load_1min_index(varieties=None, start=CACHE_START_1M, end=END, rebuild=False):
    """加载 1min 指数面板缓存(缺失/要求重建时现场构建)。

    Args: varieties(可选品种过滤), start/end(窗口), rebuild(强制重建)
    Returns: dict{'open','high','low','close','oi'}(DataFrame)
    算法: 读 CACHE_DIR/index_1m.pkl → 品种/窗口切片
    边界: 缓存不存在或rebuild→build_1min_index_cache
    """
    out = os.path.join(CACHE_DIR, 'index_1m.pkl')
    if rebuild or not os.path.exists(out):
        if not os.path.exists(out):
            print('[1min指数] 缓存缺失, 现场构建(约5-15分钟)...', flush=True)
        return build_1min_index_cache(varieties=varieties, start=start, end=end)
    with open(out, 'rb') as f:
        d = pickle.load(f)
    panels = d['panels']
    idx = panels['close'].index
    m = (idx >= pd.Timestamp(start)) & (idx <= pd.Timestamp(end))
    out_p = {}
    for k, df in panels.items():
        sub = df.loc[m]
        if varieties is not None:
            cols = [v for v in df.columns if v in set(varieties)]
            sub = sub[cols]
        out_p[k] = sub
    return out_p


def _resample1m(df, rule, how):
    """单张 1min 面板 → 目标周期(按交易日分组 resample)。

    Args: df(1min 面板), rule('30min'), how('first'|'max'|'min'|'last')
    Returns: DataFrame(目标周期, 标签=右端闭合)
    算法: 以交易日为分组键 resample(rule, closed='right', label='right'), 聚合 how
    边界: 空组(NaN整行, 如午休)保留待调用方 dropna
    """
    td = map_trade_date(df.index)
    tz = pd.Series(np.asarray(td), index=df.index)
    agg = df.groupby(tz).resample(rule, closed='right', label='right').agg(how)
    agg.index = agg.index.droplevel(0)
    return agg.sort_index()


def _derive_from_30min(b30, k):
    """由 30min 面板按"整点对齐(clock-aligned)"聚合出1h/2h(含夜盘)。

    Args: b30(dict{'open','high','low','close','oi'}), k(int: 2=1h, 4=2h)
    Returns: dict(同构, index=bin_end 时间戳)
    算法(对齐开发者口径): 30min bar 标签=bar结束时刻; 1h→ceil('1h'); 2h→(ts+1h).ceil('2h')-1h
          (即 2h 桶边界落在奇数整点: 09:00-11:00→11:00, 11:00-13:00→13:00,
           13:00-15:00→15:00, 21:00-23:00→23:00, 23:00-01:00→01:00, 01:00→09:00后置)
          聚合 open=first/high=max/low=min/close=last/oi=last
    边界: 午休/无夜盘品种的空桶自然缺失(不产生空行)
    """
    idx = b30['close'].index
    if k == 2:
        key = idx.ceil('1h')
    else:
        key = (idx + pd.Timedelta(hours=1)).ceil('2h') - pd.Timedelta(hours=1)
    key = pd.DatetimeIndex(key)
    out = {}
    for kk, how in [('open', 'first'), ('high', 'max'), ('low', 'min'),
                    ('close', 'last'), ('oi', 'last')]:
        out[kk] = b30[kk].groupby(key).agg(how)
    lastts = pd.Series(idx).groupby(key).last()
    for kk in out:
        out[kk] = out[kk].sort_index()
    return out


def _build_bars_full(rule):
    """构建指定周期的"全品种"指数K线面板(供缓存)。

    Args: rule('30min'|'1h'|'2h')
    Returns: dict{'open','high','low','close','oi'}
    算法: 30min 由 1min 面板 resample(各列 first/max/min/last); 1h/2h 由 30min 派生
    边界: 30min 生成后丢弃整行NaN(午休空bin)
    """
    if rule == '30min':
        p1m = load_1min_index(rebuild=False)          # 全量基缓存(不做子集)
        panels = {'open': _resample1m(p1m['open'], '30min', 'first'),
                  'high': _resample1m(p1m['high'], '30min', 'max'),
                  'low': _resample1m(p1m['low'], '30min', 'min'),
                  'close': _resample1m(p1m['close'], '30min', 'last'),
                  'oi': _resample1m(p1m['oi'], '30min', 'last')}
        mask = ~panels['close'].isna().all(axis=1)
        panels = {k: v[mask] for k, v in panels.items()}
    else:
        b30 = _load_bars_full('30min')
        panels = _derive_from_30min(b30, {'1h': 2, '2h': 4}[rule])
    return panels


def _load_bars_full(rule):
    """加载/构建指定周期的全品种面板(带缓存文件)。"""
    out = os.path.join(CACHE_DIR, f'index_{rule}.pkl')
    if not os.path.exists(out):
        panels = _build_bars_full(rule)
        with open(out, 'wb') as f:
            pickle.dump(panels, f, protocol=4)
        print(f'[派生{rule}] 面板 {panels["close"].shape} → {out}', flush=True)
    with open(out, 'rb') as f:
        return pickle.load(f)


def build_index_bars(rule, varieties=None, start=START, end=END, rebuild=False):
    """派生目标周期的指数K线面板(OHLC+oi), 带缓存并做品种/窗口子集。

    Args: rule('30min'|'1h'|'2h'), varieties, start/end, rebuild
    Returns: dict{'open','high','low','close','oi'}(DataFrame, 子集后)
    算法: 30min 由 1min resample(不重建1min基缓存); 1h/2h 由30min派生; 缓存存全量,
          返回时按 varieties/start/end 子集
    边界: rebuild=True 仅重建该周期缓存文件(不触碰1min基缓存)
    """
    out = os.path.join(CACHE_DIR, f'index_{rule}.pkl')
    if rebuild and os.path.exists(out):
        os.remove(out)
    panels = _load_bars_full(rule)
    idx = panels['close'].index
    m = (idx >= pd.Timestamp(start)) & (idx <= pd.Timestamp(end))
    out_p = {}
    for k, df in panels.items():
        sub = df.loc[m]
        if varieties is not None:
            cols = [v for v in df.columns if v in set(varieties)]
            sub = sub[cols]
        out_p[k] = sub
    return out_p


def daily_close_from_bars(bars_close):
    """由目标周期指数收盘派生日线收盘(每交易日末值)。

    Args: bars_close(DataFrame 目标周期收盘)
    Returns: DataFrame(index=交易日, columns=品种)
    算法: map_trade_date → 按交易日取 last
    边界: 非交易日→NaT 丢弃
    """
    td = map_trade_date(bars_close.index)
    df = bars_close.copy()
    df['_td'] = td
    df = df[df['_td'].notna()].groupby('_td').last()
    return df.sort_index()


# ============================================================
# 2) 数据层: 合约层(主力/bar/规格)
# ============================================================
def load_grid_cache_ro():
    """只读加载 jesse u94 15min 缓存(不写入研究目录)。

    Args: 无; Returns: cache dict(panel_*/con_bars/limits/ttm/sym_variety/delist_map)
    算法: pickle 直接读 GRID_CACHE
    边界: 缺失→raise(提示先运行 jesse research 的 build_u94)
    """
    if not os.path.exists(GRID_CACHE):
        raise FileNotFoundError(f'u94 15min 缓存缺失: {GRID_CACHE}')
    with open(GRID_CACHE, 'rb') as f:
        return pickle.load(f)


def build_limits_lookup(cache, symbols=None, verbose=True):
    """把 u94 缓存内的涨跌停表转成 (合约, 交易日)→(up_limit, down_limit) 查找表(只读)。

    Args:
        cache(dict): load_grid_cache_ro() 结果, 需含 'limits'(列 symbol/trade_date/
            up_limit/down_limit; 由框架 build_grid_cache_u94 从 <DATA_DIR>\\limit.csv 构建)
        symbols(set|list|None): 需覆盖的合约码集合(仅用于打印匹配率诊断)
        verbose(bool): 是否打印诊断
    Returns:
        dict{(symbol:str, td:pd.Timestamp): (up_limit:float|nan, down_limit:float|nan)}
    算法:
        1. cache['limits'] 的 symbol 与 con_bars/main_map/con1m 同归一体系(均经
           adjust_symbol_variety_column_vectorized 且受同一 traded_symbols 集约束),
           故可与策略侧合约码直接组键, 无需再归一;
        2. 取 [symbol, trade_date, up_limit, down_limit] → 按 (symbol, trade_date) 去重
           → trade_date 归一到零点 Timestamp(与 map_trade_date 输出的交易日口径一致);
        3. 传入 symbols 时打印覆盖率与未覆盖合约清单(未覆盖 → 调用方 fail-open)。
    边界:
        - cache 无 'limits' 或为空 → 返回 {} (调用方据此 fail-open, 不拦截任何成交);
        - 匹配率不足只告警不抛错(本项目铁律: join 后必须检查匹配率, 不得静默产 NaN)。
    """
    lim = cache.get('limits') if isinstance(cache, dict) else None
    if lim is None or len(lim) == 0:
        if verbose:
            print('[limits] 缓存无涨跌停表 → 判定 fail-open(不做任何拦截)', flush=True)
        return {}
    df = lim[['symbol', 'trade_date', 'up_limit', 'down_limit']].drop_duplicates(
        subset=['symbol', 'trade_date'])
    td = pd.DatetimeIndex(pd.to_datetime(df['trade_date'].values)).normalize()
    out = {(str(s), t): (float(u), float(d)) for s, t, u, d in
           zip(df['symbol'].values, td, df['up_limit'].values, df['down_limit'].values)}
    if verbose and symbols is not None:
        want = {str(s) for s in symbols}
        have = {s for s, _ in out}
        miss = sorted(want - have)
        cov = 1.0 - len(miss) / max(len(want), 1)
        msg = f'[limits] 涨跌停表 {len(out):,} 键 | 覆盖 {len(want) - len(miss)}/{len(want)} ' \
              f'合约 (匹配率 {cov:.1%})'
        if miss:
            msg += f' | 未覆盖(→fail-open): {miss[:8]}' + (' 等' if len(miss) > 8 else '')
        print(msg, flush=True)
    return out


def _limit_blocked_line(blocked, n_trades):
    """构造"触板被挡"摘要文本(供 summary.txt / meta 汇总复用)。

    Args: blocked(涨跌停触板被挡次数 int), n_trades(实际成交笔数 int)
    Returns: str, 形如 '12 次 (占尝试动作 0.94%)'
    算法: 尝试动作数 = 被挡次数 + 成交笔数; 占比 = 被挡 / 尝试动作数
    边界: 尝试动作数为 0 → 占比记 0.00%
    """
    tries = int(blocked) + int(n_trades)
    pct = (100.0 * float(blocked) / tries) if tries else 0.0
    return f'{int(blocked)} 次 (占尝试动作 {pct:.2f}%)'


def _bin_aggregate(cb):
    """把 15min 合约bar 向量化聚合为 30min(共用)。

    Args: cb(DataFrame 含 symbol/datetime/open/high/low/close/open_interest)
    Returns: DataFrame[symbol, datetime, open, high, low, close, open_interest, trade_date]
    """
    cb = cb.copy()
    cb['trade_date'] = map_trade_date(cb['datetime'].values)
    cb = cb[cb['trade_date'].notna()]
    # 保留夜盘(开发者网格含夜盘): 30min 桶=整半小时(ceil), 交易日归属由 map_trade_date 决定
    cb['bin'] = (cb['datetime'] + pd.Timedelta(minutes=15)).dt.floor('30min')
    g = cb.groupby(['symbol', 'trade_date', 'bin'], sort=False)
    agg = g.agg(open=('open', 'first'), high=('high', 'max'), low=('low', 'min'),
                close=('close', 'last'), open_interest=('open_interest', 'last'))
    agg = agg.dropna(subset=['close']).reset_index().rename(columns={'bin': 'datetime'})
    return agg[['symbol', 'datetime', 'open', 'high', 'low', 'close',
                'open_interest', 'trade_date']]


def _read_extra_con30():
    """从 15min 合约文件补建框架48池之外的品种(趋势池 SF/SM/jd)的 30min 合约bar。

    Args: 无
    Returns: DataFrame(同 _bin_aggregate); 边界: 文件缺失→空
    """
    want = {'sf', 'sm', 'jd'}
    if not os.path.exists(C.MIN_15_CSV):
        return None
    parts = []
    usecols = ['symbol', 'variety', 'exchange', 'datetime', 'open', 'high',
               'low', 'close', 'open_interest']
    for ch in pd.read_csv(C.MIN_15_CSV, chunksize=2_000_000, usecols=usecols,
                          dtype={'symbol': str, 'variety': str, 'exchange': str}):
        ch = ch[ch['variety'].str.lower().isin(want)]
        if ch.empty:
            continue
        ch = adjust_symbol_variety_column_vectorized(ch)
        try:
            ch['datetime'] = pd.to_datetime(ch['datetime'], format='%Y-%m-%d %H:%M:%S')
        except ValueError:
            ch['datetime'] = pd.to_datetime(ch['datetime'])
        parts.append(ch[['symbol', 'datetime', 'open', 'high', 'low', 'close',
                         'open_interest']])
    if not parts:
        return None
    df = pd.concat(parts, ignore_index=True).drop_duplicates(['symbol', 'datetime'])
    return _bin_aggregate(df)


def build_30min_contract_bars(cache=None, rebuild=False, include_extra=True):
    """由 15min 合约bar 精确聚合为 30min 合约bar(真实合约), 带缓存。

    Args: cache(load_grid_cache_ro; None→自动), rebuild, include_extra(并入SF/SM/jd)
    Returns: DataFrame[symbol, datetime, open, high, low, close, oi, trade_date]
    算法: 框架缓存 con_bars → _bin_aggregate; include_extra 时另从 15min 合约CSV补建
    边界: 缓存 CACHE_DIR/con30.pkl
    """
    out = os.path.join(CACHE_DIR, 'con30.pkl')
    if os.path.exists(out) and not rebuild:
        with open(out, 'rb') as f:
            return pickle.load(f)
    cache = cache or load_grid_cache_ro()
    res = _bin_aggregate(cache['con_bars'][['symbol', 'datetime', 'open', 'high',
                                            'low', 'close', 'open_interest']])
    if include_extra:
        extra = _read_extra_con30()
        if extra is not None:
            res = pd.concat([res, extra], ignore_index=True)
    with open(out, 'wb') as f:
        pickle.dump(res, f, protocol=4)
    print(f'[合约30min] {len(res):,}行 → {out}', flush=True)
    return res


def build_main_contract_map(cache=None, universe=None, window=5):
    """构建每日主力合约映射(前一日5日滚动均OI排名第1, 因果)。

    Args: cache, universe(品种池; None→PUPPY_POOL), window(滚动窗口)
    Returns: DataFrame[index=交易日, columns=品种, value=symbol]
    算法: 由 con_bars 取每(symbol, 交易日)最后bar OI=日OI → identify_main_contract
          (oi_ma5) → 每(交易日,品种)取 oi_rank==1 的 symbol; 再按品种 shift(1) 得到
          "前一日判定的主力"用于当日(避免前视)
    边界: 无合约→NaN; 当日无排名→沿用前值(ffill)
    """
    cache = cache or load_grid_cache_ro()
    universe = universe or PUPPY_POOL
    univ = sorted(set(universe))
    out = os.path.join(CACHE_DIR, f'main_map_{window}_{len(univ)}.pkl')
    if os.path.exists(out):
        with open(out, 'rb') as f:
            d = pickle.load(f)
        if d.get('_univ') == univ:
            return d['piv']
    cb = build_30min_contract_bars(cache=cache)
    oid = cb.groupby(['symbol', 'trade_date'])['open_interest'].last().reset_index()
    oid['variety'] = oid['symbol'].str.extract(r'([A-Za-z]+)', expand=False).map(_std_variety)
    oid = oid[oid['variety'].isin(universe)]
    oid = oid.rename(columns={'open_interest': 'oi_close'})
    oid = identify_main_contract(oid, window=window)
    main = oid[oid['oi_rank'] == 1].copy()
    piv = main.pivot_table(index='trade_date', columns='variety', values='symbol',
                           aggfunc='first')
    piv = piv.sort_index().ffill()
    with open(out, 'wb') as f:
        pickle.dump({'piv': piv, '_univ': univ}, f, protocol=4)
    return piv


def build_main_second_map(cache=None, universe=None, window=5, min_contract_oi=10000,
                          min_variety_oi=20000, min_ttm_days=42, rebuild=False):
    """构建每日"主力/次主力"合约映射(流动性+到期筛选后按5日均OI排名, 因果 shift1)。

    Args:
        cache: u94 只读缓存(None→自动); universe(品种池; None→WP_POOL)
        window: OI 滚动均窗口(日); min_contract_oi/min_variety_oi: 合约/品种流动性硬阈值
        min_ttm_days: 最小剩余到期日历天数(≈30交易日, 剔除临近交割合约)
        rebuild: 强制重建
    Returns: (main, second) 两张 DataFrame(index=trade_date, columns=品种, value=合约symbol)
    算法:
        1. con_bars 逐(symbol,交易日)取最后bar OI=当日合约OI; 映射品种(标准大小写)
        2. merge 合约级 ttm(交易日维度); 过滤: 合约OI≥阈值 且 ttm≥min_ttm_days
        3. 品种级过滤: 当日该品种过滤后合约OI合计 ≥ min_variety_oi
        4. identify_main_contract(oi_ma5, 含当日) → 每(交易日,品种)按 oi_ma 降序 rank;
           rank1=主力, rank2=次主力
        5. 逐品种 shift(1) 因果化(当日交易只用"前一日收盘判定"的排名) → ffill
    边界:
        - 候选合约不足→该(日,品种)缺失(ffill 沿用前值, 不静默删仓)
        - ttm 缺失(补建品种)→该合约不因到期被剔除(保留, 仅流动性约束)
        - 缓存: CACHE_DIR/main2_map_*.pkl(带 universe 指纹)
    """
    cache = cache or load_grid_cache_ro()
    universe = universe or WP_POOL
    univ = sorted(set(universe))
    out = os.path.join(CACHE_DIR,
                       f'main2_map_{window}_{len(univ)}_{min_ttm_days}.pkl')
    if os.path.exists(out) and not rebuild:
        with open(out, 'rb') as f:
            d = pickle.load(f)
        if d.get('_univ') == univ:
            return d['main'], d['second']
    cb = build_30min_contract_bars(cache=cache)
    oid = cb.groupby(['symbol', 'trade_date'])['open_interest'].last().reset_index()
    oid['variety'] = oid['symbol'].str.extract(r'([A-Za-z]+)', expand=False).map(_std_variety)
    oid = oid[oid['variety'].isin(universe)].rename(columns={'open_interest': 'oi_close'})
    # 合约级到期过滤(ttm 为日历天; 缺失→保留)
    ttm = cache['ttm'][['symbol', 'trade_date', 'time_to_maturity']].copy()
    oid = oid.merge(ttm, on=['symbol', 'trade_date'], how='left')
    oid = oid[(oid['oi_close'] >= min_contract_oi)]
    oid = oid[oid['time_to_maturity'].isna() |
              (oid['time_to_maturity'] >= min_ttm_days)]
    # 品种级流动性过滤
    voi = oid.groupby(['trade_date', 'variety'])['oi_close'].transform('sum')
    oid = oid[voi >= min_variety_oi]
    oid = identify_main_contract(oid, window=window)      # 产出 oi_ma / oi_rank
    main = oid[oid['oi_rank'] == 1].pivot_table(
        index='trade_date', columns='variety', values='symbol', aggfunc='first')
    second = oid[oid['oi_rank'] == 2].pivot_table(
        index='trade_date', columns='variety', values='symbol', aggfunc='first')
    main = main.sort_index().shift(1).ffill()
    second = second.sort_index().shift(1).ffill()
    with open(out, 'wb') as f:
        pickle.dump({'main': main, 'second': second, '_univ': univ}, f, protocol=4)
    print(f'[主力/次主力映射] {main.shape} → {out}', flush=True)
    return main, second


def contract_spec(symbol, cache):
    """合约规格(乘数/最小跳动)查询。

    Args: symbol, cache; Returns: (unit, tick) 或 (None, None)
    算法: cache['sym_variety'][symbol]→品种→TICK_SIZES/TRADE_UNITS
    边界: 未知→(None,None)
    """
    v = cache['sym_variety'].get(symbol)
    if v is None:                       # 补建品种(SF/SM/jd)不在框架 sym_variety
        m = _re.match(r'([A-Za-z]+)', str(symbol))
        v = _std_variety(m.group(1)) if m else None
    if v is None:
        return None, None
    return TRADE_UNITS.get(v), TICK_SIZES.get(v)


def extract_1min_contracts(windows, path=MIN_1M_CSV, cache_name='con1m_subset.pkl',
                           use_cache=True):
    """一次性流式扫描 1min 合约文件, 仅抽取所需 (symbol, 时间窗) 的 1min bar。

    Args:
        windows: dict{symbol(str): list[(start_ts, end_ts)]} 含端点的时间窗
        path: 1min 合约CSV; cache_name: 子集缓存文件名; use_cache: 存在则复用
    Returns: dict{symbol: DataFrame(index=datetime, cols=[open,high,low,close,oi])}
    算法:
        1. 分块读; 先按 symbol 与全局时间字符串范围廉价过滤
        2. 每块内按 symbol 分组, 对组内各行做窗口区间判断(仅保留命中行), 累积到 acc
        3. 每 symbol 合并去重排序 → bars dict; 落盘(指纹校验)
    边界: 首次数十分钟(读51GB); 关键=在读阶段即按窗口过滤(避免全量concat爆内存)
    """
    out = os.path.join(CACHE_DIR, cache_name)
    if use_cache and os.path.exists(out):
        with open(out, 'rb') as f:
            d = pickle.load(f)
        if d.get('_fingerprint') == _win_fingerprint(windows):
            return d['bars']
    t0 = time.time()
    syms = set(windows.keys())
    win_arr = {s: [(np.datetime64(st), np.datetime64(en)) for st, en in wl]
               for s, wl in windows.items()}
    gmin = min(s for w in windows.values() for s, _ in w)
    gmax = max(e for w in windows.values() for _, e in w)
    gmin_s = pd.Timestamp(gmin).strftime('%Y-%m-%d %H:%M:%S')
    gmax_s = pd.Timestamp(gmax).strftime('%Y-%m-%d %H:%M:%S')
    print(f'[1min合约] 抽取 {len(syms)} 合约 / {sum(len(v) for v in windows.values())} 窗口 '
          f'({gmin_s} ~ {gmax_s}) ...', flush=True)
    acc = {}
    n_read = 0
    usecols = ['symbol', 'datetime', 'open', 'high', 'low', 'close', 'open_interest']
    for ch in pd.read_csv(path, chunksize=2_000_000, usecols=usecols,
                          dtype={'symbol': str, 'datetime': str}):
        n_read += len(ch)
        ch = ch[ch['symbol'].isin(syms) & (ch['datetime'] >= gmin_s)
                & (ch['datetime'] <= gmax_s)]
        if not ch.empty:
            dt64 = pd.to_datetime(ch['datetime']).values
            ch = ch.drop(columns=['datetime'])
            ch['_d'] = dt64
            for s, g in ch.groupby('symbol', sort=False):
                gd = g['_d'].values
                m = np.zeros(len(g), dtype=bool)
                for st, en in win_arr[s]:
                    m |= (gd >= st) & (gd <= en)
                if m.any():
                    acc.setdefault(s, []).append(g[m])
        if n_read % 50_000_000 < 2_000_000:
            print(f'  [1min合约] 已读 {n_read/1e6:.0f}M 行 ({time.time()-t0:.0f}s)',
                  flush=True)
    bars = {}
    for s, lst in acc.items():
        df = pd.concat(lst, ignore_index=True).drop_duplicates(['_d'])
        df = df.set_index('_d').sort_index()
        df.index.name = 'datetime'
        bars[s] = df[['open', 'high', 'low', 'close', 'open_interest']]
    os.makedirs(CACHE_DIR, exist_ok=True)
    with open(out, 'wb') as f:
        pickle.dump({'bars': bars, '_fingerprint': _win_fingerprint(windows)}, f,
                    protocol=4)
    print(f'[1min合约] 抽取完成: {len(bars)} 合约 → {out} | 耗时 {time.time()-t0:.0f}s',
          flush=True)
    return bars


def _win_fingerprint(windows):
    """windows 指纹(hash) 用于缓存校验。Args: windows; Returns: str"""
    import hashlib
    s = ';'.join(f'{k}:{sorted(v)}' for k, v in sorted(windows.items()))
    return hashlib.md5(s.encode()).hexdigest()


def build_contract_windows(main_map, second_map, varieties, buf_days=12, gap_days=10,
                           min_ts=None):
    """由主力/次主力映射构成 1min 合约抽取窗口 {symbol: [(start_ts, end_ts), ...]}。

    Args:
        main_map/second_map: DataFrame(index=trade_date, columns=品种, value=合约symbol str/NaN)
                             (build_main_second_map 的因果映射结果)
        varieties: 品种列表; buf_days: 前后缓冲日历天; gap_days: 相邻使用日"切块"阈值(天)
        min_ts: 窗口起点下界(Timestamp|None); 早于它的合约使用段被裁掉(回测起点前的
                合约bar在策略中从不下单, 仅 β 冷启动需少量历史, 由 buf_days 覆盖)
    Returns: dict{symbol(str): list[(start_ts(Timestamp), end_ts(Timestamp))]} 含端点
    算法:
        1. 逐品种把 symbol 出现在 main/second 的 trade_date 归集为集合 use[symbol]
        2. 对每个 symbol 的使用日按时间排序; 相邻间隔 > gap_days 处切成独立连续块
           (同一合约可能先当主力、后当次主力或被回退复用 → 需分段而非单一跨度)
        3. 每块窗口 = [首日 − buf_days, 末日 + buf_days + 1日]
           (末端多补 1 日以保证覆盖当日 15:00 收盘 bar, 即"次日 0:00"上界)
        4. 若给定 min_ts: 丢弃末日 < min_ts 的块, 其余块起点上抬到 min_ts
    边界:
        - 空集合 → 返回空 dict
        - buf_days=12 覆盖 β 滚动窗(60 根 30min ≈ 6 交易日)+ 特征/标签 warmup 富余
        - 仅采集 str 类型 symbol(过滤 NaN)
    """
    vset = list(varieties)
    use = {}
    for mp in (main_map, second_map):
        for v in vset:
            if v not in mp.columns:
                continue
            s = mp[v].dropna()
            for td, sym in s.items():
                if isinstance(sym, str) and sym:
                    use.setdefault(sym, set()).add(pd.Timestamp(td))
    buf = pd.Timedelta(days=int(buf_days))
    gap = pd.Timedelta(days=int(gap_days))
    lo = pd.Timestamp(min_ts) if min_ts is not None else None
    win = {}
    for sym, ds in use.items():
        dts = sorted(ds)
        blocks = []
        blk0 = prev = dts[0]
        for d in dts[1:]:
            if d - prev > gap:
                blocks.append((blk0, prev))
                blk0 = d
            prev = d
        blocks.append((blk0, prev))
        spans = []
        for b0, b1 in blocks:
            end = b1 + buf + pd.Timedelta(days=1)
            start = b0 - buf
            if lo is not None:
                if end < lo:
                    continue
                start = max(start, lo)
            spans.append((start, end))
        if spans:
            win[sym] = spans
    return win


def build_shifted_contract_30min(con1m_by_symbol, delta_min):
    """由 1min 合约bar构建"相位错位 δ 分钟"的 30min 合约网格(与指数侧错位网格同口径)。

    Args:
        con1m_by_symbol: dict{symbol: DataFrame(index=datetime,
                         cols=['open','high','low','close','open_interest'])}
        delta_min: int 相位偏移(0/3/…/27 分钟)
    Returns: dict{symbol: DataFrame(index=整半点标签, cols=['open','high','low','close','oi'])},
             已丢弃全 NaN 行
    算法:
        1. 逐 symbol 对 1min 面板做 resample('30min', closed='right', label='right',
           offset=δ): open=first / high=max / low=min / close=last / oi=last
        2. 索引减 δ 还原为"整半点标签"(与 trend_xsec_aw._shift_30min 完全一致, 使下游
           map_trade_date / 2h 整点对齐 / 止损窗口全部复用)
    边界:
        - δ=0 时与基准(15min 缓存聚合的)30min 合约网格等价
        - 时段首末 bar 因错位而天然残缺(相位固有, 与指数侧同源)
    """
    off = pd.Timedelta(minutes=int(delta_min))
    out = {}
    for sym, df in con1m_by_symbol.items():
        if df is None or len(df) == 0:
            continue
        d = df
        if 'open_interest' in d.columns and 'oi' not in d.columns:
            d = d.rename(columns={'open_interest': 'oi'})
        r = d.resample('30min', closed='right', label='right', offset=off).agg(
            {'open': 'first', 'high': 'max', 'low': 'min',
             'close': 'last', 'oi': 'last'})
        r.index = pd.DatetimeIndex(r.index) - off
        r = r[~r[['open', 'high', 'low', 'close']].isna().all(axis=1)]
        out[sym] = r
    return out


# ============================================================
# 3) 记账与输出契约
# ============================================================
class LegLedger:
    """单腿逐日记账器(逐列对齐 jesse engine_grid 输出契约)。

    语义: 现金净=capital + Σ(已实现pnl - 费用 - 滑点); 日终按合约收盘盯市;
          毛口径不含费用/滑点。品种归因逐日累计使 Σ品种日PnL ≡ 总PnL。
    """

    def __init__(self, capital, trade_varieties=None, cost_mode='framework'):
        """Args: capital(初始资金), trade_varieties(输出列宇宙, 默认C.TRADE_UNIVERSE),
                 cost_mode('framework'=费万1+1tick滑点 | 'doc_rev'=反转身每边0.5tick滑点+
                 0.25tick手续费 | 'doc_6bp'=趋势每边约3bp往返6bp)"""
        self.capital = float(capital)
        self.cost_mode = cost_mode
        self.varieties = list(trade_varieties or C.TRADE_UNIVERSE)
        self.vi = {v: i for i, v in enumerate(self.varieties)}
        self.cash_net = self.capital
        self.cash_gross = self.capital
        self.positions = {}          # {variety: pos dict}
        self.daily = []              # 逐日记录
        self.trades = []             # 成交明细
        self.weights = []            # 逐日权重矩阵(名义*方向/capital)
        self.leverage = []           # 逐日杠杆(总名义/capital)
        self.var_pnl = []            # 逐日品种归因
        self.limit_blocked = 0       # 涨跌停触板被挡次数(入场/出场/止损合计)
        self._day_trades_start = 0

    def _costs(self, price, unit, qty, tick):
        """单边交易成本(佣金, 滑点)。

        Args: price, unit(合约乘数), qty, tick(最小变动)
        Returns: (commission, slippage) 元
        算法: framework=price×unit×qty×万1 + unit×tick×qty×1;
              doc_rev=0.25tick手续费 + 0.5tick滑点(每边);
              doc_6bp=price×unit×qty×3bp(往返6bp)
        边界: 未知模式→按framework
        """
        if self.cost_mode == 'doc_rev':
            comm = 0.25 * tick * unit * qty
            slip = 0.5 * tick * unit * qty
        elif self.cost_mode == 'doc_6bp':
            comm = price * unit * qty * 0.0003
            slip = 0.0
        else:
            comm = price * unit * qty * C.COMMISSION_RATE
            slip = unit * tick * qty * C.SLIPPAGE_TICKS
        return comm, slip

    # ---- 成交 ----
    def open_position(self, date, variety, symbol, direction, price, qty,
                      unit, tick, close_today=np.nan, exec_round='close'):
        """开仓: 记初始佣金+滑点, 建持仓。direction=1/多, -1/空。"""
        comm, slip = self._costs(price, unit, qty, tick)
        self.cash_net -= (comm + slip)
        pos = {'variety': variety, 'symbol': symbol, 'direction': direction,
               'entry_price': float(price), 'quantity': int(qty), 'unit': unit,
               'tick': tick, 'entry_date': date, 'last_close': float(price)}
        self.positions[variety] = pos
        self._record(date, variety, symbol, direction, 'open', price, qty,
                     None, price, comm, slip, exec_round, None, close_today)

    def close_position(self, date, variety, price, action, exec_round='close',
                       order_price=None, fp_cost=None, close_today=np.nan):
        """平仓: 记盈亏-佣金+滑点, 移除持仓。返回毛pnl。"""
        pos = self.positions.get(variety)
        if pos is None:
            return None
        unit, tick = pos['unit'], pos['tick']
        pnl = pos['quantity'] * unit * (price - pos['entry_price']) * pos['direction']
        comm, slip = self._costs(price, unit, pos['quantity'], tick)
        self.cash_net += pnl - comm - slip
        self.cash_gross += pnl
        self._record(date, variety, pos['symbol'], pos['direction'], action, price,
                     pos['quantity'], pnl, pos['entry_price'], comm, slip,
                     exec_round, order_price, close_today, fp_cost=fp_cost,
                     prev_mark=pos.get('last_close'))
        del self.positions[variety]
        return pnl

    def _record(self, date, v, sym, direction, action, price, qty, pnl,
                entry_price, comm, slip, exec_round, order_price, day_close,
                fp_cost=None, prev_mark=None):
        """统一成交记录(列序对齐 jesse; _prev_mark 为内部归因字段, 输出前剔除)。"""
        self.trades.append({
            'date': date, 'variety': v, 'symbol': sym,
            'direction': 'long' if direction == 1 else 'short', 'action': action,
            'price': float(price), 'quantity': int(qty),
            'pnl': (float(pnl) if (pnl is not None and action != 'open') else None),
            'entry_price': float(entry_price), 'commission': float(comm),
            'slippage': float(slip), 'exec_round': exec_round,
            'order_price': order_price, 'day_close': day_close, 'fp_cost': fp_cost,
            '_prev_mark': prev_mark})

    # ---- 日终 ----
    def mark_day(self, date, contract_close):
        """日终盯市并落一日记录。

        Args: date(交易日), contract_close(dict{symbol: 当日收盘价})
        算法: 权益=现金 + Σ持仓浮盈; 权重=名义*方向/capital; 杠杆=Σ名义/capital;
              品种归因: 新仓当日=(close-entry), 旧仓=(close-昨收); 减去当日费用
        边界: 无收盘价的持仓按最后已知价(不更新权益)
        """
        eq_net = self.cash_net
        eq_gross = self.cash_gross
        for v, pos in self.positions.items():
            c = contract_close.get(pos['symbol'], np.nan)
            if not np.isfinite(c):        # 当日无收盘价→沿用最后已知价(浮盈平推, 勿丢弃)
                c = pos.get('last_close', pos['entry_price'])
            pnl = pos['quantity'] * pos['unit'] * (c - pos['entry_price']) * pos['direction']
            eq_net += pnl
            eq_gross += pnl
        self.daily.append({'date': date, 'cash_net': self.cash_net,
                           'cash_gross': self.cash_gross, 'equity_net': eq_net,
                           'equity_gross': eq_gross, 'positions': len(self.positions)})
        w = np.zeros(len(self.varieties))
        tot_notional = 0.0
        for v, pos in self.positions.items():
            c = contract_close.get(pos['symbol'], np.nan)
            if not np.isfinite(c):
                c = pos.get('last_close', pos['entry_price'])
            notional = pos['quantity'] * pos['unit'] * c
            if v in self.vi:
                w[self.vi[v]] = notional * pos['direction'] / self.capital
            tot_notional += notional
        self.weights.append(w)
        self.leverage.append(tot_notional / self.capital)
        # ---- 品种归因(恒等式: Σ品种日PnL ≡ 总PnL) ----
        # 平仓腿: (成交价-该仓昨收)×qty×unit×方向 - 费用; 开仓腿: -费用;
        # 续持仓: (今收-该仓昨收)×qty×unit×方向; 昨收=pos['last_close'](新仓=开仓价)
        vpnl = np.zeros(len(self.varieties))
        for tr in self.trades[self._day_trades_start:]:
            vi = self.vi.get(tr['variety'])
            if vi is None:
                continue
            costs = (tr.get('commission') or 0.0) + (tr.get('slippage') or 0.0)
            if tr['action'] == 'open':
                vpnl[vi] -= costs
                continue
            d = 1 if tr['direction'] == 'long' else -1
            pm = tr.get('_prev_mark')
            if pm is not None and np.isfinite(pm):
                vpnl[vi] += (tr['price'] - float(pm)) * tr['quantity'] * \
                    TRADE_UNITS.get(tr['variety'], 1.0) * d - costs
            else:
                vpnl[vi] += (tr.get('pnl') or 0.0) - costs
        for v, pos in self.positions.items():
            vi = self.vi.get(v)
            if vi is None:
                continue
            c = contract_close.get(pos['symbol'], np.nan)
            if not np.isfinite(c):
                c = pos.get('last_close', pos['entry_price'])
            pm = pos.get('last_close', pos['entry_price'])
            vpnl[vi] += pos['quantity'] * pos['unit'] * (c - pm) * pos['direction']
        self.var_pnl.append(vpnl)
        # 更新盯市基准(在归因之后)
        for v, pos in self.positions.items():
            c = contract_close.get(pos['symbol'], np.nan)
            if not np.isfinite(c):
                c = pos.get('last_close', pos['entry_price'])
            pos['last_close'] = float(c)
        self._day_trades_start = len(self.trades)

    # ---- 输出 ----
    def finalize(self, out_dir, label, extra_meta=None):
        """写全部结果文件(契约对齐 jesse), 返回指标 dict。

        Args: out_dir, label, extra_meta(dict并入meta.json)
        Returns: metrics dict
        算法: 逐日DataFrame→equity序列→compute_metrics/yearly/oos→写CSV/summary/meta
        边界: 无交易日→空输出(指标NaN)
        """
        os.makedirs(out_dir, exist_ok=True)
        daily = pd.DataFrame(self.daily)
        trades = pd.DataFrame(self.trades)
        if len(daily):
            eq = pd.Series(daily['equity_net'].values,
                           index=pd.DatetimeIndex(daily['date']))
        else:
            eq = pd.Series(dtype=float)
        m = compute_metrics(eq, self.capital, trades if len(trades) else None)
        yr = yearly_returns(eq, self.capital) if len(eq) else pd.Series(dtype=float)
        oos = oos_metrics(eq, self.capital, '2021-01-01',
                          trades if len(trades) else None) if len(eq) else {}
        W = np.array(self.weights) if self.weights else np.zeros((0, len(self.varieties)))
        lev = np.array(self.leverage) if self.leverage else np.zeros(0)
        VP = np.array(self.var_pnl) if self.var_pnl else np.zeros((0, len(self.varieties)))
        att = float(VP.sum()) if VP.size else 0.0
        eq_tot = float(eq.values[-1] - self.capital) if len(eq) else 0.0
        print(f'[审计-单腿] {label} 品种归因合计 {att:,.2f} vs 总PnL {eq_tot:,.2f} '
              f'(差 {att-eq_tot:,.2f}, 应≈0) | 成交 {len(trades)}笔', flush=True)
        print(metrics_summary_line(label, m), flush=True)
        dt = daily['date'].values if len(daily) else np.array([])
        pd.DataFrame(VP, index=dt, columns=self.varieties).to_csv(
            os.path.join(out_dir, 'variety_daily_pnl.csv'), index_label='date')
        pd.DataFrame(W, index=dt, columns=self.varieties).to_csv(
            os.path.join(out_dir, 'weights.csv'), index_label='date')
        pd.DataFrame({'leverage': lev}, index=dt).to_csv(
            os.path.join(out_dir, 'leverage.csv'), index_label='date')
        daily.to_csv(os.path.join(out_dir, 'daily_account.csv'), index=False)
        if len(trades):
            trades = trades.drop(columns=['_prev_mark'], errors='ignore')
        trades.to_csv(os.path.join(out_dir, 'trades.csv'), index=False)
        with open(os.path.join(out_dir, 'summary.txt'), 'w', encoding='utf-8') as f:
            f.write(f'{label} | 资金{self.capital:,.0f} | 框架口径(费万1+1tick)\n')
            f.write(metrics_summary_line('指标', m) + '\n')
            if oos:
                f.write(f'OOS(2021+): 夏普{oos.get("sharpe", np.nan):.3f} '
                        f'区间累计{oos.get("cum", np.nan):+.2%} '
                        f'回撤{oos.get("max_dd", np.nan):.2%}\n')
            f.write('逐年: ' + ', '.join(f'{y}:{v*100:.1f}' for y, v in yr.items()) + '\n')
            f.write('触板被挡: ' + _limit_blocked_line(self.limit_blocked, len(trades)) + '\n')
        meta = {'label': label, 'capital': self.capital,
                'start': str(dt[0]) if len(dt) else None,
                'end': str(dt[-1]) if len(dt) else None,
                'n_trades': int(len(trades)),
                'limit_blocked': int(self.limit_blocked),
                'built': time.strftime('%Y-%m-%d %H:%M:%S')}
        if extra_meta:
            meta.update(extra_meta)
        with open(os.path.join(out_dir, 'meta.json'), 'w', encoding='utf-8') as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        return m


# ============================================================
# 4) 可视化（移植 u1_strategy.py 同一实现）
# ============================================================
import matplotlib                                                     # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                       # noqa: E402
import matplotlib.ticker as mtick                                     # noqa: E402
import seaborn as sns                                                 # noqa: E402

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

EXIT_ACTS = {'stop_loss', 'close_no_signal', 'close_replace',
             'close_no_candidate', 'take_profit'}


def _leg_data(leg_dir):
    """读取单腿/组合结果CSV(与 u1_strategy._leg_data 同契约)。

    Args: leg_dir; Returns: dict(eq,eqg,pos,tr,vp,lev,W,sync)
    算法: 逐文件读取, 缺失→None; 日期归一
    边界: market_sync_series 缺失→sync=None(子图降级)
    """
    da = pd.read_csv(os.path.join(leg_dir, 'daily_account.csv'), parse_dates=['date'])
    da['date'] = pd.DatetimeIndex(da['date']).normalize()
    g = da.groupby('date')
    out = {'eq': g['equity_net'].last(), 'eqg': g['equity_gross'].last(),
           'pos': g['positions'].last()}
    p = os.path.join(leg_dir, 'trades.csv')
    out['tr'] = None
    if os.path.exists(p):
        t = pd.read_csv(p)
        if len(t):
            t['date'] = pd.to_datetime(t['date'], format='mixed')
            out['tr'] = t
    p = os.path.join(leg_dir, 'variety_daily_pnl.csv')
    out['vp'] = None
    if os.path.exists(p):
        v = pd.read_csv(p, index_col=0, parse_dates=True)
        v.index = pd.DatetimeIndex(v.index).normalize()
        out['vp'] = v
    p = os.path.join(leg_dir, 'leverage.csv')
    out['lev'] = None
    if os.path.exists(p):
        lv = pd.read_csv(p, index_col=0, parse_dates=True)
        lv.index = pd.DatetimeIndex(lv.index).normalize()
        out['lev'] = lv['leverage']
    p = os.path.join(leg_dir, 'weights.csv')
    out['W'] = None
    if os.path.exists(p):
        w = pd.read_csv(p, index_col=0, parse_dates=True)
        w.index = pd.DatetimeIndex(w.index).normalize()
        out['W'] = w
    p = os.path.join(leg_dir, 'market_sync_series.csv')
    out['sync'] = None
    if os.path.exists(p):
        ms = pd.read_csv(p, index_col=0, parse_dates=True)
        ms.index = pd.DatetimeIndex(ms.index).normalize()
        out['sync'] = ms['market_sync']
    return out


def _underwater_spans(net_worth):
    """水下区间提取。Args: net_worth; Returns: (spans, longest); 边界: 无→([],None)"""
    peak = net_worth.cummax()
    under = net_worth < peak
    spans, start, prev = [], None, None
    for dt, flag in under.items():
        if flag and start is None:
            start = dt
        elif not flag and start is not None:
            spans.append((start, prev))
            start = None
        prev = dt
    if start is not None:
        spans.append((start, net_worth.index[-1]))
    longest = max(spans, key=lambda x: (x[1] - x[0]).days) if spans else None
    return spans, longest


def _rolling_win_rate_active(rets, window):
    """滚动胜率(剔除空仓/零收益日)。Args: rets,window; 边界: 全零→NaN"""
    def _wr(x):
        x = x[x != 0]
        return float((x > 0).mean()) if len(x) else np.nan
    return rets.rolling(window, min_periods=min(60, window)).apply(_wr, raw=True)


def _rolling_pl_ratio(rets, window):
    """滚动盈亏比(日均盈利/日均亏损)。Args: rets,window; 边界: 无亏损→NaN"""
    def _pl(x):
        g, l = x[x > 0].mean(), abs(x[x < 0].mean())
        return float(g / l) if (len(x[x < 0]) and np.isfinite(l) and l > 0) else np.nan
    return rets.rolling(window, min_periods=min(60, window)).apply(_pl, raw=True)


def _action_categories(tr):
    """交易action中文化分类(含take_profit)。Args: tr; Returns: DataFrame(variety,action_cat)"""
    if tr is None or tr.empty:
        return pd.DataFrame(columns=['variety', 'action_cat'])
    m = {'stop_loss': '止损平仓', 'close_no_signal': '无信号平仓',
         'close_replace': '换仓平仓', 'close_no_candidate': '无候选平仓',
         'take_profit': '止盈平仓', 'entry_revert': '假阳性平腿',
         'revert_exit': '假阳性回补', 'revert_reentry': '假阳性重开仓',
         'close_delist': '到期结算'}
    cat = tr['action'].map(m)
    is_open = tr['action'].eq('open')
    cat[is_open] = np.where(tr.loc[is_open, 'direction'].eq('long'), '开多', '开空')
    out = pd.DataFrame({'variety': tr['variety'], 'action_cat': cat})
    return out[~out['action_cat'].isna()]


def plot_performance(data_dir, cap, title, save_path):
    """16子图绩效总览(对照 jesse_strategy.plot_backtest_results)。

    Args: data_dir(腿/组合结果目录), cap(初始资金), title, save_path
    Returns: 无
    算法: 累计净/毛+水下区间/回撤/杠杆/滚动夏普/滚动胜率/滚动盈亏比/月度热图/
          权重热图/板块PnL/品种PnL/action分布/日收益分布/持仓与杠杆/regime/
          sync时序/年度收益
    边界: vp/W/tr/sync 缺失→对应子图占位
    """
    d = _leg_data(data_dir)
    eq = d['eq']
    r_cum = eq.diff() / cap
    r_cum.iloc[0] = (eq.iloc[0] - cap) / cap
    net_worth = eq / cap
    cum_net = net_worth - 1.0
    cum_gross = d['eqg'] / cap - 1.0
    peak = net_worth.cummax()
    drawdown = net_worth - peak
    uw_spans, longest = _underwater_spans(net_worth)
    r_add = (eq.diff() / cap).dropna()
    net_sharpe = float(r_add.mean() * 250 / (r_add.std() * np.sqrt(250))) \
        if r_add.std() > 0 else np.nan
    rg_add = (d['eqg'].diff() / cap).dropna()
    gross_sharpe = float(rg_add.mean() * 250 / (rg_add.std() * np.sqrt(250))) \
        if rg_add.std() > 0 else np.nan
    cum_return = float(cum_net.iloc[-1])
    annual_return = float((eq.diff() / cap).dropna().mean() * 250)
    max_dd = float(drawdown.min())
    calmar = annual_return / abs(max_dd) if max_dd < 0 else np.nan
    tr = d['tr']
    if tr is not None and len(tr):
        ex_t = tr[tr['action'].isin(EXIT_ACTS) & tr['pnl'].notna()].sort_values('date')
        n_closed = len(ex_t)
        win_rate = float((ex_t['pnl'] > 0).mean()) if n_closed else np.nan
        avg_w = float(ex_t.loc[ex_t['pnl'] > 0, 'pnl'].mean()) if n_closed else np.nan
        avg_l = float(abs(ex_t.loc[ex_t['pnl'] <= 0, 'pnl'].mean())) if n_closed else np.nan
        pl_ratio = avg_w / avg_l if (avg_l and np.isfinite(avg_l)) else np.nan
    else:
        n_closed, win_rate, pl_ratio = 0, np.nan, np.nan
    nz = r_cum[r_cum != 0]
    day_win_rate = float((nz > 0).mean()) if len(nz) else np.nan
    avg_lev = float(d['lev'].mean()) if d['lev'] is not None else np.nan

    fig, axes = plt.subplots(4, 4, figsize=(34.6, 20.8))
    axes = axes.flatten()
    fig.suptitle(
        f"{title} | 累计净收益 {cum_return:.2%} | 年化 {annual_return:.2%} | "
        f"夏普 {net_sharpe:.2f} | 最大回撤 {max_dd:.2%} | Calmar {calmar:.2f} | "
        f"交易胜率 {win_rate:.2%}({n_closed}笔) | 日胜率 {day_win_rate:.2%} | "
        f"盈亏比 {pl_ratio:.2f} | 平均杠杆 {avg_lev:.2f}", fontsize=14)

    ax = axes[0]
    ax.plot(cum_net.index, cum_net.values, color='blue',
            label=f'Net (Final: {cum_net.iloc[-1]:.2f}, Sharpe: {net_sharpe:.2f})')
    ax.plot(cum_gross.index, cum_gross.values, color='green', alpha=0.7,
            label=f'Gross (Final: {cum_gross.iloc[-1]:.2f}, Sharpe: {gross_sharpe:.2f})')
    ax.plot(peak.index, peak.values - 1.0, color='gray', linewidth=0.7,
            linestyle='--', alpha=0.8, label='Running Peak')
    ax.fill_between(cum_net.index, cum_net.values, peak.values - 1.0,
                    where=net_worth.values < peak.values,
                    color='red', alpha=0.12, label=f'水下区间({len(uw_spans)}段)')
    if longest is not None:
        s0, s1 = longest
        ax.axvspan(s0, s1, color='orange', alpha=0.30)
        mid = s0 + (s1 - s0) / 2
        ax.annotate(f'最长水下期 {(s1 - s0).days}天\n{s0.date()} → {s1.date()}',
                    xy=(mid, float(cum_net.loc[s0:s1].min())),
                    xytext=(0, 42), textcoords='offset points', ha='center',
                    fontsize=9, color='darkred',
                    arrowprops=dict(arrowstyle='->', color='darkred'))
    ax.set_title('Cumulative Return（含水下期标注）')
    ax.set_ylabel('Cumulative Return')
    ax.legend(fontsize='small')
    ax.grid(True)

    ax = axes[1]
    ax.fill_between(drawdown.index, 0, drawdown.values * 100, color='red', alpha=0.3)
    if longest is not None:
        s0, s1 = longest
        ax.axvspan(s0, s1, color='orange', alpha=0.35,
                   label=f'最长水下期 {(s1 - s0).days}天')
        ax.annotate(f'{(s1 - s0).days}天',
                    xy=(s0 + (s1 - s0) / 2, float(drawdown.min() * 100)),
                    xytext=(0, 12), textcoords='offset points', ha='center',
                    fontsize=9, color='darkred')
        ax.legend(fontsize='small')
    ax.set_title('Drawdown (%)（水下期高亮）')
    ax.set_ylabel('Drawdown %')
    ax.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax.grid(True)

    ax = axes[2]
    if d['lev'] is not None:
        ax.plot(d['lev'].index, d['lev'].values, color='purple')
        ax.set_title('Leverage Ratio (Total Notional / Capital)')
        ax.set_ylabel('Leverage')
        ax.grid(True)
    else:
        ax.text(0.5, 0.5, 'No leverage data', ha='center', va='center')
        ax.set_title('Leverage (unavailable)')

    ax = axes[3]
    window = 250
    rolling_sharpe = r_add.rolling(window, min_periods=min(60, window)).apply(
        lambda x: (np.mean(x) * 250) / (np.std(x) * np.sqrt(250))
        if np.std(x) != 0 else np.nan, raw=True)
    ax.plot(rolling_sharpe.index, rolling_sharpe.values, color='orange')
    ax.axhline(net_sharpe, color='red', linestyle='--', linewidth=1)
    ax.set_title(f'Rolling {window}-Day Sharpe Ratio (Annualized)')
    ax.set_ylabel('Sharpe Ratio')
    ax.grid(True)

    ax = axes[4]
    wr60 = _rolling_win_rate_active(r_cum, 60)
    wr250 = _rolling_win_rate_active(r_cum, 250)
    ax.plot(wr60.index, wr60.values, label='日胜率60日(剔空仓)', color='steelblue')
    ax.plot(wr250.index, wr250.values, label='日胜率250日(剔空仓)', color='darkorange')
    if tr is not None and len(tr) and n_closed:
        wr_trade = ex_t['pnl'].rolling(250, min_periods=60).apply(
            lambda x: float(np.mean(np.asarray(x) > 0)), raw=True)
        ax.plot(ex_t['date'].values, wr_trade.values,
                label='交易胜率(滚动250笔)', color='seagreen',
                linestyle='--', linewidth=1.2)
    ax.axhline(0.5, color='gray', linestyle='--', linewidth=1)
    ax.set_title('Rolling Win Rate（日收益剔除空仓日 / 交易口径）')
    ax.set_ylabel('Win Rate')
    ax.legend(fontsize='small')
    ax.grid(True)

    ax = axes[5]
    plr = _rolling_pl_ratio(r_cum, 250)
    ax.plot(plr.index, plr.values, color='teal')
    ax.axhline(1.0, color='gray', linestyle='--', linewidth=1)
    ax.set_title('Rolling Profit/Loss Ratio (250日)')
    ax.set_ylabel('PL Ratio')
    ax.grid(True)

    ax = axes[6]
    monthly_ret = r_cum.resample('ME').sum()
    if len(monthly_ret):
        mdf = monthly_ret.to_frame('return')
        mdf['year'] = mdf.index.year
        mdf['month'] = mdf.index.month
        pivot = mdf.pivot_table(values='return', index='month', columns='year',
                                aggfunc='first')
        sns.heatmap(pivot, annot=True, fmt='.2%', cmap='RdYlGn', center=0, ax=ax,
                    annot_kws={'fontsize': 7}, cbar_kws={'label': 'Monthly Return'})
        ax.set_title('Monthly Returns Heatmap (加法口径, 占初始资金)')
    else:
        ax.text(0.5, 0.5, 'No date info for monthly heatmap', ha='center', va='center')
        ax.set_title('Monthly Returns (unavailable)')

    ax = axes[7]
    if d['W'] is not None and d['W'].shape[1] > 0 and d['vp'] is not None:
        var_total = d['vp'].sum()
        order = var_total.sort_values(ascending=False).index
        cols = [c for c in order if c in d['W'].columns]
        ws = d['W'][cols].T
        sns.heatmap(ws, xticklabels=False, yticklabels=True, cmap='coolwarm',
                    center=0, ax=ax, cbar_kws={'label': 'Weight'})
        ax.set_title('Position Weights Over Time (按净PnL排序)')
        ax.set_xlabel('Time Step')
        ax.tick_params(axis='y', labelsize=8)
    else:
        ax.text(0.5, 0.5, 'No variety weight data', ha='center', va='center')
        ax.set_title('Weights Heatmap (unavailable)')

    ax = axes[8]
    if d['vp'] is not None and d['vp'].shape[1]:
        sector_items = []
        for sector, vs in C.sector_groups.items():
            cols = [v for v in vs if v in d['vp'].columns]
            if not cols:
                continue
            sec_pnl = d['vp'][cols].sum(axis=1) / cap
            sector_items.append((sector, sec_pnl))
        sector_items.sort(key=lambda x: x[1].sum(), reverse=True)
        colors = plt.cm.tab10(np.linspace(0, 1, max(len(sector_items), 1)))
        for (sector, sec_pnl), color in zip(sector_items, colors):
            cum_sec = sec_pnl.cumsum()
            shp = (np.mean(sec_pnl) * 250) / (np.std(sec_pnl) * np.sqrt(250)) \
                if np.std(sec_pnl) != 0 else np.nan
            ax.plot(cum_sec.index, cum_sec.values, label=f'{sector} (F {cum_sec.iloc[-1]:.2f}, S {shp:.2f})',
                    color=color, linewidth=1.5)
        ax.set_title('Sector Strategy Net PnL (暴露归因, 累计净PnL/本金)')
        ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1), fontsize='x-small',
                  ncol=1, frameon=False, handlelength=1.5, handletextpad=0.5)
        ax.grid(True)
    else:
        ax.text(0.5, 0.5, 'No sector PnL data', ha='center', va='center')
        ax.set_title('Sector Net PnL (unavailable)')

    ax = axes[9]
    if d['vp'] is not None and d['vp'].shape[1]:
        var_pnl_sorted = sorted(d['vp'].columns,
                                key=lambda v: d['vp'][v].sum(), reverse=True)
        cmap = plt.cm.tab20
        for i, var in enumerate(var_pnl_sorted):
            vp = d['vp'][var] / cap
            cum_vp = vp.cumsum()
            ax.plot(cum_vp.index, cum_vp.values, linewidth=1, color=cmap(i % 20),
                    label=f'{var} (F {cum_vp.iloc[-1]:.2f})')
        ax.set_title('All Variety Strategy Net PnL (暴露归因, 累计净PnL/本金)')
        ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1), fontsize='xx-small',
                  ncol=3, frameon=False, handlelength=1.2, handletextpad=0.4,
                  columnspacing=0.8)
        ax.grid(True)
    else:
        ax.text(0.5, 0.5, 'No variety PnL data', ha='center', va='center')
        ax.set_title('Variety Net PnL (unavailable)')

    ax = axes[10]
    cat_df = _action_categories(tr)
    if not cat_df.empty:
        ct = pd.crosstab(cat_df['variety'], cat_df['action_cat'])
        ct = ct.loc[ct.sum(axis=1).sort_values(ascending=False).index]
        ct.index = [f'{v}(n={int(s)})' for v, s in zip(ct.index, ct.sum(axis=1))]
        prop = ct.div(ct.sum(axis=1), axis=0)
        order_cats = ['开多', '开空', '止损平仓', '无信号平仓', '换仓平仓',
                      '无候选平仓', '止盈平仓', '到期结算']
        prop = prop[[c for c in order_cats if c in prop.columns]]
        prop.plot.bar(stacked=True, ax=ax, colormap='tab10', width=0.9)
        ax.set_title('Action Distribution per Variety (比例)')
        ax.set_xlabel('Variety')
        ax.set_ylabel('Proportion')
        ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1), fontsize='x-small', ncol=1)
        ax.tick_params(axis='x', labelsize=8, rotation=90)
    else:
        ax.text(0.5, 0.5, 'No trades data', ha='center', va='center')
        ax.set_title('Action Distribution (unavailable)')

    ax = axes[11]
    sns.histplot(r_cum.values, bins=80, kde=True, ax=ax, color='steelblue',
                 edgecolor='white')
    ax.axvline(0, color='red', linestyle='--', linewidth=1)
    ax.set_title(f'Daily Return Distribution (σ={r_cum.std():.4f}, 加法口径)')
    ax.set_xlabel('Daily Return')
    ax.grid(True)

    ax = axes[12]
    ax.plot(d['pos'].index, d['pos'].values, color='navy', label='持仓品种数')
    ax.set_ylabel('Position Count', color='navy')
    if d['lev'] is not None:
        ax2 = ax.twinx()
        ax2.plot(d['lev'].index, d['lev'].values, color='purple', alpha=0.7, label='杠杆')
        ax2.set_ylabel('Leverage', color='purple')
    ax.set_title('Position Count & Leverage')
    ax.grid(True)

    ax = axes[13]
    if d['sync'] is not None:
        ms = d['sync'].reindex(net_worth.index).ffill()
        regime = np.full(len(ms), '中性', dtype=object)
        regime[ms.values >= C.NC_REGIME_HIGH] = '高共振'
        regime[ms.values <= C.NC_REGIME_LOW] = '低共振'
        colors = {'高共振': 'crimson', '中性': 'gray', '低共振': 'seagreen'}
        for rg in ['高共振', '中性', '低共振']:
            mask = regime == rg
            cum_rg = pd.Series(np.where(mask, r_cum.values, 0.0),
                               index=r_cum.index).cumsum()
            ax.plot(cum_rg.index, cum_rg.values,
                    label=f'{rg} (累计{cum_rg.iloc[-1]:.2f}, {int(mask.sum())}日)',
                    color=colors[rg], linewidth=1.3)
        ax.set_title('Net PnL Attributed by Market Sync Regime')
        ax.set_ylabel('Cumulative Net PnL')
        ax.legend(fontsize='small')
        ax.grid(True)
    else:
        ax.text(0.5, 0.5, 'No market_sync data (puppy无共振)', ha='center', va='center')
        ax.set_title('Regime Attribution (unavailable)')

    ax = axes[14]
    if d['sync'] is not None:
        ms = d['sync'].reindex(net_worth.index).ffill()
        ax.plot(ms.index, ms.values, color='steelblue', linewidth=0.8)
        ax.axhline(C.NC_REGIME_HIGH, color='crimson', linestyle='--', linewidth=1,
                   label=f'高共振阈值 {C.NC_REGIME_HIGH}')
        ax.axhline(C.NC_REGIME_LOW, color='seagreen', linestyle='--', linewidth=1,
                   label=f'低共振阈值 {C.NC_REGIME_LOW}')
        ax.set_title('Market Sync Time Series')
        ax.set_ylabel('market_sync')
        ax.legend(fontsize='small')
        ax.grid(True)
    else:
        ax.text(0.5, 0.5, 'No market_sync data (puppy无共振)', ha='center', va='center')
        ax.set_title('Market Sync (unavailable)')

    ax = axes[15]
    yearly = r_cum.resample('YE').sum()
    colors = ['seagreen' if v >= 0 else 'crimson' for v in yearly.values]
    ax.bar(yearly.index.year.astype(str), yearly.values, color=colors)
    ax.set_title('Annual Net Return (加法口径; 各腿=占各自本金)')
    ax.set_ylabel('Net Return')
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1.0))
    ax.tick_params(axis='x', labelsize=8, rotation=45)
    ax.grid(True, axis='y')

    fig.tight_layout(rect=[0, 0, 1, 0.955], h_pad=1.8, w_pad=1.2)
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'[viz] 绩效总览已保存: {save_path}', flush=True)


def plot_execution_analysis(tr, cap, title, save_path):
    """执行层分析(2×3; 与 jesse 同布局; puppy 无被动轮→exec_round 全为 close)。

    Args: tr(trades), cap, title, save_path; Returns: 无
    算法: 成交笔数按action/轮次/年份; 单笔成本分布; 净成本时间线; 年度成本分解
    边界: 无成交→跳过
    """
    if tr is None or tr.empty:
        return
    df = tr.copy()
    df['date'] = pd.to_datetime(df['date'], format='mixed')
    tick = df['variety'].map(TICK_SIZES).fillna(1.0)
    unit = df['variety'].map(TRADE_UNITS).fillna(1)
    dsign = np.where(df['direction'].values == 'long', 1, -1)
    price = df['price'].values.astype(float)
    qty = df['quantity'].values.astype(float)
    is_exit = df['action'].isin(EXIT_ACTS).values
    is_entry = df['action'].eq('open').values
    day_close = pd.to_numeric(df.get('day_close'), errors='coerce').values \
        if 'day_close' in df.columns else np.full(len(df), np.nan)
    ok = np.isfinite(day_close)
    gain_tick = np.full(len(df), np.nan)
    gain_yuan = np.zeros(len(df))
    m1 = is_exit & ok
    gain_tick[m1] = (price[m1] - day_close[m1]) * dsign[m1] / tick.values[m1]
    gain_yuan[m1] = (price[m1] - day_close[m1]) * dsign[m1] * qty[m1] * unit.values[m1]
    m2 = is_entry & ok
    gain_tick[m2] = (day_close[m2] - price[m2]) * dsign[m2] / tick.values[m2]
    gain_yuan[m2] = (day_close[m2] - price[m2]) * dsign[m2] * qty[m2] * unit.values[m2]
    cost_yuan = (pd.to_numeric(df.get('commission'), errors='coerce').fillna(0).values +
                 pd.to_numeric(df.get('slippage'), errors='coerce').fillna(0).values)

    fig, axes = plt.subplots(2, 3, figsize=(21, 11))
    axes = axes.flatten()

    ax = axes[0]
    cat = df['action'].map({'open': '开仓', 'stop_loss': '止损平仓',
                            'close_no_signal': '结构/Rev2/最长持有平仓',
                            'close_delist': '到期结算',
                            'take_profit': '止盈平仓'}).fillna(df['action'])
    vc = cat.value_counts()
    if len(vc):
        vc.plot.bar(ax=ax, color=plt.cm.tab20(np.linspace(0, 1, len(vc))))
        for i, (k, v) in enumerate(vc.items()):
            ax.text(i, v, f'{v}', ha='center', va='bottom', fontsize=8)
    ax.set_title(f'成交笔数按类别(共{len(df)}笔)')
    ax.tick_params(axis='x', labelsize=8, rotation=30)
    ax.grid(axis='y')

    ax = axes[1]
    g1 = pd.Series(gain_tick)[m1]
    g1 = g1[~g1.isna()]
    if len(g1):
        ax.hist(g1, bins=60, color='steelblue', alpha=0.7)
    ax.axvline(0, color='black', ls='--', lw=1)
    ax.set_title(f'出场端执行增益tick: (成交价-当日收盘)×方向/tick\n'
                 f'n={len(g1)}, 均值{g1.mean() if len(g1) else 0:.2f}, '
                 f'中位{g1.median() if len(g1) else 0:.2f}')
    ax.set_xlabel('tick')
    ax.grid(alpha=0.3)

    ax = axes[2]
    g2 = pd.Series(gain_tick)[m2]
    g2 = g2[~g2.isna()]
    if len(g2):
        ax.hist(g2, bins=60, color='darkorange', alpha=0.7)
    ax.axvline(0, color='black', ls='--', lw=1)
    ax.set_title(f'入场端执行增益tick: (当日收盘-成交价)×方向/tick\n'
                 f'n={len(g2)}, 均值{g2.mean() if len(g2) else 0:.2f}, '
                 f'中位{g2.median() if len(g2) else 0:.2f}')
    ax.set_xlabel('tick')
    ax.grid(alpha=0.3)

    ax = axes[3]
    daily_g = pd.DataFrame({'exit_g': np.where(m1, gain_yuan, 0.0),
                            'entry_g': np.where(m2, gain_yuan, 0.0),
                            'cost': cost_yuan}).groupby(
        df['date'].values).sum().sort_index()
    cum = daily_g.cumsum()
    ax.plot(cum.index, cum['exit_g'], color='steelblue',
            label=f"出场增益 {cum['exit_g'].iloc[-1]:,.0f}元")
    ax.plot(cum.index, cum['entry_g'], color='darkorange',
            label=f"入场增益 {cum['entry_g'].iloc[-1]:,.0f}元")
    ax.plot(cum.index, -cum['cost'], color='crimson',
            label=f"交易成本 {-cum['cost'].iloc[-1]:,.0f}元")
    net_line = cum['exit_g'] + cum['entry_g'] - cum['cost']
    ax.plot(cum.index, net_line, color='green', lw=2,
            label=f"执行层净增益 {net_line.iloc[-1]:,.0f}元")
    ax.axhline(0, color='black', lw=0.8)
    ax.set_title('累计执行层增益时间线(相对当日收盘成交口径, 元)')
    ax.legend(fontsize='small')
    ax.grid(alpha=0.3)

    ax = axes[4]
    ax.hist(cost_yuan[cost_yuan > 0], bins=60, color='crimson', alpha=0.7)
    ax.set_title(f'单笔交易成本分布(元) 合计{cost_yuan.sum():,.0f}')
    ax.set_xlabel('元/笔')
    ax.grid(alpha=0.3)

    ax = axes[5]
    dyy = daily_g.copy()
    dyy['year'] = pd.DatetimeIndex(dyy.index).year
    yg = dyy.groupby('year').sum()
    x = np.arange(len(yg))
    ax.bar(x - 0.3, yg['exit_g'], width=0.3, label='出场增益', color='steelblue')
    ax.bar(x, yg['entry_g'], width=0.3, label='入场增益', color='darkorange')
    ax.bar(x + 0.3, -yg['cost'], width=0.3, label='交易成本', color='crimson')
    net_yr = yg['exit_g'] + yg['entry_g'] - yg['cost']
    ax.plot(x, net_yr, 'g^-', label='净增益', markersize=5)
    ax.axhline(0, color='black', lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(yg.index, fontsize=8)
    ax.set_title('执行层增益年度分解(元)')
    ax.legend(fontsize='small')
    ax.grid(axis='y', alpha=0.3)

    fig.suptitle(f'{title} | 执行层分析 | 出场端均值 '
                 f'{g1.mean() if len(g1) else 0:.2f}tick/笔 | 入场端均值 '
                 f'{g2.mean() if len(g2) else 0:.2f}tick/笔 | 净增益 '
                 f'{net_line.iloc[-1] if len(net_line) else 0:,.0f}元', fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'[viz] 执行层分析已保存: {save_path}', flush=True)


def plot_legs_compare(out_root, legs, save_path):
    """腿对比(2×2: 归一权益/回撤/逐年分组柱/相关热图)。Args: out_root, legs, save_path"""
    datas, caps = {}, {}
    for n, _, _, _, cap in legs:
        datas[n] = _leg_data(os.path.join(out_root, f'leg_{n}'))
        caps[n] = cap
    names = list(datas.keys())
    fig, axes = plt.subplots(2, 2, figsize=(22, 13))
    fig.suptitle('腿对比分析', fontsize=16)

    ax = axes[0, 0]
    for n in names:
        ax.plot(datas[n]['eq'].index, datas[n]['eq'].values / caps[n],
                lw=1.1, label=f'{n}({caps[n]/1e4:.0f}万)')
    ax.axhline(1, color='k', lw=0.5)
    ax.legend(fontsize=9)
    ax.set_title('各腿归一化权益(初始资金=1)')
    ax.grid(True)

    ax = axes[0, 1]
    for n in names:
        dd = (datas[n]['eq'] / caps[n])
        dd = dd - dd.cummax()
        ax.plot(dd.index, dd.values * 100, lw=0.9, label=n)
    ax.legend(fontsize=9)
    ax.set_title('各腿回撤%')
    ax.grid(True)

    ax = axes[1, 0]
    yrs = {}
    for n in names:
        r_leg = datas[n]['eq'].diff() / caps[n]
        r_leg.iloc[0] = (datas[n]['eq'].iloc[0] - caps[n]) / caps[n]
        y = r_leg.resample('YE').sum()
        y.index = y.index.year
        yrs[n] = y
    all_years = sorted(set().union(*[set(y.index) for y in yrs.values()]))
    w = 0.8 / len(names)
    for k, n in enumerate(names):
        vals = [yrs[n].get(y, np.nan) * 100 for y in all_years]
        ax.bar([i + (k - len(names) / 2 + 0.5) * w for i in range(len(all_years))],
               vals, width=w, label=n)
    ax.set_xticks(range(len(all_years)))
    ax.set_xticklabels([str(y) for y in all_years], rotation=45, fontsize=8)
    ax.axhline(0, color='k', lw=0.5)
    ax.legend(fontsize=9)
    ax.set_title('各腿逐年收益%')
    ax.grid(True, axis='y')

    ax = axes[1, 1]
    rets = pd.DataFrame({n: datas[n]['eq'].diff() / caps[n] for n in names})
    corr = rets.corr()
    sns.heatmap(corr, cmap='coolwarm', vmin=0, vmax=1, annot=True, fmt='.2f',
                ax=ax, annot_kws={'fontsize': 10})
    ax.set_title('腿间日收益相关系数')

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'[viz] 腿对比图已保存: {save_path}', flush=True)


def plot_strategy_contrib(out_root, legs, save_path):
    """策略级腿贡献(2×2: 腿贡献堆叠/组合vs各腿/累计收益对比/水下对比)。"""
    total_cap = sum(cap for _, _, _, _, cap in legs)
    port = _leg_data(os.path.join(out_root, 'portfolio'))
    fig, axes = plt.subplots(2, 2, figsize=(22, 13))
    fig.suptitle(f'策略级腿贡献分析(总资金{total_cap/1e4:.0f}万)', fontsize=16)

    ax = axes[0, 0]
    leg_pnl = {}
    for n, _, _, _, cap in legs:
        p = os.path.join(out_root, f'leg_{n}', 'daily_account.csv')
        if os.path.exists(p):
            da = pd.read_csv(p, parse_dates=['date'])
            da['date'] = pd.DatetimeIndex(da['date']).normalize()
            le = da.groupby('date')['equity_net'].last()
            leg_pnl[n] = le.diff().fillna(le.iloc[0] - cap)
    if leg_pnl:
        pdf = pd.DataFrame(leg_pnl).fillna(0.0)
        pdf = pdf[~((pdf == 0).all(axis=1))]
        ax.stackplot(pdf.index, *[pdf[n].values for n in pdf.columns],
                     labels=pdf.columns, alpha=0.85)
        ax.legend(fontsize=9, loc='upper left')
    ax.set_title('腿贡献分解(逐日PnL堆叠, 元)')
    ax.grid(True)

    ax = axes[0, 1]
    for n, _, _, _, cap in legs:
        p = os.path.join(out_root, f'leg_{n}', 'daily_account.csv')
        if os.path.exists(p):
            da = pd.read_csv(p, parse_dates=['date'])
            da['date'] = pd.DatetimeIndex(da['date']).normalize()
            le = da.groupby('date')['equity_net'].last()
            ax.plot(le.index, le.values / cap, lw=0.9, alpha=0.75, label=f'{n}(单独)')
    ax.plot(port['eq'].index, port['eq'].values / total_cap, color='k', lw=1.5, label='组合')
    ax.axhline(1, color='k', lw=0.5)
    ax.legend(fontsize=9)
    ax.set_title('组合 vs 各腿(归一化)')
    ax.grid(True)

    ax = axes[1, 0]
    leg_cum = {}
    for n, _, _, _, cap in legs:
        p = os.path.join(out_root, f'leg_{n}', 'daily_account.csv')
        if os.path.exists(p):
            da = pd.read_csv(p, parse_dates=['date'])
            da['date'] = pd.DatetimeIndex(da['date']).normalize()
            le = da.groupby('date')['equity_net'].last()
            leg_cum[n] = le / cap - 1.0
    for n, cv in leg_cum.items():
        ax.plot(cv.index, cv.values, lw=0.9, alpha=0.7, label=n)
    pc = port['eq'] / total_cap - 1.0
    ax.plot(pc.index, pc.values, color='k', lw=1.5, label='组合')
    ax.axhline(0, color='k', lw=0.5)
    ax.legend(fontsize=9)
    ax.set_title('累计收益对比(组合=黑)')
    ax.grid(True)

    ax = axes[1, 1]
    for n, cv in leg_cum.items():
        dd = cv - cv.cummax()
        ax.plot(dd.index, dd.values * 100, lw=0.9, alpha=0.7, label=n)
    pdd = pc - pc.cummax()
    ax.plot(pdd.index, pdd.values * 100, color='k', lw=1.5, label='组合')
    ax.legend(fontsize=9)
    ax.set_title('回撤对比(组合=黑, 分散降回撤效果)')
    ax.grid(True)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'[viz] 腿贡献图已保存: {save_path}', flush=True)


def run_visualization(out_root, legs, single_leg=False):
    """统一可视化入口(每腿绩效+执行; 多腿时腿对比+贡献; 组合绩效)。

    Args: out_root(策略输出根), legs(LEGS列表), single_leg(单腿策略→跳过腿对比)
    Returns: 无
    算法: 逐腿 plot_performance + plot_execution_analysis; 多腿→腿对比+贡献;
          portfolio→performance + execution
    边界: 结果缺失→跳过
    """
    for name, _, _, _, cap in legs:
        ld = os.path.join(out_root, f'leg_{name}')
        if os.path.exists(os.path.join(ld, 'daily_account.csv')):
            plot_performance(ld, cap, f'{name} 单腿回测', os.path.join(ld, 'performance.png'))
            d = _leg_data(ld)
            plot_execution_analysis(d['tr'], cap, name, os.path.join(ld, 'execution.png'))
    pd_ = os.path.join(out_root, 'portfolio')
    ok = os.path.exists(os.path.join(pd_, 'daily_account.csv'))
    if len(legs) >= 2 and not single_leg:
        plot_legs_compare(out_root, legs, os.path.join(out_root, 'legs_compare.png'))
        if ok:
            plot_strategy_contrib(out_root, legs, os.path.join(pd_, 'contribution.png'))
    if ok:
        total_cap = sum(cap for _, _, _, _, cap in legs)
        plot_performance(pd_, total_cap, '策略组合表现(portfolio)',
                         os.path.join(pd_, 'performance.png'))
        d = _leg_data(pd_)
        plot_execution_analysis(d['tr'], total_cap, '组合', os.path.join(pd_, 'execution.png'))


if __name__ == '__main__':
    _c = sys.argv[1] if len(sys.argv) > 1 else ''
    if _c == 'build_1m':
        build_1min_index_cache()
    elif _c == 'build_bars':
        for _r in ['30min', '1h', '2h']:
            build_index_bars(_r, rebuild=True)
    else:
        print('用法: python puppy_core.py [build_1m|build_bars]')