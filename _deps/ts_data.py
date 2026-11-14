# -*- coding: utf-8 -*-
"""树模型趋势策略·纯时序全品种版 · 数据层(独立建缓存, 全部落在本目录)。

设计约束(用户要求):
  - 外部数据(桌面 CSV / <DATA_DIR>)一律只读, 不改动任何本地原始数据文件;
  - 所有衍生缓存(RuntimeCache)全部写入本目录的 cache/ 下, 不污染 puppy_strategy
    既有缓存目录(夜盘版 / 日盘版 / 全品种版的缓存保持原样)。

与"全品种版"(树模型趋势策略全品种/all_data.py)的差别(仅**一处**):
  1) **时间网格由"公共日盘时间点"放开为"按品种自身交易时段覆盖"**(含夜盘/凌晨盘)。
     纯时序版去掉了全部截面特征 → 无需跨品种时间对齐 → 每个品种可用它自己的全部
     交易时段(21:00~23:00 普通夜盘 / 21:00~01:00 加长夜盘 / 21:00~02:30 超长夜盘)
     参与特征计算与调仓。
     因此本层对 1min 指数面板与 1min 合约 bar **不再施加日盘掩码**(保留全部时段);
     其余缓存(15min 合约日频/到期天数/涨跌停/主力映射/Y02 流动性掩码)**与全品种版逐字相同**。

沿用全品种版不变:
  - 品种池 ALL_POOL = variety_book 全部非中金所品种(77 个);
  - Y02 流动性掩码(品种全合约总成交额&总持仓额连续 40 日 > 1 亿元);
  - 合约层(主力/次主力映射: 前一日 5 日均 OI 排名 + shift(1) + 到期/流动性硬筛);
  - 15min 合约日频聚合中仍保留日盘掩码: 其"每日末 bar"就是该交易日的**日盘收盘(15:00)**,
    而官方日收盘/日持仓量(OI)正是 15:00 的口径 → 去掉掩码结果相同, 故保持日盘口径以省内存。

数据源(只读):
  - 1min 指数: %USERPROFILE%\\Desktop\\index_min_data_wp.csv (持仓量加权指数, 90品种含中金所)
  - 1min 合约: %USERPROFILE%\\Desktop\\min_data_wp.csv (真实合约 bar)
  - 15min 合约: %USERPROFILE%\\Desktop\\15_min_data_wp.csv (合约级 OI/收盘)
  - 日频: <DATA_DIR>\\daily.csv (到期天数 ttm + 流动性掩码: amount/oi_close/close/per_unit)
  - 涨跌停: <DATA_DIR>\\limit.csv (每日 up_limit/down_limit, 用于成交可交易判定)

运行: python ts_data.py [build_index|build_con15|build_ttm|build_limits|build_liq|build_maps|build_con1m|all]
"""
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
# ★初稿就近复制版: puppy_core / variety_book 均已就近复制到本目录(_deps)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import puppy_core as P                                                    # noqa: E402

if P.C.PROJECT_ROOT not in sys.path:
    sys.path.insert(0, P.C.PROJECT_ROOT)
from variety_book import (short_variety_list, middle_variety_list,    # noqa: E402
                          long_variety_list, longest_variety_list)


def _build_all_pool():
    """全品种池 = variety_book 全部非中金所品种(剔重复旧码 ER, 其与 RI 同物)。

    Args: 无
    Returns: list[str] 标准大小写品种码(排序)
    算法: short ∪ middle ∪ long ∪ longest → 标准大小写归一(P._std_variety) → 去 ER
          → 仅保留有合约规格者(TRADE_UNITS/TICK_SIZES 均有)
    边界: 无语料/无规格的品种自动落选(如 ER 无数据)
    """
    book = (list(short_variety_list) + list(middle_variety_list)
            + list(long_variety_list) + list(longest_variety_list))
    std = {P._std_variety(v) for v in book}
    std.discard('ER')                     # ER=早籼稻旧码, 现代码 RI(去重)
    keep = [v for v in sorted(std)
            if v in P.TRADE_UNITS and v in P.TICK_SIZES]
    return keep


# ---- 全品种池(2026-10-16 用户确认: 纳入所有品种, 剔除中金所品种) ----
# 77 个: 仅日盘 22(AP/CJ/ec/fb/jd/lc/lg/lh/PK/ps/SF/si/SM/UR/bb/JR/LR/PM/RI/RS/WH/wr)
#        + 普通夜盘 43 + 加长夜盘 9(al/ao/bc/cu/ni/pb/sn/ss/zn) + 超长夜盘 3(ag/au/sc)
ALL_POOL = _build_all_pool()

DAY_SESSION = ((9, 0), (15, 0))        # 日盘时间窗(含端点 09:00 / 15:00)
BACKTEST_START = '2015-01-01'
END = '2026-09-02'                     # 与定稿一致(盘中时间戳排他语义, 含 09-01 完整日盘)
CACHE_START_1M = '2012-01-01'          # 1min 指数缓存起点(Root warmup 富余)

CACHE = os.path.join(os.path.dirname(_HERE), 'cache')   # ★初稿: 缓存写到 初稿/cache
os.makedirs(CACHE, exist_ok=True)

# 让 puppy_core / factor_layer 的一切缓存读写落到本目录(module-global 级生效)
P.CACHE_DIR = CACHE

MIN_INDEX_1M_CSV = r'%USERPROFILE%\\Desktop\index_min_data_wp.csv'
MIN_15_CSV = r'%USERPROFILE%\\Desktop\15_min_data_wp.csv'
MIN_1M_CSV = r'%USERPROFILE%\\Desktop\min_data_wp.csv'
DAILY_CSV = r'<DATA_DIR>\daily.csv'
LIMIT_CSV = r'<DATA_DIR>\limit.csv'        # 每日涨跌停价(up_limit/down_limit)

MIN_CONTRACT_OI = P.C.MIN_CONTRACT_OI          # 10000
MIN_VARIETY_OI = P.C.MIN_VARIETY_OI            # 20000
MIN_TTM_DAYS = 42                              # 最小剩余到期日历天数
OI_WINDOW = 5                                  # OI 滚动均窗口(日)
BUF_DAYS = 12                                  # 1min 合约抽取窗口缓冲(日前/后)
GAP_DAYS = 10                                  # 合约使用日切块阈值(日)

# ---- ★初稿数据修复: 按品种真实交易时段过滤(剔除数据源"非交易时段"的脏 bar) ----
# 背景: 数据源在少数交易日给出 a/b/i/jm/m/y/j/p/bu/rb/hc 等**非凌晨盘**品种的 00:00-02:30
#       bar(实测指数层 79~312 天、合约层亦有), 会额外产生 01:00 触发点并可真实成交 → 污染回测。
#       注: ad 数据中凌晨 bar 仅 00:00-01:00(与加长夜盘一致) → 已在 variety_book 改归"加长夜盘"。
# TS_SESSION_FILTER=0 → 关闭(= 与"含脏数据"的定稿同源口径); 默认 1 = 只保留各品种名义真实时段。
SESSION_FILTER = os.environ.get('TS_SESSION_FILTER', '1') == '1'

_SESS = {}


def _sess_ranges():
    """各品种"名义真实交易时段"窗口(分钟-of-day 半开区间), 按 variety_book 四类构造。

    Returns: dict{std_variety(str): [(lo, hi), ...]}
    口径: 仅日盘 09:00-15:00; 普通夜盘 +21:00-23:00; 加长夜盘 +21:00-01:00;
          超长夜盘 +21:00-02:30 (夜盘跨零点 = [(1260,1440),(0,end)])
    边界: 未归类品种 → 仅日盘(保守); 结果缓存于模块级 _SESS
    """
    if _SESS:
        return _SESS
    day = [(540, 901)]                                    # 09:00-15:00
    n_std = [(540, 901), (1260, 1381)]                    # +21:00-23:00
    n_long = [(540, 901), (1260, 1440), (0, 61)]          # +21:00-01:00
    n_max = [(540, 901), (1260, 1440), (0, 151)]          # +21:00-02:30
    m = {}
    for lst, rng in ((short_variety_list, day), (middle_variety_list, n_std),
                     (long_variety_list, n_long), (longest_variety_list, n_max)):
        for v in lst:
            m[P._std_variety(v)] = rng
    # 注: ad 已按实测(凌晨 bar 仅 00:00-01:00)在 variety_book 中改归"加长夜盘"(long_variety_list) →
    #     此处无需特殊处理; 各品种时段由 variety_book 单一来源决定。
    _SESS.update(m)
    return _SESS


def _mod_mask(idx, ranges):
    """在时间索引上按"允许时段(分钟-of-day 半开区间)"生成 bool 掩码。Args: idx, ranges"""
    didx = pd.DatetimeIndex(idx)
    mod = didx.hour.values * 60 + didx.minute.values
    a = np.zeros(len(mod), dtype=bool)
    for lo, hi in ranges:
        a |= (mod >= lo) & (mod < hi)
    return a


def _filter_index_panels(panels):
    """把 1min 指数面板中"非该品种真实时段"的脏 bar 置 NaN(逐品种时段掩码)。

    Args: panels(dict{'open','high','low','close','oi'} → DataFrame, columns=ALL_POOL)
    Returns: dict(同构, 非交易时段值置 NaN) —— SESSION_FILTER 关闭时原样返回
    边界: 品种未归类 → 仅日盘; 列缺失/空 → 原样
    """
    if not SESSION_FILTER:
        return panels
    s = _sess_ranges()
    idx = panels['close'].index
    for k in list(panels):
        df = panels[k]
        keep = np.column_stack([_mod_mask(idx, s.get(v, [(540, 901)])) for v in df.columns])
        panels[k] = df.where(keep)
    return panels


def _filter_con1m(con):
    """把 1min 合约 bar 中"非该品种真实时段"的脏 bar 剔除(按 symbol 前缀映射品种)。

    Args: con(dict{symbol(lower4): DataFrame(index=datetime)})
    Returns: dict(同构, 仅保留真实时段行) —— SESSION_FILTER 关闭时原样返回
    边界: 前缀无法映射 → 仅日盘; symbol 无字母 → 仅日盘
    """
    if not SESSION_FILTER:
        return con
    s = _sess_ranges()
    low2std = {v.lower(): v for v in ALL_POOL}
    out = {}
    for sym, df in con.items():
        p = ''.join(ch for ch in str(sym) if ch.isalpha()).lower()
        rng = s.get(low2std.get(p, p), [(540, 901)])
        out[sym] = df[_mod_mask(df.index, rng)]
    return out



# ============================================================
# 通用工具
# ============================================================
def day_mask(index):
    """日盘时段掩码(09:00 <= t <= 15:00)。

    Args: index(DatetimeIndex/array-like)
    Returns: np.ndarray(bool, 同长)
    算法: 时×60+分 落在 [540, 900]
    边界: 15:00 整包含在内(日盘收盘 bar)
    """
    idx = pd.DatetimeIndex(index)
    mins = idx.hour.values * 60 + idx.minute.values
    return (mins >= DAY_SESSION[0][0] * 60 + DAY_SESSION[0][1]) & \
           (mins <= DAY_SESSION[1][0] * 60 + DAY_SESSION[1][1])


def norm_symbol(symbols, years=None):
    """合约代码归一为小写4位码(daily/15min/1min 三套格式统一)。

    Args: symbols(array-like), years(array-like int 或 None; 3位循环码消歧必需)
    Returns: np.ndarray(object) 归一后代码
    算法: 复用框架 data_layer.norm_zce_symbol(大写4位→lower; 大写3位→prefix.lower+
          (year%100)+月; 小写原样), 使 ZCE 的三套历史格式可 join
    边界: years 缺失时 3 位码保持原样(调用方保证传入)
    """
    return np.asarray(P.norm_zce_symbol(np.asarray(symbols, dtype=object), years=years))


def _cache_path(name):
    """本目录缓存文件路径。Args: name; Returns: str"""
    return os.path.join(CACHE, name)


def _dump(obj, name):
    """写本目录缓存。Args: obj, name; Returns: 无"""
    with open(_cache_path(name), 'wb') as f:
        pickle.dump(obj, f, protocol=4)
    print(f'[day-cache] {name} ({os.path.getsize(_cache_path(name))/1e6:.0f}MB)', flush=True)


def _load(name):
    """读本目录缓存。Args: name; Returns: obj 或 None"""
    p = _cache_path(name)
    if os.path.exists(p):
        with open(p, 'rb') as f:
            return pickle.load(f)
    return None


# ============================================================
# 1) 1min 指数面板(全时段: 含夜盘/凌晨盘, 仅 ALL_POOL)
# ============================================================
def build_index_1m(force=False):
    """流式构建全品种池的 1min 指数面板缓存(**全时段**, 含夜盘与凌晨盘)。

    Args: force(强制重建)
    Returns: dict{'open','high','low','close','oi'}(DataFrame, index=DatetimeIndex,
             columns=ALL_POOL 标准码, float32) 并落盘 cache/index_1m.pkl
    算法:
        1. 分块读 usecols(datetime,variety,open,high,low,close,open_interest);
           先按 datetime 字符串范围与 variety(大小写不敏感∈ALL_POOL)廉价过滤(免全量解析)
        2. 解析 datetime(**保留全部交易时段: 夜盘/凌晨盘一并保留** —— 纯时序版按品种
           自身交易时段覆盖网格, 不做跨品种时间对齐)
        3. variety 归一(jesse adjust_variety_column_vectorized → 标准大小写)
        4. ★逐块就地 pivot 成 5 张宽表(float32)后累积宽表, 长表仅在块内存在
           —— 77 池长表达数千万行, 先 concat 再 pivot 会把峰值内存推到 GB 级
        5. 宽表沿时间轴 concat + 按索引去重(块边界可能切开同一分钟) → 以 close 轴对齐 float32
    边界: 空块跳过; 品种缺失自动落选; 已有缓存且非 force → 直接复用
    """
    out = _cache_path('index_1m.pkl')
    if os.path.exists(out) and not force:
        print('[index-1m] 命中缓存', flush=True)
        return _load('index_1m.pkl')['panels']
    t0 = time.time()
    keep = {str(v).lower() for v in ALL_POOL}
    lo, hi = f'{CACHE_START_1M} 00:00:00', '2026-09-02 23:59:59'
    fields = [('open', 'open'), ('high', 'high'), ('low', 'low'),
              ('close', 'close'), ('open_interest', 'oi')]
    acc = {k: [] for _, k in fields}
    n_read, n_keep = 0, 0
    usecols = ['datetime', 'variety', 'open', 'high', 'low', 'close', 'open_interest']
    for ch in pd.read_csv(MIN_INDEX_1M_CSV, chunksize=3_000_000, usecols=usecols,
                          dtype={'variety': str}):
        n_read += len(ch)
        ch = ch[(ch['datetime'] >= lo) & (ch['datetime'] <= hi)]
        if ch.empty:
            continue
        ch = ch[ch['variety'].str.lower().isin(keep)]
        if ch.empty:
            continue
        ch['datetime'] = pd.to_datetime(ch['datetime'])      # 全时段(不施加日盘掩码)
        ch = P.adjust_variety_column_vectorized(ch)
        ch = ch.drop_duplicates(['variety', 'datetime'])
        n_keep += len(ch)
        for src, key in fields:
            piv = ch.dropna(subset=[src]).pivot_table(
                index='datetime', columns='variety', values=src,
                aggfunc='first').astype(np.float32)
            acc[key].append(piv)
        if n_read % 40_000_000 < 3_000_000:
            print(f'  [index-1m] 已读 {n_read/1e6:.0f}M 行 / 保留 {n_keep/1e6:.1f}M '
                  f'({time.time()-t0:.0f}s)', flush=True)
        del ch
    if not acc['close']:
        raise RuntimeError(f'1min 指数过滤后为空: {MIN_INDEX_1M_CSV}')
    panels = {}
    for _, key in fields:
        df = pd.concat(acc[key]).sort_index()
        df = df[~df.index.duplicated(keep='first')]
        panels[key] = df
    uidx = panels['close'].index
    for k in list(panels):
        panels[k] = panels[k].reindex(uidx)
    panels = {k: v[[c for c in v.columns if c in ALL_POOL]] for k, v in panels.items()}
    meta = {'start': str(panels['close'].index[0]), 'end': str(panels['close'].index[-1]),
            'n_datetimes': int(len(uidx)), 'varieties': list(panels['close'].columns),
            'pool': ALL_POOL, 'session': 'day-only (common session)',
            'built': time.strftime('%Y-%m-%d %H:%M:%S')}
    _dump({'panels': panels, 'meta': meta}, 'index_1m.pkl')
    print(f'[index-1m] {len(uidx)} 时间戳 × {panels["close"].shape[1]} 品种 | '
          f'{meta["start"]}~{meta["end"]} | 耗时 {time.time()-t0:.0f}s', flush=True)
    return panels


def load_index_1m(start=CACHE_START_1M, end=END):
    """加载 1min 指数面板缓存(缺失→现场构建; 全时段, 含夜盘/凌晨盘)。

    Args: start/end(时间窗, 含端点)
    Returns: dict{'open','high','low','close','oi'}(DataFrame)
    算法: 读 cache/index_1m.pkl → 窗口切片
    边界: 缓存缺失 → build_index_1m
    """
    if not os.path.exists(_cache_path('index_1m.pkl')):
        build_index_1m()
    panels = _load('index_1m.pkl')['panels']
    idx = panels['close'].index
    m = (idx >= pd.Timestamp(start)) & (idx <= pd.Timestamp(end) + pd.Timedelta(hours=23,
                                                                              minutes=59,
                                                                              seconds=59))
    return _filter_index_panels({k: v.loc[m] for k, v in panels.items()})


# ============================================================
# 2) 合约层: 15min 合约日频聚合(OI/收盘) + 代码归一
# ============================================================
def build_con15(force=False):
    """由 15min 合约bar聚合约级日频 OI/收盘(仅 ALL_POOL, 免二次扫 53GB 1min 文件)。

    Args: force
    Returns: dict{'daily': [symbol,trade_date,variety,oi_close,close],
                  'con_bars': [symbol,datetime,close] (供 carry 因子), 'sym_variety': dict}
    算法:
        1. 分块读 15min 合约 CSV, 按 variety(小写)过滤
        2. 解析 datetime → 日盘掩码(09:00~15:00); adjust_symbol_variety_column_vectorized
           归一(ZCE 大写化+4位去首 → 3位循环码)
        3. norm_symbol(用 bar 年份消歧 3 位码) → 统一小写4位码; 块内去重(symbol,datetime)
        4. ★逐块先聚合到 (symbol, 交易日) 的末bar, 仅累积"日级"小表(全品种 77 池的
           15min 长表达数千万行, 若先 concat 长表会吃掉 GB 级内存 —— 见下"全品种版差异")
        5. 跨块合并(块边界可能重复同一 (symbol,交易日)): 保留更晚块的末bar
        6. daily=按(symbol,交易日)末bar OI/收盘; con_bars=同日末bar 收盘(仅供 carry,
           与原版"全部 15min 收盘"在 carry 口径下等价 —— carry_factor 只取
           分组 (symbol,trade_date) 的 .last())
    边界: 空块跳过; 缺 15min 数据的品种自动落选
    ★纯时序全品种版差异(与日盘版 day_data.build_con15 相比):
        (a) 逐块聚合成日级小表后再合并 → 峰值内存从 GB 级降到 MB 级(77 池必需);
        (b) con_bars 由"全部 15min bar"缩为"每 (symbol,交易日) 末 bar" —— 消费方
            factor_layer.carry_factor 只使用 groupby(symbol,trade_date)['close'].last(),
            两者结果逐值相同, 故该缩减不改动任何策略输出。
    """
    out = _cache_path('con15.pkl')
    if os.path.exists(out) and not force:
        print('[con15] 命中缓存', flush=True)
        return _load('con15.pkl')
    t0 = time.time()
    keep = {str(v).lower() for v in ALL_POOL}
    parts, n_read = [], 0
    usecols = ['symbol', 'variety', 'exchange', 'datetime', 'close', 'open_interest']
    for ch in pd.read_csv(MIN_15_CSV, chunksize=3_000_000, usecols=usecols,
                          dtype={'symbol': str, 'variety': str, 'exchange': str}):
        n_read += len(ch)
        ch = ch[ch['variety'].str.lower().isin(keep)]
        if ch.empty:
            continue
        ch['datetime'] = pd.to_datetime(ch['datetime'])
        ch = ch[day_mask(ch['datetime'])]
        if ch.empty:
            continue
        ch = P.adjust_symbol_variety_column_vectorized(ch)
        ch['variety'] = ch['variety'].map(P._std_variety)
        ch['symbol'] = norm_symbol(ch['symbol'].values, years=ch['datetime'].dt.year.values)
        ch['trade_date'] = ch['datetime'].dt.normalize()
        ch = ch.drop_duplicates(['symbol', 'datetime'])
        agg = ch.groupby(['symbol', 'trade_date'], sort=False).agg(
            oi_close=('open_interest', 'last'), close=('close', 'last'),
            datetime=('datetime', 'last'), variety=('variety', 'last')).reset_index()
        parts.append(agg)
        if n_read % 20_000_000 < 3_000_000:
            print(f'  [con15] 已读 {n_read/1e6:.0f}M 行 ({time.time()-t0:.0f}s)', flush=True)
        del ch, agg
    if not parts:
        raise RuntimeError(f'15min 合约过滤后为空: {MIN_15_CSV}')
    df = pd.concat(parts, ignore_index=True)
    # 块边界可能把同一 (symbol, 交易日) 拆到两块 → 保留更晚块的末bar(parts 按文件时间序)
    df = df.drop_duplicates(['symbol', 'trade_date'], keep='last').reset_index(drop=True)
    sv = df.drop_duplicates('symbol').set_index('symbol')['variety'].to_dict()
    daily = df[['symbol', 'trade_date', 'variety', 'oi_close', 'close']].reset_index(
        drop=True)
    con_bars = df[['symbol', 'datetime', 'close']].reset_index(drop=True)
    pack = {'daily': daily, 'con_bars': con_bars, 'sym_variety': sv}
    _dump(pack, 'con15.pkl')
    print(f'[con15] 合约 {len(sv):,} 个 | 日频 {len(daily):,} 行 | '
          f'日级 con_bars {len(con_bars):,} 行 | 耗时 {time.time()-t0:.0f}s', flush=True)
    return pack


# ============================================================
# 3) 合约到期(ttm) 来自 daily.csv
# ============================================================
def build_ttm(force=False):
    """从日频 daily.csv 提取 ALL_POOL 合约的到期天数(供流动性/到期硬筛选)。

    Args: force
    Returns: DataFrame[symbol, trade_date, time_to_maturity]
    算法: 分块读 daily.csv → variety 过滤 → 代码归一小写4位 → 取 symbol/trade_date/ttm
    边界: 缺 ttm 的合约由调用方按 NaN 保留(仅受流动性约束)
    """
    out = _cache_path('ttm_day.pkl')
    if os.path.exists(out) and not force:
        print('[ttm] 命中缓存', flush=True)
        return _load('ttm_day.pkl')
    keep = {str(v).lower() for v in ALL_POOL}
    parts = []
    usecols = ['trade_date', 'variety', 'symbol', 'exchange', 'time_to_maturity']
    for ch in pd.read_csv(DAILY_CSV, chunksize=3_000_000, usecols=usecols,
                          dtype={'variety': str, 'symbol': str, 'exchange': str}):
        ch = ch[ch['variety'].str.lower().isin(keep)]
        if ch.empty:
            continue
        parts.append(ch)
    df = pd.concat(parts, ignore_index=True)
    df['td'] = pd.to_datetime(df['trade_date'].astype(str), format='%Y%m%d')
    df = P.adjust_symbol_variety_column_vectorized(df)
    df['symbol'] = norm_symbol(df['symbol'].values, years=df['td'].dt.year.values)
    df = df.drop_duplicates(['symbol', 'td'])
    res = df[['symbol', 'td', 'time_to_maturity']].rename(
        columns={'td': 'trade_date'}).reset_index(drop=True)
    _dump(res, 'ttm_day.pkl')
    print(f'[ttm] {len(res):,} 行 | {res["symbol"].nunique()} 合约', flush=True)
    return res


# ============================================================
# 3b) 涨跌停价(up_limit/down_limit) 来自 limit.csv
# ============================================================
def build_limits(force=False):
    """从日频 limit.csv 提取 ALL_POOL 合约的每日涨跌停价(供成交可交易判定)。

    Args: force(强制重建)
    Returns: DataFrame[symbol, trade_date, up_limit, down_limit]
             (symbol 已归一小写4位; trade_date 为 Timestamp)
    算法:
        1. 分块读 limit.csv 的 [trade_date, symbol, exchange, up_limit, down_limit];
           该文件**无 variety 列** → 由 symbol 前缀正则取品种、与 ALL_POOL 小写比对过滤;
        2. trade_date 解析为 Timestamp(该文件为 'YYYY-MM-DD' 形式);
        3. symbol 直接走 norm_symbol(= 框架 norm_zce_symbol: 大写4位→小写4位),
           **不做 adjust_symbol_variety**: limit.csv 在本池范围内实测全为 4 位码
           (0 个 3 位循环码), 直接归一即与本目录 build_con15/build_ttm 的小写4位键空间
           精确一致; 若出现 3 位码则用 trade_date.year 消歧(与 build_ttm 同法)并告警;
        4. 按 (symbol, trade_date) 去重后落盘 cache/limits_day.pkl。
    边界:
        - 空文件/无匹配品种 → 空表(调用方 fail-open, 不拦截任何成交);
        - 归一后与合约层的键匹配率另由 load_contract_layer 打印诊断(本项目铁律)。
    """
    out = _cache_path('limits_day.pkl')
    if os.path.exists(out) and not force:
        print('[limits] 命中缓存', flush=True)
        return _load('limits_day.pkl')
    keep = {str(v).lower() for v in ALL_POOL}
    parts = []
    usecols = ['trade_date', 'symbol', 'exchange', 'up_limit', 'down_limit']
    n3 = 0
    for ch in pd.read_csv(LIMIT_CSV, chunksize=3_000_000, usecols=usecols,
                          dtype={'symbol': str, 'exchange': str}):
        v = ch['symbol'].str.extract(r'^([A-Za-z]+)', expand=False).str.lower()
        ch = ch[v.isin(keep)]
        if ch.empty:
            continue
        n3 += int(ch['symbol'].astype(str).str.match(r'^[A-Za-z]+\d{3}$').sum())
        parts.append(ch[['trade_date', 'symbol', 'up_limit', 'down_limit']])
    if not parts:
        print(f'[limits] limit.csv 无 ALL_POOL 匹配行 → 空表(fail-open): {LIMIT_CSV}',
              flush=True)
        res = pd.DataFrame(columns=['symbol', 'trade_date', 'up_limit', 'down_limit'])
        _dump(res, 'limits_day.pkl')
        return res
    df = pd.concat(parts, ignore_index=True)
    df['td'] = pd.to_datetime(df['trade_date'].astype(str), errors='coerce')
    df = df[df['td'].notna()]
    if n3:
        print(f'[limits] 告警: limit.csv 出现 {n3} 行大写3位循环码(需年份消歧, '
              f'跨年周次可能错位)', flush=True)
    df['symbol'] = norm_symbol(df['symbol'].values, years=df['td'].dt.year.values)
    df = df.drop_duplicates(['symbol', 'td'])
    res = df[['symbol', 'td', 'up_limit', 'down_limit']].rename(
        columns={'td': 'trade_date'}).reset_index(drop=True)
    _dump(res, 'limits_day.pkl')
    print(f'[limits] {len(res):,} 行 | {res["symbol"].nunique()} 合约 | '
          f'{res["trade_date"].min().date()}~{res["trade_date"].max().date()}', flush=True)
    return res


# ============================================================
# 3b2) 逐合约保证金率(limit.csv 的 m_ratio; 供"占用保证金"诊断)
# ============================================================
def build_margin_rate(force=False, symbols=None):
    """从 limit.csv 建两张保证金率表: 逐合约**精确**表 + 品种级日中位数表(回退用)。

    Args: force(强制重建); symbols(可交易合约集合, None=不过滤)
    Returns: dict{'con': 逐合约精确表(index=交易日, cols=合约小写4位, **不 ffill**),
                  'var': 品种级日中位数表(index=交易日, cols=品种, 已 ffill)}
    算法: 分块读 limit.csv 的 [trade_date, symbol, m_ratio] → 过滤 ALL_POOL →
          归一 symbol(小写4位) → m_ratio/100;
          con = 透视(逐合约, 不 ffill —— 缺记录者为 NaN);
          var = 按(交易日, 品种)取中位数 → 透视 → ffill
    用途: 逐合约精确值缺失(如 ZCE 3 位码归一错位导致 (合约,交易日) 对不上)时回退品种级。
    边界: m_ratio 为交易所最低保证金率(不含期货公司加收)
    """
    con_out = _cache_path('margin_rate.pkl')
    var_out = _cache_path('margin_rate_var.pkl')
    if os.path.exists(con_out) and os.path.exists(var_out) and not force:
        print('[margin] 命中缓存', flush=True)
        return {'con': _load('margin_rate.pkl'), 'var': _load('margin_rate_var.pkl')}
    keep = {str(v).lower() for v in ALL_POOL}
    parts = []
    for ch in pd.read_csv(LIMIT_CSV, chunksize=3_000_000,
                          usecols=['trade_date', 'symbol', 'm_ratio'],
                          dtype={'symbol': str}):
        v = ch['symbol'].str.extract(r'^([A-Za-z]+)', expand=False).str.lower()
        ch = ch[v.isin(keep)]
        if not ch.empty:
            parts.append(ch[['trade_date', 'symbol', 'm_ratio']])
    if not parts:
        empty = pd.DataFrame()
        _dump(empty, 'margin_rate.pkl')
        _dump(empty, 'margin_rate_var.pkl')
        return {'con': empty, 'var': empty}
    df = pd.concat(parts, ignore_index=True)
    df['td'] = pd.to_datetime(df['trade_date'].astype(str), errors='coerce')
    df = df[df['td'].notna()]
    df['symbol'] = norm_symbol(df['symbol'].values, years=df['td'].dt.year.values)
    df['rate'] = pd.to_numeric(df['m_ratio'], errors='coerce') / 100.0
    df = df.drop_duplicates(['symbol', 'td'])
    # 逐合约精确表(不 ffill: 缺记录 → NaN, 由调用方回退品种级)
    con = df.pivot_table(index='td', columns='symbol', values='rate',
                         aggfunc='last').sort_index()
    if symbols is not None:
        con = con[[c for c in con.columns if c in set(symbols)]]
    _dump(con, 'margin_rate.pkl')
    # 品种级每日中位数(回退表)
    pre = df['symbol'].str.extract(r'^([A-Za-z]+)', expand=False).str.lower()
    df['variety'] = pre.map(lambda x: P._std_variety(str(x)) if isinstance(x, str) else None)
    var = df.groupby(['td', 'variety'])['rate'].median().unstack('variety').sort_index().ffill()
    var = var.reindex(columns=sorted(set(ALL_POOL)))
    _dump(var, 'margin_rate_var.pkl')
    print(f'[margin] 逐合约表 {con.shape} | 品种级表 {var.shape}', flush=True)
    return {'con': con, 'var': var}


# ============================================================
# 3c) Y02 流动性掩码(研报口径: 品种全合约总成交额&总持仓额连续40日>1亿元)
# ============================================================
LIQ_FUND_MIN = 1e8                     # 1 亿元
LIQ_FUND_DAYS = 40                     # 连续 40 个交易日


def build_liquidity_mask(force=False):
    """Y02 研报流动性掩码: 品种「全合约总成交额」与「全合约总持仓额」均连续 40 日 > 1 亿元。

    Args: force(强制重建)
    Returns: DataFrame(bool)(index=交易日, columns=ALL_POOL); 落盘 cache/liquidity_mask.pkl
    算法:
        1. 分块读 daily.csv 的 [trade_date, variety, symbol, exchange, close, amount,
           oi_close, per_unit]; 剔合成行(symbol 含 '_')/非法交易所; variety 小写后经
           P._std_variety 归一到标准大小写; 仅留 ALL_POOL 内品种
        2. 逐合约数值化(错误→NaN) → 剔除 close<=0;
           合约成交额(元) = amount(万元) × 1e4; 合约持仓额(元) = oi_close × close × per_unit
        3. 按 (交易日, 品种) 求和 → 成交额/持仓额两张日频宽表 → 并集时间轴 ffill
        4. 各自 rolling(40, min_periods=40).min() >= 1e8 → 两者同时满足即为 True
    边界:
        - 历史不足 40 个交易日 → False(不做前向填充猜测)
        - 品种在 daily.csv 无数据 → 该列全 False(自然落选, 不报错)
    注:
        - 掩码为**当日收盘 as-of** 口径(与 Y02 原实现一致); 策略侧使用时再 shift(1)
          (trend_xsec_all.build_liq_2h)以严格因果: 任一 2h 边界只暴露前一日已完成信息。
        - amount 单位按 Y02 口径视为万元(×1e4 → 元)。
    """
    out = _cache_path('liquidity_mask.pkl')
    if os.path.exists(out) and not force:
        print('[liq] 命中缓存', flush=True)
        return _load('liquidity_mask.pkl')
    keep = {str(v).lower() for v in ALL_POOL}
    real_ex = {'SHF', 'DCE', 'ZCE', 'CFX', 'GFE', 'INE'}
    usecols = ['trade_date', 'variety', 'symbol', 'exchange', 'close', 'amount',
               'oi_close', 'per_unit']
    parts, n_read = [], 0
    t0 = time.time()
    for ch in pd.read_csv(DAILY_CSV, chunksize=3_000_000, usecols=usecols,
                          low_memory=False,
                          dtype={'variety': str, 'symbol': str, 'exchange': str}):
        n_read += len(ch)
        ch = ch[~ch['symbol'].str.contains('_', na=False)]
        ch = ch[ch['exchange'].astype(str).isin(real_ex)]
        ch = ch[ch['variety'].str.lower().isin(keep)]
        if ch.empty:
            continue
        parts.append(ch[['trade_date', 'variety', 'close', 'amount', 'oi_close',
                         'per_unit']])
        if n_read % 15_000_000 < 3_000_000:
            print(f'  [liq] 已读 {n_read/1e6:.0f}M 行 ({time.time()-t0:.0f}s)', flush=True)
    df = pd.concat(parts, ignore_index=True)
    df['trade_date'] = pd.to_datetime(df['trade_date'].astype(str), format='%Y%m%d')
    df['variety'] = df['variety'].map(lambda v: P._std_variety(str(v).lower()))
    for c in ['close', 'amount', 'oi_close', 'per_unit']:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df = df[df['close'] > 0]
    df['amt_yuan'] = df['amount'] * 1e4
    df['oi_yuan'] = df['oi_close'] * df['close'] * df['per_unit']
    g = df.groupby(['trade_date', 'variety']).agg(
        amt=('amt_yuan', 'sum'), oiv=('oi_yuan', 'sum')).reset_index()
    amt = g.pivot_table(index='trade_date', columns='variety', values='amt',
                        aggfunc='last').sort_index()
    oiv = g.pivot_table(index='trade_date', columns='variety', values='oiv',
                        aggfunc='last').sort_index()
    idx = amt.index.union(oiv.index)
    amt, oiv = amt.reindex(idx).ffill(), oiv.reindex(idx).ffill()
    m1 = amt.rolling(LIQ_FUND_DAYS, min_periods=LIQ_FUND_DAYS).min() >= LIQ_FUND_MIN
    m2 = oiv.rolling(LIQ_FUND_DAYS, min_periods=LIQ_FUND_DAYS).min() >= LIQ_FUND_MIN
    res = (m1 & m2).reindex(columns=ALL_POOL).fillna(False).astype(bool)
    res.index.name = 'trade_date'
    _dump(res, 'liquidity_mask.pkl')
    last_ok = int(res.iloc[-1].sum()) if len(res) else 0
    print(f'[liq] {res.shape} | 通过品种数 末日={last_ok} | '
          f'全期日均={float(res.sum(axis=1).mean()):.1f} | '
          f'{res.index.min().date()}~{res.index.max().date()}', flush=True)
    return res


# ============================================================
# 4) 主力/次主力映射(因果 shift1)
# ============================================================
def build_maps(force=False):
    """构建 ALL_POOL 的每日主力/次主力合约映射(流动性+到期筛选后按5日均OI排名, 因果)。

    Args: force
    Returns: (main, second) DataFrame(index=交易日, columns=品种, value=合约代码)
    算法: 与 puppy_core.build_main_second_map 同口径(池换为 ALL_POOL, 数据源换为 con15):
          合约OI≥MIN_CONTRACT_OI → ttm(NaN保留)≥MIN_TTM_DAYS → 品种级OI合计≥MIN_VARIETY_OI
          → identify_main_contract(oi_ma5) → rank1/2 → 逐品种 shift(1) 因果化 → ffill
    边界: 候选不足→该(日,品种)缺失(ffill 沿用前值)
    """
    out = _cache_path('main2_day.pkl')
    if os.path.exists(out) and not force:
        print('[maps] 命中缓存', flush=True)
        d = _load('main2_day.pkl')
        return d['main'], d['second']
    c15, ttm = build_con15(), build_ttm()
    oid = c15['daily'][['symbol', 'trade_date', 'variety', 'oi_close']].copy()
    oid = oid.merge(ttm, on=['symbol', 'trade_date'], how='left')
    oid = oid[oid['oi_close'] >= MIN_CONTRACT_OI]
    oid = oid[oid['time_to_maturity'].isna() |
              (oid['time_to_maturity'] >= MIN_TTM_DAYS)]
    voi = oid.groupby(['trade_date', 'variety'])['oi_close'].transform('sum')
    oid = oid[voi >= MIN_VARIETY_OI]
    oid = P.identify_main_contract(oid, window=OI_WINDOW)
    main = oid[oid['oi_rank'] == 1].pivot_table(index='trade_date', columns='variety',
                                                values='symbol', aggfunc='first')
    second = oid[oid['oi_rank'] == 2].pivot_table(index='trade_date', columns='variety',
                                                  values='symbol', aggfunc='first')
    main = main.sort_index().shift(1).ffill()
    second = second.sort_index().shift(1).ffill()
    _dump({'main': main, 'second': second}, 'main2_day.pkl')
    print(f'[maps] main {main.shape} | second {second.shape}', flush=True)
    return main, second


# ============================================================
# 5) 1min 合约bar抽取(仅被使用的合约/时间窗)
# ============================================================
def _extract_1min(windows):
    """流式扫描 53GB 1min 合约文件, 按(归一合约码, 时间窗)抽取bar。

    Args: windows(dict{symbol(小写4位): [(start_ts, end_ts), ...]}, 含端点)
    Returns: dict{symbol: DataFrame(index=datetime, cols=[open,high,low,close,oi])}
    算法:
        1. 分块读 usecols(symbol,variety,datetime,open,high,low,close,open_interest)
        2. 先按 variety(小写∈池) 与 datetime 字符串全局范围廉价过滤(免全量解析,
           源文件按 datetime 升序, 2015 前的行被字符串比较挡掉)
        3. 解析 datetime(**保留全部交易时段**: 夜盘/凌晨盘的 1min 合约 bar 一并抽取,
           供各品种自身时段覆盖的 30min 合约网格使用) → norm_symbol(用 bar 年份消歧
           ZCE 3位循环码) → 小写4位码
        4. 按归一后 symbol 分组, 组内做窗口区间判断(仅保留命中行)
        5. 逐 symbol 合并去重排序
    边界: 首次数十分钟(读 53GB); 仅命中窗口的行被累积(内存可控)
    """
    syms = set(windows.keys())
    win_arr = {s: [(np.datetime64(a), np.datetime64(b)) for a, b in wl]
               for s, wl in windows.items()}
    gmin = min(a for w in windows.values() for a, _ in w)
    gmax = max(b for w in windows.values() for _, b in w)
    gmin_s = pd.Timestamp(gmin).strftime('%Y-%m-%d %H:%M:%S')
    gmax_s = pd.Timestamp(gmax).strftime('%Y-%m-%d %H:%M:%S')
    print(f'[con1m] 抽取 {len(syms)} 合约 / {sum(len(v) for v in windows.values())} 窗口 '
          f'({gmin_s} ~ {gmax_s}) ...', flush=True)
    t0 = time.time()
    keep = {str(v).lower() for v in ALL_POOL}
    acc, n_read = {}, 0
    usecols = ['symbol', 'variety', 'datetime', 'open', 'high', 'low', 'close',
               'open_interest']
    for ch in pd.read_csv(MIN_1M_CSV, chunksize=2_000_000, usecols=usecols,
                          dtype={'symbol': str, 'variety': str, 'datetime': str}):
        n_read += len(ch)
        ch = ch[ch['variety'].str.lower().isin(keep) &
                (ch['datetime'] >= gmin_s) & (ch['datetime'] <= gmax_s)]
        if not ch.empty:
            dt = pd.to_datetime(ch['datetime']).values      # 全时段(不施加日盘掩码)
            sn = norm_symbol(ch['symbol'].values,
                             years=pd.DatetimeIndex(dt).year.values)
            m = np.fromiter((x in syms for x in sn), dtype=bool, count=len(sn))
            if m.any():
                # ★纯时序全品种版: 只保留 5 个数值列再累积(不保留 symbol/variety/datetime 字符串列)
                #   —— 77 池命中行数达数千万, 多留 3 个 object 列会多占数 GB 内存;
                #   原版虽保留整行但最终只取这 5 列, 故此处选择等价。
                sub = ch.loc[m, ['open', 'high', 'low', 'close',
                                 'open_interest']].copy()
                sub['_d'] = dt[m]
                sub['_s'] = sn[m]
                for s, g in sub.groupby('_s', sort=False):
                    gd = g['_d'].values
                    mm = np.zeros(len(g), dtype=bool)
                    for a, b in win_arr[s]:
                        mm |= (gd >= a) & (gd <= b)
                    if mm.any():
                        acc.setdefault(s, []).append(g[mm])
        if n_read % 50_000_000 < 2_000_000:
            print(f'  [con1m] 已读 {n_read/1e6:.0f}M 行 ({time.time()-t0:.0f}s)', flush=True)
    bars = {}
    for s, lst in acc.items():
        df = pd.concat(lst, ignore_index=True).drop_duplicates(['_d'])
        df = df.set_index('_d').sort_index()
        df.index.name = 'datetime'
        bars[s] = df[['open', 'high', 'low', 'close', 'open_interest']]
    print(f'[con1m] 抽取完成: {len(bars)} 合约 | 耗时 {time.time()-t0:.0f}s', flush=True)
    return bars


def build_con1m(force=False):
    """构建被使用合约的 1min bar 缓存(相位错位合约网格的唯一数据源)。

    Args: force
    Returns: dict{symbol: DataFrame}; 落盘 cache/con1m_day.pkl
    算法: build_maps → P.build_contract_windows(buf_days=12, min_ts=回测起点-60日)
          → _extract_1min
    边界: 无窗口→空 dict
    """
    out = _cache_path('con1m_day.pkl')
    if os.path.exists(out) and not force:
        print('[con1m] 命中缓存', flush=True)
        return _load('con1m_day.pkl')
    main, second = build_maps()
    min_ts = pd.Timestamp(BACKTEST_START) - pd.Timedelta(days=60)
    windows = P.build_contract_windows(main, second, ALL_POOL, buf_days=BUF_DAYS,
                                       gap_days=GAP_DAYS, min_ts=min_ts)
    bars = _extract_1min(windows)
    _dump(bars, 'con1m_day.pkl')
    return bars


# ============================================================
# 6) 契约层总装(供策略主体一次加载)
# ============================================================
def load_contract_layer():
    """加载纯时序全品种版契约层(相位无关): 1min指数 + 1min合约 + 主/次主力映射 + 每日合约收盘 + 流动性掩码。

    Args: 无
    Returns: dict{cache(含ttm/con_bars/sym_variety/limits), con1m, main_map, second_map,
                  dclose, delist, limits, p1m, liq}
    算法: 各缓存缺失则现场构建; dclose=(symbol,交易日)→当日最后收盘;
          p1m=1min 指数面板(全时段, 含夜盘/凌晨盘);
          cache 供 P.contract_spec 与 factor_layer.carry;
          limits=P.build_limits_lookup(涨跌停 (合约,交易日) 查找表, 供成交判定; 空表→fail-open);
          liq=Y02 流动性掩码(日频 bool, index=交易日, columns=ALL_POOL)
    边界: 缓存缺失自动构建(首次约数十分钟: 读 53GB 1min 合约)
    """
    p1m = load_index_1m()
    c15 = build_con15()
    main, second = build_maps()
    con1m = _filter_con1m(build_con1m())
    daily = c15['daily']
    dclose = {(s, td): c for s, td, c in
              zip(daily['symbol'], daily['trade_date'], daily['close'])}
    cache = {'ttm': build_ttm(), 'con_bars': c15['con_bars'],
             'sym_variety': c15['sym_variety'], 'delist_map': {},
             'limits': build_limits()}
    limits = P.build_limits_lookup(
        cache, symbols=set(daily['symbol'].astype(str))
        | set(main.stack().dropna().astype(str))
        | set(second.stack().dropna().astype(str)))
    _msyms = (set(main.stack().dropna().astype(str))
              | set(second.stack().dropna().astype(str)))
    return {'cache': cache, 'con1m': con1m, 'main_map': main, 'second_map': second,
            'dclose': dclose, 'delist': {}, 'limits': limits, 'p1m': p1m,
            'liq': build_liquidity_mask(), 'mr': build_margin_rate(symbols=_msyms)}


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if cmd in ('all', 'build_index'):
        build_index_1m()
    if cmd in ('all', 'build_con15'):
        build_con15()
    if cmd in ('all', 'build_ttm'):
        build_ttm()
    if cmd in ('all', 'build_limits'):
        build_limits()
    if cmd in ('all', 'build_liq'):
        build_liquidity_mask()
    if cmd in ('all', 'build_maps'):
        build_maps()
    if cmd in ('all', 'build_con1m'):
        build_con1m()
    print('[all-data] 完成', flush=True)
