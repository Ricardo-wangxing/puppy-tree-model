# -*- coding: utf-8 -*-
"""数据层：交易日历/代码归一/主力判定/涨跌停检查/摘牌表/网格缓存(构建+加载)。

缓存口径（M0审计F7修复: 溯源清晰）:
  - legacy81: 只读复用定稿 aw_cache.pkl(81商品面板+48池合约bar含open; 构建脚本=全天候策略定稿/aw_cache.py)
  - u94    : 本研究构建 grid_cache_u89.pkl(89面板=81商品+8中金所占位; con_bars同legacy;
             附加delist_map)——网格腿与收盘腿统一"94宇宙"的网格侧实现

宇宙语义（config.GRID_RANK_UNIVERSE）:
  u94 = 全量面板89(中金所仅信号占位不交易); u81 = 剔除中金所列(复现历史81结果)
"""
import os
import sys
import time
import pickle
import json

import numpy as np
import pandas as pd

import config as C

# 项目根(variety_book/trade_calendar)
if C.PROJECT_ROOT not in sys.path:
    sys.path.insert(0, C.PROJECT_ROOT)
from variety_book import (short_variety_trade_units, middle_variety_trade_units,   # noqa: E402
                          long_variety_trade_units, longest_variety_trade_units,
                          equity_variety_trade_units, bond_variety_trade_units,
                          short_variety_tick_sizes, middle_variety_tick_sizes,
                          long_variety_tick_sizes, longest_variety_tick_sizes,
                          equity_variety_tick_sizes, bond_variety_tick_sizes)
from trade_calendar import trade_calendar                                          # noqa: E402


# ============================================================
# 合约规格（乘数/最小变动价位）
# ============================================================
def build_trade_units():
    """Args: 无; Returns: dict{品种: 每手单位};
    算法: 合并variety_book六类乘数表; 边界: 后表覆盖前表(无冲突, 已验证)"""
    units = {}
    for d in [short_variety_trade_units, middle_variety_trade_units,
              long_variety_trade_units, longest_variety_trade_units,
              equity_variety_trade_units, bond_variety_trade_units]:
        units.update(d)
    return units


def build_tick_sizes():
    """Args: 无; Returns: dict{品种: tick大小}; 算法/边界同build_trade_units"""
    sizes = {}
    for d in [short_variety_tick_sizes, middle_variety_tick_sizes,
              long_variety_tick_sizes, longest_variety_tick_sizes,
              equity_variety_tick_sizes, bond_variety_tick_sizes]:
        sizes.update(d)
    return sizes


TRADE_UNITS = build_trade_units()
TICK_SIZES = build_tick_sizes()
_STD_MAP = {k.lower(): k for k in TRADE_UNITS.keys()}


# ============================================================
# 交易日历与自然日→交易日映射（照抄定稿, 向量化）
# ============================================================
_CAL = pd.DataFrame(trade_calendar, columns=['date', 'slot1', 'slot2', 'slot3'])
_CAL['date'] = pd.to_datetime(_CAL['date'])
_CAL = _CAL.set_index('date').sort_index()
TRADING_DATES = pd.DatetimeIndex(_CAL.index[_CAL['slot2'] == 'Y']).sort_values()
_TD_ARR = TRADING_DATES.values


def map_trade_date(dt_index):
    """自然日→交易日映射（向量化; 夜盘21:00-24:00与凌晨0:00-2:30→次交易日）。

    Args: dt_index(DatetimeIndex/array-like, 15min时间戳)
    Returns: DatetimeIndex(同长, NaT=非交易时段)
    算法: 日盘9:00-15:15且当日开市→当日; 凌晨0:00-2:30且slot1='Y'→次交易日;
          夜盘21:00-24:00且slot3='Y'→次交易日; 其余NaT
    边界: 自然日非交易日时searchsorted取下一个交易日; 越界(数据末尾)→NaT
    """
    dt = pd.DatetimeIndex(dt_index)
    nat = dt.normalize()
    s1 = _CAL['slot1'].reindex(nat).fillna('N').values
    s2 = _CAL['slot2'].reindex(nat).fillna('N').values
    s3 = _CAL['slot3'].reindex(nat).fillna('N').values
    h, m = dt.hour.values, dt.minute.values
    out = np.full(len(dt), np.datetime64('NaT'), dtype='datetime64[ns]')
    n = nat.values
    c = (((h >= 9) & (h < 15)) | ((h == 15) & (m <= 15))) & (s2 == 'Y')
    out[c] = n[c]
    c = (((h >= 0) & (h < 2)) | ((h == 2) & (m <= 30))) & (s1 == 'Y')
    if c.any():
        pos = TRADING_DATES.searchsorted(nat[c], side='left')
        ok = pos < len(TRADING_DATES)
        out[c] = np.where(ok, _TD_ARR[np.minimum(pos, len(TRADING_DATES) - 1)],
                          np.datetime64('NaT'))
    c = ((h >= 21) & (h < 24)) & (s3 == 'Y')
    if c.any():
        pos = TRADING_DATES.searchsorted(nat[c], side='right')
        ok = pos < len(TRADING_DATES)
        out[c] = np.where(ok, _TD_ARR[np.minimum(pos, len(TRADING_DATES) - 1)],
                          np.datetime64('NaT'))
    return pd.DatetimeIndex(out)


# ============================================================
# 代码归一（照抄定稿）
# ============================================================
def adjust_symbol_variety_column_vectorized(df):
    """合约代码归一: 中金所/郑商所大写其余小写, 郑商所4位月码去首位。

    Args: df(含symbol/exchange列)
    Returns: df副本(symbol/variety列已归一)
    算法: 正则拆字母+数字; upper_exchanges→大写; ZCE四位数字码去首位
    边界: 无数字/字母的行→NaN拼接(原样保留的异常容忍)
    """
    result_df = df.copy()
    symbols = result_df['symbol'].astype(str)
    exchanges = result_df['exchange'].astype(str)
    upper_exchanges = ['CFX', 'CFFEX', 'ZCE', 'CZCE', 'Exchange.CZCE', 'Exchange.CFFEX']
    remove_first_digit_exchanges = ['ZCE', 'CZCE', 'Exchange.CZCE']
    code_parts = symbols.str.extract(r'([A-Za-z]+)', expand=False)
    digit_parts = symbols.str.extract(r'(\d+)', expand=False)
    upper_mask = exchanges.isin(upper_exchanges)
    code_parts = code_parts.where(upper_mask, code_parts.str.lower())
    code_parts = code_parts.mask(upper_mask, code_parts.str.upper())
    remove_mask = exchanges.isin(remove_first_digit_exchanges) & (digit_parts.str.len() == 4)
    digit_parts = digit_parts.where(~remove_mask, digit_parts.str[1:])
    result_df['symbol'] = code_parts + digit_parts
    result_df['variety'] = code_parts
    return result_df


def adjust_variety_column_vectorized(df):
    """品种码归一到variety_book标准(大小写)。

    Args: df(含variety列); Returns: df副本
    算法: 小写→std_map映射, 缺失保留原值
    边界: 未知品种原样保留(后续isin过滤自然排除)
    """
    result_df = df.copy()
    result_df['variety'] = (
        df['variety'].str.lower().map(_STD_MAP).fillna(df['variety']))
    return result_df


def identify_main_contract(df, window=5):
    """主力判定: OI的5日滚动均量排名(含当日, 收盘/边界决策同时点信息)。

    Args: df(含symbol/trade_date/variety/oi_close); Returns: df副本(+oi_ma/oi_rank)
    算法: groupby(symbol)滚动均值→groupby(trade_date,variety)降序rank(method='first')
    边界: oi_close NaN→oi_ma NaN→rank NaN(候选侧NaN<=2=False自然排除)
    """
    df = df.copy().sort_values(['symbol', 'trade_date'])
    df['oi_ma'] = df.groupby(['symbol'])['oi_close'].transform(
        lambda x: x.rolling(window, min_periods=1).mean())
    df['oi_rank'] = df.groupby(['trade_date', 'variety'])['oi_ma'].rank(
        ascending=False, method='first')
    return df


def norm_zce_symbol(syms, years=None):
    """合约symbol归一到小写4位码（ZCE/中金所大写码统一; 3位循环码年份消歧）。

    背景(2026-10-09发现): 三套历史格式并存——15min合约文件=大写3位循环码(FG405,
    年末位+月2位, 10年循环); limit.csv=大写4位(FG1303); daily.csv(08:33更新后)=小写4位
    (fg1303)。u94缓存建于00:46(旧daily大写3位, 内部自洽); 更新后的daily/limit与
    15min文件/旧缓存互不兼容, 须经本函数归一。

    Args:
        syms: symbol的array-like(object)
        years: 各行所属年份(array-like int, 3位码消歧必需; 4位码不需要)
    Returns: 归一后ndarray(object)
    算法:
        1. 大写4位码 ^[A-Z]+\\d{4}$ → 整体lower(如FG1303→fg1303, IC2406→ic2406)
        2. 大写3位码 ^[A-Z]+\\d{3}$ → prefix.lower() + f'{year%100:02d}{mm}'
           (FG405的bar在2014年→fg1405, 在2024年→fg2405——bar年份消歧)
    边界: years缺失时3位码保持原样并警告; 小写/其他格式原样返回(幂等)
    """
    s = pd.Series(np.asarray(syms, dtype=object)).astype(str)
    out = s.copy()
    up = s.str.match(r'^[A-Z]+\d+$').fillna(False)
    if not up.any():
        return out.values
    m4 = s.str.match(r'^[A-Z]+\d{4}$').fillna(False)
    out.loc[m4] = s[m4].str.lower()
    m3 = s.str.match(r'^[A-Z]+\d{3}$').fillna(False)
    if m3.any():
        if years is None:
            print(f'[norm_zce] 警告: {int(m3.sum())}个大写3位码无years参数, 保持原样',
                  flush=True)
        else:
            yr = pd.Series(np.asarray(years)).reset_index(drop=True).astype(int)
            if len(yr) != len(s):
                raise ValueError(f'norm_zce_symbol: years长度{len(yr)}≠symbols长度{len(s)}')
            yr.index = s.index
            sub = s[m3]
            yy = (yr[m3] % 100).map('{:02d}'.format)
            mm = sub.str[-2:]
            pre = sub.str[:-3].str.lower()
            out.loc[m3] = (pre + yy + mm).values
    return out.values


def can_trade(direction, price, up_limit, down_limit):
    """涨跌停可交易检查(任一板触价即禁, 不论方向——既定设计, M0审计通过项)。

    Args: direction(+1买/-1卖), price, up_limit/down_limit(可NaN)
    Returns: bool(True=可交易)
    算法: 双板都NaN→True; price>=up或price<=down→False
    边界: 单板NaN→只查另一板
    """
    if pd.isna(up_limit) and pd.isna(down_limit):
        return True
    if direction == 1:
        if not pd.isna(up_limit) and price >= up_limit:
            return False
        if not pd.isna(down_limit) and price <= down_limit:
            return False
    elif direction == -1:
        if not pd.isna(down_limit) and price <= down_limit:
            return False
        if not pd.isna(up_limit) and price >= up_limit:
            return False
    return True


# ============================================================
# 摘牌表（F1修复数据源; daily.csv的delist_date经验证准确: ag1906=2019-06-17）
# ============================================================
def build_delist_map():
    """扫描daily.csv构建{symbol: delist_date}并缓存。

    Args: 无; Returns: dict{symbol(str): pd.Timestamp}
    算法: 分块读合约行的delist_date(非空)→每symbol取最后非空值→pickle缓存
    边界: 无delist信息的合约不入表(守卫视为OK); 重复值取max
    """
    path = os.path.join(C.CACHE_DIR, 'delist_map.pkl')
    parts = []
    for ch in pd.read_csv(C.DAILY_CSV, chunksize=2_000_000,
                          usecols=['symbol', 'exchange', 'delist_date'],
                          dtype={'symbol': str, 'exchange': str}):
        ch = ch[~ch['exchange'].isin(['TERM', 'IDX'])]
        ch = ch[ch['delist_date'].notna()]
        if len(ch):
            parts.append(ch[['symbol', 'delist_date']])
    df = pd.concat(parts, ignore_index=True)
    df['delist_date'] = pd.to_datetime(df['delist_date'], format='%Y%m%d', errors='coerce')
    # ZCE symbol归一(2026-10-09: daily.csv更新后小写4位, 归一幂等且兼容历史大写格式)
    df['symbol'] = norm_zce_symbol(df['symbol'])
    m = df.dropna(subset=['delist_date']).groupby('symbol')['delist_date'].max()
    out = {s: ts for s, ts in m.items()}
    with open(path, 'wb') as f:
        pickle.dump(out, f, protocol=4)
    print(f'delist_map已构建: {len(out)}合约 → {path}', flush=True)
    return out


def load_delist_map():
    """加载摘牌表(带缓存)。

    Args: 无; Returns: dict{symbol: Timestamp}
    算法: 缓存存在→读pickle; 否则现场构建
    边界: 缓存损坏→重建
    """
    path = os.path.join(C.CACHE_DIR, 'delist_map.pkl')
    if os.path.exists(path):
        try:
            with open(path, 'rb') as f:
                return pickle.load(f)
        except Exception:
            pass
    return build_delist_map()


# ============================================================
# 网格缓存加载
# ============================================================
def load_grid_cache(universe=None):
    """加载网格缓存。

    Args: universe('u94'|'u81'; 默认config.GRID_RANK_UNIVERSE)
    Returns: cache dict{panel_close, panel_oi, panel_hi, panel_lo, con_bars,
                        limits, ttm, sym_variety, delist_map?}
    算法: u94→读GRID_CACHE_U94(须先build); u81→读legacy81(可附delist_map)
    边界: u94缓存缺失→提示构建命令后raise; pickle损坏→raise
    """
    universe = universe or C.GRID_RANK_UNIVERSE
    if universe == 'u81':
        path = C.LEGACY_AW_CACHE
        if not os.path.exists(path):
            raise FileNotFoundError(f'legacy81缓存不存在: {path}')
        with open(path, 'rb') as f:
            cache = pickle.load(f)
        if 'delist_map' not in cache:
            cache['delist_map'] = load_delist_map()
        return cache
    if universe == 'u94':
        if not os.path.exists(C.GRID_CACHE_U94):
            raise FileNotFoundError(
                f'u94缓存未构建: {C.GRID_CACHE_U94}\n'
                f'请先运行: python data_layer.py build_u94 (约15-25分钟)')
        with open(C.GRID_CACHE_U94, 'rb') as f:
            return pickle.load(f)
    if universe == 'top2':
        if not os.path.exists(C.GRID_CACHE_TOP2):
            raise FileNotFoundError(
                f'top2缓存未构建: {C.GRID_CACHE_TOP2}\n'
                f'请先运行: python data_layer.py build_top2 (约15-25分钟)')
        with open(C.GRID_CACHE_TOP2, 'rb') as f:
            return pickle.load(f)
    raise ValueError(f'未知universe: {universe}')


# ============================================================
# u94缓存构建（蓝本: 全天候策略定稿/aw_cache.py build(mode=u89), 附加delist_map）
# ============================================================
def build_grid_cache_u94():
    """构建89面板网格缓存(81商品+8中金所占位; 中金所仅信号不交易)。

    Args: 无(参数来自config)
    Returns: cache dict并保存pickle+meta.json
    算法:
        1. daily.csv: IDX94品种→u89允许集(含中金所); 合约日频(48池)→主力判定→
           子集合约(oi_rank≤4 ever)的限价/到期
        2. 15min指数面板(89品种): close/OI宽表
        3. 公共stamp: 仅由商品子集决定(中金所占位不约束网格边界)
        4. 15min合约bar: 指数hi/lo真实合成(全合约OI加权, Σ(bar价×oi)/Σoi) +
           子集合约bar(含open)
        5. 摘牌表并入; 统一时间轴(并集)后保存
    边界: 首次约15-25分钟(读15min大文件); 品种码经std_map归一(中金所大写修复);
          老代码(er/me/ro/tc/ws)无15min数据自动落选
    """
    t0 = time.time()
    os.makedirs(C.CACHE_DIR, exist_ok=True)
    cache_pkl = C.GRID_CACHE_U94
    meta_json = os.path.join(C.CACHE_DIR, 'meta_u94.json')

    # ---- 1) daily.csv: IDX宇宙 + 合约日频(48池) + 主力判定 ----
    print('读取 daily.csv ...', flush=True)
    daily_df = pd.read_csv(C.DAILY_CSV)
    for col in ['trade_date', 'list_date', 'delist_date']:
        if col in daily_df.columns:
            daily_df[col] = pd.to_datetime(daily_df[col], format='%Y%m%d', errors='coerce')
    idx_df = daily_df[(daily_df['exchange'] == 'IDX') &
                      daily_df['symbol'].str.contains('_oi_weighted', na=False)].copy()
    idx_df = adjust_variety_column_vectorized(idx_df)
    idx94 = sorted(idx_df['variety'].unique())
    allowed_lower = {v.lower() for v in idx94}              # 含中金所(占位)
    print(f'  IDX品种 {len(idx94)} → 候选 {len(allowed_lower)} (u94模式)', flush=True)

    print('读取 limit.csv ...', flush=True)
    limit_df = pd.read_csv(C.LIMIT_CSV)
    limit_df['trade_date'] = pd.to_datetime(limit_df['trade_date'], errors='coerce')
    limit_df = adjust_symbol_variety_column_vectorized(limit_df)
    limit_df = limit_df[['symbol', 'trade_date', 'up_limit', 'down_limit']].drop_duplicates(
        subset=['symbol', 'trade_date'])

    con = daily_df[~daily_df['exchange'].isin(['TERM', 'IDX'])].copy()
    con = adjust_symbol_variety_column_vectorized(con)
    con = pd.merge(con, limit_df, on=['trade_date', 'symbol'], how='left')
    con = con[con['variety'].isin(C.TRADE_UNIVERSE)]
    con = identify_main_contract(con)
    con.sort_values(['trade_date', 'variety', 'time_to_maturity'], inplace=True)
    con.reset_index(drop=True, inplace=True)
    sub = con[(con['oi_rank'] <= 4) & (con['trade_date'] >= pd.Timestamp(C.CACHE_START))]
    traded_symbols = sorted(sub['symbol'].unique())
    sym_variety = dict(zip(con['symbol'], con['variety']))
    print(f'  合约日频(48池): {len(con):,}行; 子集合约(rank<=4 ever) {len(traded_symbols)}个', flush=True)

    limits_sub = limit_df[limit_df['symbol'].isin(traded_symbols)].reset_index(drop=True)
    ttm_df = con[con['symbol'].isin(traded_symbols)][
        ['symbol', 'trade_date', 'time_to_maturity']].reset_index(drop=True)

    # ---- 2) 15min指数面板(89品种) ----
    print('读取15分钟指数面板 ...', flush=True)
    chunks = []
    for ch in pd.read_csv(C.MIN_INDEX_15_CSV, chunksize=2_000_000,
                          usecols=['datetime', 'variety', 'close', 'open_interest'],
                          dtype={'variety': str}):
        ch = ch[ch['datetime'] >= C.CACHE_START]
        if ch.empty:
            continue
        ch = ch[ch['variety'].str.lower().isin(allowed_lower)]
        if not ch.empty:
            chunks.append(ch)
    pdf = pd.concat(chunks, ignore_index=True)
    pdf = adjust_variety_column_vectorized(pdf)
    pdf['datetime'] = pd.to_datetime(pdf['datetime'])
    pdf = pdf.drop_duplicates(['variety', 'datetime'])
    universe = sorted(pdf['variety'].unique())
    universe_lower = {v.lower() for v in universe}
    commodity = [v for v in universe if v.lower() not in C.CFFEX_EXCLUDED]
    cffex = [v for v in universe if v.lower() in C.CFFEX_EXCLUDED]
    print(f'  面板品种: {len(universe)} = 商品{len(commodity)} + 中金所{len(cffex)} | '
          f'落选老代码: {sorted(allowed_lower - universe_lower)}', flush=True)

    panel_close = pdf.dropna(subset=['close']).pivot_table(
        index='datetime', columns='variety', values='close',
        aggfunc='first').astype(np.float32).sort_index()
    panel_oi = pdf.dropna(subset=['open_interest']).pivot_table(
        index='datetime', columns='variety', values='open_interest',
        aggfunc='first').astype(np.float32).sort_index()
    print(f'  指数面板: {panel_close.shape[0]:,} datetimes × {panel_close.shape[1]}品种 '
          f'({time.time()-t0:.0f}s)', flush=True)

    # 公共stamp: 仅由商品子集决定
    inw = pdf[(pdf['datetime'] >= pd.Timestamp(C.START_DATE)) &
              (pdf['variety'].isin(commodity))]
    tod = (inw['datetime'].dt.hour * 100 + inw['datetime'].dt.minute).astype(int)
    var_tods = inw.assign(tod=tod.values, v=inw['variety'].values).groupby('v')['tod'].apply(set)
    common = set.intersection(*var_tods.values) if len(var_tods) else set()
    common_tods = [f'{t//100:02d}:{t%100:02d}' for t in sorted(common)]
    print(f'  公共stamp(商品{len(var_tods)}品种均交易): {len(common_tods)}个 {common_tods}', flush=True)

    # ---- 3) 15min合约bar: 合成hi/lo + 子集合约bar ----
    print('读取15分钟合约数据(首次约10-20分钟) ...', flush=True)
    agg_chunks, con_chunks = [], []
    n_read = 0
    for ch in pd.read_csv(C.MIN_15_CSV, chunksize=2_000_000,
                          usecols=['symbol', 'variety', 'exchange', 'datetime',
                                   'open', 'high', 'low', 'close', 'open_interest'],
                          dtype={'symbol': str, 'variety': str, 'exchange': str}):
        n_read += len(ch)
        ch = ch[ch['datetime'] >= C.CACHE_START]
        if ch.empty:
            continue
        ch = ch[ch['variety'].str.lower().isin(universe_lower)]
        if ch.empty:
            continue
        ch = adjust_symbol_variety_column_vectorized(ch)
        # 品种码归一到variety_book标准(修复中金所合约代码被转大写, 使合成列与面板列一致)
        ch['variety'] = ch['variety'].str.lower().map(_STD_MAP).fillna(ch['variety'])
        try:
            ch['datetime'] = pd.to_datetime(ch['datetime'], format='%Y-%m-%d %H:%M:%S')
        except ValueError:
            ch['datetime'] = pd.to_datetime(ch['datetime'])
        ch = ch.drop_duplicates(['symbol', 'datetime'])
        if ch.empty:
            continue
        tmp = ch[['datetime', 'variety', 'high', 'low', 'close',
                  'open_interest']].dropna(subset=['open_interest'])
        tmp = tmp[tmp['open_interest'] > 0]
        if not tmp.empty:
            tmp = tmp.assign(h_oi=tmp['high'] * tmp['open_interest'],
                             l_oi=tmp['low'] * tmp['open_interest'],
                             c_oi=tmp['close'] * tmp['open_interest'])
            agg_chunks.append(tmp.groupby(['datetime', 'variety'])
                              [['h_oi', 'l_oi', 'c_oi', 'open_interest']].sum().reset_index())
        cs = ch[ch['symbol'].isin(traded_symbols)]
        if not cs.empty:
            con_chunks.append(cs[['symbol', 'datetime', 'open', 'high', 'low',
                                  'close', 'open_interest']])
        if n_read % 20_000_000 < 2_000_000:
            print(f'    已读 {n_read/1e6:.0f}M 行 ({time.time()-t0:.0f}s)', flush=True)

    con_bars = pd.concat(con_chunks, ignore_index=True)
    con_bars = con_bars.drop_duplicates(['symbol', 'datetime']).sort_values('datetime')
    con_bars = con_bars.reset_index(drop=True)
    for c in ['open', 'high', 'low', 'close', 'open_interest']:
        con_bars[c] = con_bars[c].astype(np.float32)
    print(f'  子集合约bar: {len(con_bars):,}行, {con_bars["symbol"].nunique()}合约 '
          f'({time.time()-t0:.0f}s)', flush=True)

    agg = pd.concat(agg_chunks, ignore_index=True)
    agg = agg.groupby(['datetime', 'variety'])[
        ['h_oi', 'l_oi', 'c_oi', 'open_interest']].sum().reset_index()
    agg['hi'] = (agg['h_oi'] / agg['open_interest']).astype(np.float32)
    agg['lo'] = (agg['l_oi'] / agg['open_interest']).astype(np.float32)
    agg['sc'] = (agg['c_oi'] / agg['open_interest']).astype(np.float32)

    # 一致性校验: 合成bar close vs 官方面板close
    sc_p = agg.pivot_table(index='datetime', columns='variety', values='sc', aggfunc='first')
    common_cols = [c for c in sc_p.columns if c in panel_close.columns]
    sc_p = sc_p[common_cols].reindex(panel_close.index)[common_cols]
    diff = ((sc_p - panel_close[common_cols]).abs() / panel_close[common_cols])
    rel = diff.values[np.isfinite(diff.values)]
    if len(rel):
        print(f'  合成校验: 合成close vs 面板close 中位相对偏差 {np.median(rel):.5f} '
              f'(P95 {np.quantile(rel, 0.95):.5f}, n={len(rel):,})', flush=True)

    hi_p = agg.pivot_table(index='datetime', columns='variety', values='hi',
                           aggfunc='first').astype(np.float32).sort_index()
    lo_p = agg.pivot_table(index='datetime', columns='variety', values='lo',
                           aggfunc='first').astype(np.float32).sort_index()
    uidx = panel_close.index.union(hi_p.index).union(lo_p.index).union(
        panel_oi.index).sort_values()
    hi_p = hi_p.reindex(uidx)
    lo_p = lo_p.reindex(uidx)
    panel_close = panel_close.reindex(uidx)
    panel_oi = panel_oi.reindex(uidx)
    print(f'  合成指数bar高/低: {len(hi_p):,} datetimes ({time.time()-t0:.0f}s)', flush=True)

    # ---- 4) 摘牌表 + 保存 ----
    delist_map = load_delist_map()
    meta = {'mode': 'u94', 'universe': universe, 'commodity_universe': commodity,
            'cffex_universe': cffex, 'common_tods': common_tods,
            'n_traded_symbols': len(traded_symbols),
            'panel_start': str(panel_close.index[0]), 'panel_end': str(panel_close.index[-1]),
            'built': time.strftime('%Y-%m-%d %H:%M:%S'),
            'script': 'data_layer.py build_grid_cache_u94'}
    with open(meta_json, 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    data = {'panel_close': panel_close, 'panel_oi': panel_oi,
            'panel_hi': hi_p, 'panel_lo': lo_p, 'con_bars': con_bars,
            'limits': limits_sub, 'ttm': ttm_df, 'sym_variety': sym_variety,
            'delist_map': delist_map}
    with open(cache_pkl, 'wb') as f:
        pickle.dump(data, f, protocol=4)
    print(f'缓存已保存: {cache_pkl} ({os.path.getsize(cache_pkl)/1e6:.0f}MB) | '
          f'耗时 {time.time()-t0:.0f}s', flush=True)
    print(f'宇宙{len(universe)}品种(商品{len(commodity)}+中金所{len(cffex)}) '
          f'公共stamp{len(common_tods)}个', flush=True)
    return data


# ============================================================
# top2缓存构建（方向6: 信号指数口径=每日prev-OI-top2合约加权 vs 官方全合约加权）
# ============================================================
def build_grid_cache_top2():
    """构建top2合约加权指数网格缓存（与u94唯一差异=指数面板合成口径）。

    Args: 无(参数来自config)
    Returns: cache dict并保存pickle+meta
    算法:
        1. daily.csv: 全品种(universe候选)合约日频→pivot(trade_date×symbol, oi_close)
           →shift(1)=prev交易日OI→每日每品种取prev OI最大2合约=当日top2集合(因果)
        2. 15min合约bar流: bar按(symbol, 交易日)∈top2集合过滤→OI加权合成
           panel_close/oi/hi/lo四件套; 同流收集traded_symbols子集con_bars(照抄u94)
        3. 公共stamp/limits/ttm/sym_variety(48池)/delist_map逻辑照抄u94
    边界:
        - top2集合基于prev交易日OI(shift(1))无前视; 首日无prev→空集合→面板NaN
        - 品种-日缺bar→面板NaN(引擎ffill/as-of自然处理)
        - 首次约15-25分钟(读15min大文件)
    """
    t0 = time.time()
    os.makedirs(C.CACHE_DIR, exist_ok=True)
    cache_pkl = C.GRID_CACHE_TOP2
    meta_json = os.path.join(C.CACHE_DIR, 'meta_top2.json')

    # ---- 1) daily.csv: 候选宇宙 + 合约日频(全品种) + 主力判定(48池) ----
    print('读取 daily.csv ...', flush=True)
    daily_df = pd.read_csv(C.DAILY_CSV)
    for col in ['trade_date', 'list_date', 'delist_date']:
        if col in daily_df.columns:
            daily_df[col] = pd.to_datetime(daily_df[col], format='%Y%m%d', errors='coerce')
    idx_df = daily_df[(daily_df['exchange'] == 'IDX') &
                      daily_df['symbol'].str.contains('_oi_weighted', na=False)].copy()
    idx_df = adjust_variety_column_vectorized(idx_df)
    idx94 = sorted(idx_df['variety'].unique())
    allowed_lower = {v.lower() for v in idx94}
    print(f'  IDX品种 {len(idx94)} → 候选 {len(allowed_lower)} (top2模式)', flush=True)

    print('读取 limit.csv ...', flush=True)
    limit_df = pd.read_csv(C.LIMIT_CSV)
    limit_df['trade_date'] = pd.to_datetime(limit_df['trade_date'], errors='coerce')
    # top2体系=小写4位码: limit原始大写4位(FG1303)→norm即lower;
    # 不走adjust_symbol_variety(会把4位转3位大写码, 与本体系con_bars不匹配)
    limit_df['symbol'] = norm_zce_symbol(limit_df['symbol'])
    limit_df = limit_df[['symbol', 'trade_date', 'up_limit', 'down_limit']].drop_duplicates(
        subset=['symbol', 'trade_date'])

    con = daily_df[~daily_df['exchange'].isin(['TERM', 'IDX'])].copy()
    con = adjust_variety_column_vectorized(con)
    con['symbol'] = norm_zce_symbol(con['symbol'])       # 幂等(新daily已小写4位)
    con = pd.merge(con, limit_df, on=['trade_date', 'symbol'], how='left')
    # ---- top2集合: 全品种合约日频, prev交易日OI排名 ----
    con_all = con[con['variety'].str.lower().isin(allowed_lower)]
    sym_var_all = dict(zip(con_all['symbol'], con_all['variety']))
    piv_oi = con_all.pivot_table(index='trade_date', columns='symbol',
                                 values='oi_close').sort_index()
    prev_oi = piv_oi.shift(1)                      # prev交易日OI(因果)
    pl = prev_oi.stack().rename('poi').reset_index()
    pl = pl.dropna(subset=['poi'])
    pl['variety'] = pl['symbol'].map(sym_var_all)
    top2 = pl.sort_values('poi', ascending=False).groupby(
        ['trade_date', 'variety'], sort=False).head(2)
    top2_idx = pd.MultiIndex.from_arrays(
        [top2['symbol'].values, top2['trade_date'].values])
    print(f'  top2集合: {len(top2):,}个(合约,日)对 | 覆盖品种 {pl["variety"].nunique()}', flush=True)

    # ---- 48池主力判定(用于con_bars子集, 照抄u94) ----
    con48 = con[con['variety'].isin(C.TRADE_UNIVERSE)]
    con48 = identify_main_contract(con48)
    con48.sort_values(['trade_date', 'variety', 'time_to_maturity'], inplace=True)
    con48.reset_index(drop=True, inplace=True)
    sub = con48[(con48['oi_rank'] <= 4) & (con48['trade_date'] >= pd.Timestamp(C.CACHE_START))]
    traded_symbols = sorted(sub['symbol'].unique())
    sym_variety = dict(zip(con48['symbol'], con48['variety']))
    print(f'  合约日频(48池): {len(con48):,}行; 子集合约(rank<=4 ever) {len(traded_symbols)}个', flush=True)

    limits_sub = limit_df[limit_df['symbol'].isin(traded_symbols)].reset_index(drop=True)
    ttm_df = con48[con48['symbol'].isin(traded_symbols)][
        ['symbol', 'trade_date', 'time_to_maturity']].reset_index(drop=True)

    # ---- 2) 15min合约bar流: top2加权合成面板 + con_bars ----
    print('读取15分钟合约数据(首次约10-20分钟) ...', flush=True)
    agg_chunks, con_chunks = [], []
    n_read = 0
    for ch in pd.read_csv(C.MIN_15_CSV, chunksize=2_000_000,
                          usecols=['symbol', 'variety', 'exchange', 'datetime',
                                   'open', 'high', 'low', 'close', 'open_interest'],
                          dtype={'symbol': str, 'variety': str, 'exchange': str}):
        n_read += len(ch)
        ch = ch[ch['datetime'] >= C.CACHE_START]
        if ch.empty:
            continue
        ch = ch[ch['variety'].str.lower().isin(allowed_lower)]
        if ch.empty:
            continue
        ch = adjust_symbol_variety_column_vectorized(ch)
        ch['variety'] = ch['variety'].str.lower().map(_STD_MAP).fillna(ch['variety'])
        try:
            ch['datetime'] = pd.to_datetime(ch['datetime'], format='%Y-%m-%d %H:%M:%S')
        except ValueError:
            ch['datetime'] = pd.to_datetime(ch['datetime'])
        ch = ch.drop_duplicates(['symbol', 'datetime'])
        if ch.empty:
            continue
        # ZCE symbol归一: 15min文件大写3位循环码→小写4位(bar年份消歧), 与daily/limit统一
        ch['symbol'] = norm_zce_symbol(ch['symbol'], ch['datetime'].dt.year.values)
        ch = ch.drop_duplicates(['symbol', 'datetime'])   # 3/4位码归一后可能出现新重复
        # top2成员判定: (symbol, 交易日)∈top2集合
        ch['td'] = map_trade_date(ch['datetime'])
        key = pd.MultiIndex.from_arrays([ch['symbol'].values, ch['td'].values])
        in_top2 = key.isin(top2_idx)
        tmp = ch[in_top2][['datetime', 'variety', 'high', 'low', 'close',
                           'open_interest']].dropna(subset=['open_interest'])
        tmp = tmp[tmp['open_interest'] > 0]
        if not tmp.empty:
            tmp = tmp.assign(h_oi=tmp['high'] * tmp['open_interest'],
                             l_oi=tmp['low'] * tmp['open_interest'],
                             c_oi=tmp['close'] * tmp['open_interest'])
            agg_chunks.append(tmp.groupby(['datetime', 'variety'])
                              [['h_oi', 'l_oi', 'c_oi', 'open_interest']].sum().reset_index())
        cs = ch[ch['symbol'].isin(traded_symbols)]
        if not cs.empty:
            con_chunks.append(cs[['symbol', 'datetime', 'open', 'high', 'low',
                                  'close', 'open_interest']])
        if n_read % 20_000_000 < 2_000_000:
            print(f'    已读 {n_read/1e6:.0f}M 行 ({time.time()-t0:.0f}s)', flush=True)

    con_bars = pd.concat(con_chunks, ignore_index=True)
    con_bars = con_bars.drop_duplicates(['symbol', 'datetime']).sort_values('datetime')
    con_bars = con_bars.reset_index(drop=True)
    for c in ['open', 'high', 'low', 'close', 'open_interest']:
        con_bars[c] = con_bars[c].astype(np.float32)
    print(f'  子集合约bar: {len(con_bars):,}行, {con_bars["symbol"].nunique()}合约 '
          f'({time.time()-t0:.0f}s)', flush=True)

    agg = pd.concat(agg_chunks, ignore_index=True)
    agg = agg.groupby(['datetime', 'variety'])[
        ['h_oi', 'l_oi', 'c_oi', 'open_interest']].sum().reset_index()
    agg['close_t2'] = (agg['c_oi'] / agg['open_interest']).astype(np.float32)
    agg['hi'] = (agg['h_oi'] / agg['open_interest']).astype(np.float32)
    agg['lo'] = (agg['l_oi'] / agg['open_interest']).astype(np.float32)

    panel_close = agg.pivot_table(index='datetime', columns='variety',
                                  values='close_t2', aggfunc='first'
                                  ).astype(np.float32).sort_index()
    panel_oi = agg.pivot_table(index='datetime', columns='variety',
                               values='open_interest', aggfunc='first'
                               ).astype(np.float32).sort_index()
    hi_p = agg.pivot_table(index='datetime', columns='variety', values='hi',
                           aggfunc='first').astype(np.float32).sort_index()
    lo_p = agg.pivot_table(index='datetime', columns='variety', values='lo',
                           aggfunc='first').astype(np.float32).sort_index()
    universe = sorted(panel_close.columns)
    universe_lower = {v.lower() for v in universe}
    commodity = [v for v in universe if v.lower() not in C.CFFEX_EXCLUDED]
    cffex = [v for v in universe if v.lower() in C.CFFEX_EXCLUDED]
    print(f'  top2面板: {panel_close.shape[0]:,} datetimes × {len(universe)}品种 '
          f'(商品{len(commodity)}+中金所{len(cffex)}) ({time.time()-t0:.0f}s)', flush=True)

    # 与官方u94面板的偏离度(诊断, 非校验门槛)
    try:
        with open(C.GRID_CACHE_U94, 'rb') as f:
            u94 = pickle.load(f)
        pc94 = u94['panel_close']
        common_cols = [c for c in panel_close.columns if c in pc94.columns]
        a = panel_close[common_cols].reindex(pc94.index)
        rel = ((a - pc94[common_cols]).abs() / pc94[common_cols]).values
        rel = rel[np.isfinite(rel)]
        if len(rel):
            print(f'  [诊断] top2合成close vs 官方(全合约)close: 中位相对偏差 '
                  f'{np.median(rel):.5f} P95 {np.quantile(rel, 0.95):.5f} (n={len(rel):,})',
                  flush=True)
        del u94
    except Exception as e:
        print(f'  [诊断] u94面板对比跳过: {e}', flush=True)

    # 公共stamp: 仅由商品子集决定(照抄u94逻辑, 基于top2面板覆盖)
    inw = panel_close.stack().reset_index()
    inw.columns = ['datetime', 'variety', 'close']
    inw = inw[(inw['datetime'] >= pd.Timestamp(C.START_DATE)) &
              (inw['variety'].isin(commodity))]
    tod = (inw['datetime'].dt.hour * 100 + inw['datetime'].dt.minute).astype(int)
    var_tods = inw.assign(tod=tod.values, v=inw['variety'].values).groupby('v')['tod'].apply(set)
    common = set.intersection(*var_tods.values) if len(var_tods) else set()
    common_tods = [f'{t//100:02d}:{t%100:02d}' for t in sorted(common)]
    print(f'  公共stamp(商品{len(var_tods)}品种均交易): {len(common_tods)}个 {common_tods}',
          flush=True)

    uidx = panel_close.index.union(hi_p.index).union(lo_p.index).union(
        panel_oi.index).sort_values()
    hi_p = hi_p.reindex(uidx)
    lo_p = lo_p.reindex(uidx)
    panel_close = panel_close.reindex(uidx)
    panel_oi = panel_oi.reindex(uidx)

    # ---- 3) 摘牌表 + 保存 ----
    delist_map = load_delist_map()
    meta = {'mode': 'top2', 'universe': universe, 'commodity_universe': commodity,
            'cffex_universe': cffex, 'common_tods': common_tods,
            'n_traded_symbols': len(traded_symbols),
            'panel_start': str(panel_close.index[0]), 'panel_end': str(panel_close.index[-1]),
            'built': time.strftime('%Y-%m-%d %H:%M:%S'),
            'script': 'data_layer.py build_grid_cache_top2'}
    with open(meta_json, 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    data = {'panel_close': panel_close, 'panel_oi': panel_oi,
            'panel_hi': hi_p, 'panel_lo': lo_p, 'con_bars': con_bars,
            'limits': limits_sub, 'ttm': ttm_df, 'sym_variety': sym_variety,
            'delist_map': delist_map}
    with open(cache_pkl, 'wb') as f:
        pickle.dump(data, f, protocol=4)
    print(f'缓存已保存: {cache_pkl} ({os.path.getsize(cache_pkl)/1e6:.0f}MB) | '
          f'耗时 {time.time()-t0:.0f}s', flush=True)
    return data


if __name__ == '__main__':
    _cmd = sys.argv[1] if len(sys.argv) > 1 else ''
    if _cmd == 'build_u94':
        build_grid_cache_u94()
    elif _cmd == 'build_top2':
        build_grid_cache_top2()
    elif _cmd == 'build_delist':
        build_delist_map()
    else:
        print('用法: python data_layer.py [build_u94|build_top2|build_delist]')
