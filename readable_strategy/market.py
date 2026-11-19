"""把既有缓存转换成一条策略腿使用的行情，不负责回测或缓存重建。

数据路线：分钟指数 → 时段过滤 → 错位30分钟K线 → 奇数整点2小时K线；
合约分钟行情走同一相位，避免用一条腿的信号配另一条腿的成交价格。
缓存中的合约标签按原样保留：郑商所历史年份归一问题不能在这里暗中修正。
"""

from dataclasses import dataclass
import json
from pathlib import Path
import pickle
import re
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import pandas as pd


@dataclass
class MarketData:
    """进入训练和执行后的内部数据契约；时间索引均使用北京时间、无时区。

    bars_30m / bars_2h 的每个字段是一张“时间×品种”表；NaN表示这个品种
    在该时刻没有bar。contract_bars则按真实合约分别存表。不能把两类价格混用。
    日线和日频辅助表按交易日索引：夜盘通常属于下一个交易日。
    """

    # 本腿参与研究的品种代码及遍历顺序，例如('rb', 'cu', 'm')。
    # 品种指商品类别；具体月份合约另存于main_contracts等字段。
    pool: Tuple[str, ...]

    # 分钟指数聚合成的30min行情：键为open/high/low/close/atr。
    # 每张表的行是名义bar结束时间、列是品种；价格和ATR均为该指数的报价单位。
    # 本腿相位为δ时，真实窗口结束时间=名义标签+δ分钟；NaN表示该品种此刻无bar。
    bars_30m: Dict[str, pd.DataFrame]

    # 从上面的30min行情聚合出的2h指数行情，同样包含OHLC和ATR。
    # 2h桶在奇数整点结束；用于Entry特征、训练标签和Danger决策。
    bars_2h: Dict[str, pd.DataFrame]

    # 行=交易日、列=品种，值为该交易日最后一个非空30min指数收盘价。
    # 用于计算日线趋势Root、Episode和日线反向退出，不能当作真实合约成交价。
    daily_close: pd.DataFrame

    # 与daily_close同形、同价格单位。沿用旧策略的“日ATR”定义：
    # 将日收盘同时作为high/low/close计算ATR20，实质为绝对日收盘变化的EMA。
    # 用于把日均线偏离量归一化，并非通常由完整日OHLC计算的ATR。
    daily_atr: pd.DataFrame

    # 与daily_close同形，值为过去60个日收盘的简单均值MA60。
    # 配合daily_atr构造aligned_ma_dev；广播为入场特征前还会滞后一交易日。
    daily_ma: pd.DataFrame

    # 行=交易日、列=品种，值为当日使用的主力合约标签，例如'rb2610'。
    # 缓存构建时已整体滞后一交易日并向后填充，读取后不要再次shift。
    main_contracts: pd.DataFrame

    # 与main_contracts同形、同滞后口径，值为次主力合约标签。
    # 和主力组成候选pair；beta权重和整数手数规则决定实际是否持有两腿。
    second_contracts: pd.DataFrame

    # 行=交易日、列=品种的布尔表，True表示当天满足连续40日流动性条件。
    # 这是未滞后的日频结果；predict_entry会shift(1)后用于当日入场过滤。
    liquidity: pd.DataFrame

    # 合约标签→该合约的30min OHLC表，索引与本腿指数使用同一相位标签。
    # 例如contract_bars['rb2610']；用于执行约束及子合约止损触发判断。
    # 缓存仅保留旧策略抽取的合约窗口，不代表所有合约的完整生命周期。
    contract_bars: Dict[str, pd.DataFrame]

    # (具体合约标签, 交易日)→(涨停价, 跌停价)，价格采用该合约的报价单位。
    # 用于发单和补单前的触板检查；缺失价格仍为NaN，按原规则不拦截。
    limits: Dict[Tuple[str, pd.Timestamp], Tuple[float, float]]

    # 合约标签→以交易日为索引的剩余到期天数序列，单位为自然日。
    # 执行层用它判断是否低于roll_days；缺失到期信息不触发这一类换月。
    days_to_expiry: Dict[str, pd.Series]

    # 品种代码→(每手合约乘数, 最小价格跳动tick)。
    # 价格×乘数×手数得到名义金额；tick用于被动挂价，不能与合约乘数混淆。
    specs: Dict[str, Tuple[float, float]]

    # 30min名义时间标签→所属交易日，索引与bars_30m一致，值为Timestamp或NaT。
    # 夜盘可映射到下一交易日；NaT表示该时刻按日历无法归属有效交易时段。
    trade_dates: pd.Series

    # (具体合约标签, 交易日)→该日真实合约收盘价，来自con15中的日末汇总。
    # 日终用来更新持仓的last_close，为缺少当前bar时提供上一已知价格。
    daily_contract_close: Dict[Tuple[str, pd.Timestamp], float]

    # 自然日索引的交易日历；slot1/slot2/slot3分别表示凌晨/日盘/夜盘可否交易。
    # 单元格为'Y'或'N'，供trade_date_of统一处理周末、假日和跨日夜盘。
    calendar: pd.DataFrame

    def trade_date_of(self, index: pd.DatetimeIndex) -> pd.DatetimeIndex:
        """模型把日线信息广播到2h轴时，也使用数据入口的同一份交易日历。"""
        return map_trade_dates(index, self.calendar)


def map_trade_dates(index: pd.DatetimeIndex, calendar: pd.DataFrame) -> pd.DatetimeIndex:
    """沿用旧策略的三个日历slot，把自然时间映射到交易日。

    slot1=当日凌晨能否交易，slot2=当日日盘能否交易，slot3=当日晚间能否交易。
    不能简单地给夜盘日期加一天：周末、节假日和节前无夜盘都需要日历。
    """
    times = pd.DatetimeIndex(index)
    natural_days = times.normalize()
    slots = calendar.reindex(natural_days).fillna('N')
    trading_days = pd.DatetimeIndex(calendar.index[calendar['slot2'] == 'Y'])
    result = np.full(len(times), np.datetime64('NaT'), dtype='datetime64[ns]')
    minute = times.hour.to_numpy() * 60 + times.minute.to_numpy()

    # 日盘09:00～15:15归当日；保留15:15是原交易日映射的边界定义。
    day = (minute >= 540) & (minute <= 915) & (slots['slot2'].to_numpy() == 'Y')
    result[day] = natural_days.values[day]

    # 凌晨归“大于等于自然日”的首个交易日，周六凌晨可因此归下周一。
    early = (minute <= 150) & (slots['slot1'].to_numpy() == 'Y')
    positions = trading_days.searchsorted(natural_days[early], side='left')
    early_rows = np.flatnonzero(early)
    available = positions < len(trading_days)
    result[early_rows[available]] = trading_days.values[positions[available]]

    # 21:00后归“严格大于自然日”的首个交易日；其余时段留作NaT，不生成决策。
    night = (minute >= 1260) & (slots['slot3'].to_numpy() == 'Y')
    positions = trading_days.searchsorted(natural_days[night], side='right')
    night_rows = np.flatnonzero(night)
    available = positions < len(trading_days)
    result[night_rows[available]] = trading_days.values[positions[available]]
    return pd.DatetimeIndex(result)


def atr_by_variety(high: pd.DataFrame, low: pd.DataFrame,
                   close: pd.DataFrame) -> pd.DataFrame:
    """按每品种自己的有效bar计算ATR20，保持原策略的EMA定义和空值传播。"""
    atr = pd.DataFrame(np.nan, index=close.index, columns=close.columns)
    for variety in close.columns:
        prices = close[variety].dropna()  # 联合时间轴的其他品种bar不计入本品种窗口。
        previous_close = prices.shift(1)
        high_prices = high[variety].reindex(prices.index)
        low_prices = low[variety].reindex(prices.index)
        true_range = (high_prices - low_prices).abs()
        # 依次where而非改成DataFrame.max，保留原实现首根bar的NaN处理。
        true_range = true_range.where(
            true_range >= (high_prices - previous_close).abs(),
            (high_prices - previous_close).abs())
        true_range = true_range.where(
            true_range >= (low_prices - previous_close).abs(),
            (low_prices - previous_close).abs())
        atr[variety] = true_range.ewm(span=20, adjust=False).mean().reindex(close.index)
    return atr


def load_cache(cache_dir: Path, phase_minutes: int = 0,
               varieties: Optional[Iterable[str]] = None,
               start: Optional[str] = None, end: Optional[str] = None) -> MarketData:
    """只读加载一条策略腿所需数据，默认沿用现有2012～2026-09-02数据窗口。

    phase_minutes取0、3、…、27，分别代表原策略十条腿。选择少数品种方便阅读
    和局部验证，但会改变pooled训练样本、ATR参考中位数和组合机会，不能当全池等价结果。
    start/end控制输入数据范围，包含warm-up；start不是“开始交易”的时间开关。
    .pkl只能使用自己信任的数据文件，函数不会下载原始行情或调用旧项目模块。
    """
    # 外部参数在此边界一次校验；内部计算依靠上述MarketData契约，不层层重复检查。
    if phase_minutes not in range(0, 30, 3):
        raise ValueError('phase_minutes必须为0、3、6、…、27之一')
    cache_dir = Path(cache_dir)
    metadata_dir = Path(__file__).parent / 'metadata'
    contract_book = json.loads((metadata_dir / 'contracts.json').read_text())
    pool = tuple(contract_book) if varieties is None else tuple(varieties)
    unknown = set(pool) - set(contract_book)
    if unknown or not pool or len(pool) != len(set(pool)):
        raise ValueError(f'品种须为合约表中不重复的非空列表，未知代码：{sorted(unknown)}')
    first_time = pd.Timestamp(start or '2012-01-01')
    last_time = pd.Timestamp(end or '2026-09-02').normalize() + pd.Timedelta(days=1)
    if first_time >= last_time:
        raise ValueError('start须早于end所包含日期的次日零点')
    calendar = pd.read_csv(metadata_dir / 'trading_calendar.csv', parse_dates=['date'])
    calendar = calendar.set_index('date').sort_index()
    specs = {v: (float(contract_book[v]['unit']), float(contract_book[v]['tick'])) for v in pool}

    # 多处读取缓存，统一的read_pickle仅负责I/O，不混入清洗、回退或缓存重建。
    def read_pickle(name):
        with (cache_dir / name).open('rb') as file:
            return pickle.load(file)

    session_ranges = {
        'day': ((540, 901),),
        'night': ((540, 901), (1260, 1381)),
        'long': ((540, 901), (1260, 1440), (0, 61)),
        'longest': ((540, 901), (1260, 1440), (0, 151)),
    }

    # 同一个交易时段掩码同时用于指数和合约，端点与原默认TS_SESSION_FILTER=1一致。
    def session_mask(times, variety):
        minute = times.hour.to_numpy() * 60 + times.minute.to_numpy()
        keep = np.zeros(len(times), dtype=bool)
        for lower, upper in session_ranges[contract_book[variety]['session']]:
            keep |= (minute >= lower) & (minute < upper)
        return keep

    # 一次加载分钟指数；仅保留信号计算需要的OHLC，oi没有参与该策略的特征。
    panels = read_pickle('index_1m.pkl')['panels']
    index_times = panels['close'].index
    if not index_times.is_monotonic_increasing or not index_times.is_unique:
        raise ValueError('指数缓存时间须升序且不重复')
    missing_fields = set(('open', 'high', 'low', 'close')) - set(panels)
    if missing_fields:
        raise ValueError(f'指数缓存缺字段：{sorted(missing_fields)}')
    offset = pd.Timedelta(minutes=phase_minutes)
    bars_30m = {}
    aggregation = {'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last'}
    # 逐字段取出并释放大面板，避免把完整指数再复制出一整套。
    for field, method in aggregation.items():
        source = panels.pop(field)
        source = source.loc[(source.index >= first_time) & (source.index < last_time), list(pool)]
        keep = np.column_stack([session_mask(source.index, v) for v in pool])
        source = source.where(keep)
        sampled = source.resample('30min', closed='right', label='right',
                                  offset=offset).agg(method)
        # 原策略保留整半点“名义标签”，实际相位窗口结束时间为标签+offset。
        sampled.index = sampled.index - offset
        bars_30m[field] = sampled
    del panels, source, keep
    active_rows = ~bars_30m['close'].isna().all(axis=1)
    bars_30m = {field: frame.loc[active_rows] for field, frame in bars_30m.items()}

    # (t+1h).ceil(2h)-1h把2h桶放在01/03/11/13/15/23等奇数整点。
    two_hour_key = (bars_30m['close'].index + pd.Timedelta(hours=1)).ceil('2h') - pd.Timedelta(hours=1)
    bars_2h = {field: bars_30m[field].groupby(two_hour_key).agg(method).sort_index()
               for field, method in aggregation.items()}
    bars_30m['atr'] = atr_by_variety(bars_30m['high'], bars_30m['low'], bars_30m['close'])
    bars_2h['atr'] = atr_by_variety(bars_2h['high'], bars_2h['low'], bars_2h['close'])

    trade_dates = pd.Series(map_trade_dates(bars_30m['close'].index, calendar),
                           index=bars_30m['close'].index, name='trade_date')
    # 每个交易日取该品种最后非空收盘，而不是按自然日最后一分钟聚合。
    daily_close = bars_30m['close'].groupby(trade_dates).last().sort_index()
    # 沿用原策略的“日ATR”：high/low也传日收盘，实质为日收盘变化绝对值的EMA。
    daily_atr = atr_by_variety(daily_close, daily_close, daily_close)
    daily_ma = daily_close.apply(lambda prices: prices.rolling(60).mean())

    # 这些日频映射已在缓存构建时shift(1)，此处不能再次shift或更改合约标签。
    maps = read_pickle('main2_day.pkl')
    main_contracts = maps['main'].reindex(columns=list(pool))
    second_contracts = maps['second'].reindex(columns=list(pool))
    liquidity = read_pickle('liquidity_mask.pkl').reindex(columns=list(pool))

    # 合约分钟缓存是旧策略抽取过的窗口子集：不假设包含所有合约完整生命周期。
    contracts_1m = read_pickle('con1m_day.pkl')
    lower_to_variety = {v.lower(): v for v in pool}
    contract_bars = {}
    for symbol in list(contracts_1m):
        source = contracts_1m.pop(symbol)  # resample后立即释放该合约分钟表。
        prefix = re.match(r'[A-Za-z]+', symbol).group().lower()
        if prefix not in lower_to_variety:
            continue
        variety = lower_to_variety[prefix]
        mask = ((source.index >= first_time) & (source.index < last_time)
                & session_mask(source.index, variety))
        source = source.loc[mask]
        if source.empty:
            continue
        # 当前策略不使用合约OI作为bar内信号，主力选择已经存于日频映射。
        sampled = source.resample('30min', closed='right', label='right',
                                  offset=offset).agg(aggregation)
        sampled.index = sampled.index - offset
        contract_bars[symbol] = sampled.loc[~sampled.isna().all(axis=1)]
    del contracts_1m, source, sampled

    # con15的名字保留了来源周期，实际daily已是每合约每日收盘/OI汇总。
    daily_contracts = read_pickle('con15.pkl')['daily']
    daily_contracts = daily_contracts.loc[daily_contracts['variety'].isin(pool)]
    daily_contract_close = {
        (symbol, pd.Timestamp(day)): float(close)
        for symbol, day, close in zip(daily_contracts['symbol'], daily_contracts['trade_date'],
                                      daily_contracts['close'])
    }

    # 涨跌停原本按合约和交易日查询；缺失值保留NaN，由交易规则决定是否拦截。
    limits_frame = read_pickle('limits_day.pkl').drop_duplicates(['symbol', 'trade_date'])
    wanted_symbols = set(daily_contracts['symbol']) | set(contract_bars)
    limits_frame = limits_frame.loc[limits_frame['symbol'].isin(wanted_symbols)]
    limits = {(str(symbol), pd.Timestamp(day).normalize()): (float(up), float(down))
              for symbol, day, up, down in limits_frame[
                  ['symbol', 'trade_date', 'up_limit', 'down_limit']].itertuples(index=False, name=None)}

    # 到期天数是外部每日事实，转换一次后执行器直接按symbol/day取值。
    expiry_frame = read_pickle('ttm_day.pkl')
    expiry_frame = expiry_frame.loc[expiry_frame['symbol'].isin(wanted_symbols)]
    days_to_expiry = {
        str(symbol): pd.Series(group['time_to_maturity'].to_numpy(),
                               index=pd.DatetimeIndex(group['trade_date']))
        for symbol, group in expiry_frame.groupby('symbol', sort=False)
    }
    return MarketData(pool=pool, bars_30m=bars_30m, bars_2h=bars_2h,
                      daily_close=daily_close, daily_atr=daily_atr, daily_ma=daily_ma,
                      main_contracts=main_contracts, second_contracts=second_contracts,
                      liquidity=liquidity, contract_bars=contract_bars, limits=limits,
                      days_to_expiry=days_to_expiry, specs=specs, trade_dates=trade_dates,
                      daily_contract_close=daily_contract_close, calendar=calendar)
