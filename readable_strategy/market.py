"""把电脑里已经存好的历史行情，整理成一条“腿”能直接用的样子。只读文件，不下载、不重新生成。

整理路线：每分钟的品种指数价 → 去掉不开市的时间 → 拼成 30 分钟一根的K线 → 再拼成 2 小时一根。
真实合约（能下单的那种，比如 rb2610）的每分钟价格也用一模一样的切法，
这样“看信号用的K线”和“下单用的K线”时间对得上。
文件里合约名字的老问题（郑商所的年份写法）原样保留，这里不偷偷改。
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
    """一个装好所有行情的大盒子。训练和交易都只从这个盒子里拿数据。时间都是北京时间。

    先分清两种价格：
    - 指数价：把一个品种所有月份的合约，按“大家手里拿了多少”加权平均出来的一条价格。
      它很平滑、换月也不跳，适合用来看趋势，但它本身不能买卖。
    - 合约价：某个具体月份合约（比如 rb2610）真实成交的价格，下单只能用它。

    bars_30m / bars_2h 里的每张表：一行是一个时间点，一列是一个品种。
    格子是空的（NaN）表示那个品种那会儿没开市，千万不能当成 0。
    “交易日”和日历上的日子不一样：晚上的夜盘算作第二天的交易日。
    """

    # 这条腿要看的品种名单，比如 ('rb', 'cu', 'm')。rb 是“螺纹钢”这个品种，
    # 具体是哪个月份的合约另外记在 main_contracts 里。
    pool: Tuple[str, ...]

    # 30 分钟一根的指数K线，里面有 open 开盘、high 最高、low 最低、close 收盘、atr 平时晃多大。
    # 每根K线用它“结束的时间”当名字。错开 δ 分钟的腿，真正结束时间是名字再加 δ 分钟。
    bars_30m: Dict[str, pd.DataFrame]

    # 把上面的 30 分钟K线再拼成 2 小时一根，结束在 01、11、13、15、23 这类单数整点。
    # 入场模型、危险模型和每次“想一想要不要动”都看这个。
    bars_2h: Dict[str, pd.DataFrame]

    # 每个交易日的收盘价（一行一天，一列一个品种），取那天最后一根 30 分钟K线的收盘。
    # 用来判断有没有趋势、连跌三天要不要走。这是指数价，不是能成交的价格。
    daily_close: pd.DataFrame

    # 和 daily_close 一样大的表，叫“日ATR”，但算法比较特别：只用了收盘价，
    # 所以其实是“每天收盘比前一天变了多少”的平均。只用来给“离均线多远”当尺子。
    daily_atr: pd.DataFrame

    # 和 daily_close 一样大的表：最近 60 天收盘价的平均值，也就是 60 日均线。
    # 和 daily_atr 一起算 aligned_ma_dev，用之前还会往后挪一天，只看昨天的。
    daily_ma: pd.DataFrame

    # 每天每个品种该拿的“主力合约”名字，比如 'rb2610'。主力就是大家交易最多的那个月份。
    # 文件里已经往后挪过一天了（今天用的是昨天选出来的），读进来以后不要再挪。
    main_contracts: pd.DataFrame

    # 和上面一样，但记的是“第二热门”的合约，叫次主力。
    # 主力和次主力凑成一对，最后两个都买还是只买一个，要看后面算出来的比例和手数。
    second_contracts: pd.DataFrame

    # 每天每个品种“够不够热闹”：True 表示连续 40 天成交额和持仓额都超过 1 亿元。
    # 这里还是当天的结果；真正用来决定能不能买时，会挪一天只看昨天。
    liquidity: pd.DataFrame

    # 每个真实合约自己的 30 分钟K线，比如 contract_bars['rb2610']。切法和指数完全一样。
    # 用来判断止损有没有碰到。文件里只存了一部分合约的一部分日子，不是每个合约的一辈子。
    contract_bars: Dict[str, pd.DataFrame]

    # (合约名, 交易日) → (涨停价, 跌停价)。价格涨到涨停或跌到跌停时，策略不下单。
    # 查不到的就是空的，按老规矩不拦。
    limits: Dict[Tuple[str, pd.Timestamp], Tuple[float, float]]

    # 合约名 → 每个交易日这个合约离到期还剩几天（按日历天数）。
    # 剩的天数少于 roll_days 时会考虑换月；查不到就不因为这个原因换。
    days_to_expiry: Dict[str, pd.Series]

    # 品种 → (一手有多大, 价格最小能动多少)。
    # 例如螺纹钢一手是 10 吨、价格最少动 1 元：价格 × 一手多大 × 手数 = 这笔货值多少钱。
    specs: Dict[str, Tuple[float, float]]

    # 每个 30 分钟时间点 → 它属于哪个交易日。夜盘会算到第二天，空的表示那会儿不算任何交易日。
    trade_dates: pd.Series

    # (合约名, 交易日) → 这个合约那天的收盘价（真实合约价）。
    # 每天收工时记下来，万一后面某根K线这个合约没有价格，就先拿它顶一下。
    daily_contract_close: Dict[Tuple[str, pd.Timestamp], float]

    # 交易日历，一行一天。slot1/slot2/slot3 分别写着这天凌晨、白天、晚上开不开市（'Y' 开，'N' 不开）。
    # 周末、放假、节前没有夜盘，都靠它来判断。
    calendar: pd.DataFrame

    def trade_date_of(self, index: pd.DatetimeIndex) -> pd.DatetimeIndex:
        """问一下：这些时间点各自属于哪个交易日？所有地方都用同一本日历回答。"""
        return map_trade_dates(index, self.calendar)


def map_trade_dates(index: pd.DatetimeIndex, calendar: pd.DataFrame) -> pd.DatetimeIndex:
    """给每个时间点找到它属于哪个交易日。

    期货晚上也开市（夜盘），但晚上的交易算作“下一个交易日”的。
    不能简单地加一天：周五晚上的夜盘算下周一，放假前一晚没有夜盘，这些都要查日历。
    """
    times = pd.DatetimeIndex(index)
    natural_days = times.normalize()
    slots = calendar.reindex(natural_days).fillna('N')
    trading_days = pd.DatetimeIndex(calendar.index[calendar['slot2'] == 'Y'])
    result = np.full(len(times), np.datetime64('NaT'), dtype='datetime64[ns]')
    minute = times.hour.to_numpy() * 60 + times.minute.to_numpy()

    # 白天 09:00～15:15 的，就算当天。（15:15 这个边界是老规矩定的）
    day = (minute >= 540) & (minute <= 915) & (slots['slot2'].to_numpy() == 'Y')
    result[day] = natural_days.values[day]

    # 凌晨 00:00～02:30 的，算“今天或今天以后”最近的那个交易日。周六凌晨就算到下周一。
    early = (minute <= 150) & (slots['slot1'].to_numpy() == 'Y')
    positions = trading_days.searchsorted(natural_days[early], side='left')
    early_rows = np.flatnonzero(early)
    available = positions < len(trading_days)
    result[early_rows[available]] = trading_days.values[positions[available]]

    # 晚上 21:00 以后的，算“明天或更晚”最近的那个交易日。其他时间不属于任何交易日，留空。
    night = (minute >= 1260) & (slots['slot3'].to_numpy() == 'Y')
    positions = trading_days.searchsorted(natural_days[night], side='right')
    night_rows = np.flatnonzero(night)
    available = positions < len(trading_days)
    result[night_rows[available]] = trading_days.values[positions[available]]
    return pd.DatetimeIndex(result)


def atr_by_variety(high: pd.DataFrame, low: pd.DataFrame,
                   close: pd.DataFrame) -> pd.DataFrame:
    """算每个品种的 ATR，也就是“平时一根K线大概晃多大”。

    每根K线先看它晃了多大（最高减最低，或者和上一根收盘比跳了多少，取最大的那个），
    再做一个“越近的K线越重要”的平均（span=20）。每个品种只用自己有价格的K线来算。
    """
    atr = pd.DataFrame(np.nan, index=close.index, columns=close.columns)
    for variety in close.columns:
        prices = close[variety].dropna()  # 只留这个品种自己开市的K线，别的品种开市不算数。
        previous_close = prices.shift(1)
        high_prices = high[variety].reindex(prices.index)
        low_prices = low[variety].reindex(prices.index)
        true_range = (high_prices - low_prices).abs()
        # 一步一步比大小，而不是一次取最大，是为了和老代码第一根K线的结果一模一样。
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
    """把一条腿要用的行情从文件里读出来，装进 MarketData 这个大盒子。默认读 2012 年到 2026-09-02。

    phase_minutes 是“这条腿把 30 分钟K线往后错开几分钟”，只能是 0、3、6……27，一共 10 条腿。
    错开的好处是：10 条腿的K线切口各不一样，结果不会全押在某一种切法的运气上。
    只选几个品种适合读代码、试一试；但模型是所有品种的样本放在一起学的，
    品种变了学出来的东西也会变，所以结果不能当作全部品种的正式结果。
    start/end 是读数据的范围，前面一段要拿来“热身”算指标，不是“从这天开始交易”。
    .pkl 文件打开时可以运行里面的东西，所以只打开你自己信得过的文件。
    """
    # 外面传进来的东西在门口检查一次，后面就不再到处检查了。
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

    # 好几个地方都要读文件，这个小帮手只管“打开文件读出来”，不做别的事。
    def read_pickle(name):
        with (cache_dir / name).open('rb') as file:
            return pickle.load(file)

    # 每类品种一天里开市的时间段，用“一天里的第几分钟”表示，左边算、右边不算。
    # 540=09:00、901=15:01、1260=21:00、1381=23:01、1440=24:00、61=01:01、151=02:31。
    # day 只有白天；night 加晚上到 23:00；long 到凌晨 01:00；longest 到凌晨 02:30。
    session_ranges = {
        'day': ((540, 901),),
        'night': ((540, 901), (1260, 1381)),
        'long': ((540, 901), (1260, 1440), (0, 61)),
        'longest': ((540, 901), (1260, 1440), (0, 151)),
    }

    # 把不在开市时间里的那几分钟去掉（数据里偶尔有不该出现的价格）。指数和合约用同一把剪刀。
    def session_mask(times, variety):
        minute = times.hour.to_numpy() * 60 + times.minute.to_numpy()
        keep = np.zeros(len(times), dtype=bool)
        for lower, upper in session_ranges[contract_book[variety]['session']]:
            keep |= (minute >= lower) & (minute < upper)
        return keep

    # 读入每分钟的指数价。只要开盘、最高、最低、收盘这四样，持仓量这个策略用不到。
    panels = read_pickle('index_1m.pkl')['panels']
    index_times = panels['close'].index
    if not index_times.is_monotonic_increasing or not index_times.is_unique:
        raise ValueError('指数缓存时间须升序且不重复')
    missing_fields = set(('open', 'high', 'low', 'close')) - set(panels)
    if missing_fields:
        raise ValueError(f'指数缓存缺字段：{sorted(missing_fields)}')
    offset = pd.Timedelta(minutes=phase_minutes)
    bars_30m = {}
    # 拼K线的规矩：开盘取第一分钟的、最高取最高的、最低取最低的、收盘取最后一分钟的。
    aggregation = {'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last'}
    # 一样一样地拿出来处理，处理完就扔掉，免得电脑内存一下子被占满。
    for field, method in aggregation.items():
        source = panels.pop(field)
        source = source.loc[(source.index >= first_time) & (source.index < last_time), list(pool)]
        keep = np.column_stack([session_mask(source.index, v) for v in pool])
        source = source.where(keep)
        sampled = source.resample('30min', closed='right', label='right',
                                  offset=offset).agg(method)
        # 每 30 分钟装一袋，袋子先往后错开 δ 分钟；袋子上贴的名字再减回 δ，
        # 所以名字总是 09:30、10:00 这样的整点或半点，但袋子里真正装的分钟是错开的。
        sampled.index = sampled.index - offset
        bars_30m[field] = sampled
    del panels, source, keep
    # 所有品种都没有价格的时间点直接删掉。
    active_rows = ~bars_30m['close'].isna().all(axis=1)
    bars_30m = {field: frame.loc[active_rows] for field, frame in bars_30m.items()}

    # 把 30 分钟K线按时间分组，拼成 2 小时K线。这个算式让每组都结束在 01、03、11、13、15、23 这种单数整点。
    # 例如 09:30～11:00 的四根拼成“11:00”那一根；中午休市，所以 11:30 那一根自己就是“13:00”。
    # 错开 δ 分钟的腿，开盘时会多出一根只有 δ 分钟长的小K线，它也会自己成为一根“2 小时K线”。
    two_hour_key = (bars_30m['close'].index + pd.Timedelta(hours=1)).ceil('2h') - pd.Timedelta(hours=1)
    bars_2h = {field: bars_30m[field].groupby(two_hour_key).agg(method).sort_index()
               for field, method in aggregation.items()}
    bars_30m['atr'] = atr_by_variety(bars_30m['high'], bars_30m['low'], bars_30m['close'])
    bars_2h['atr'] = atr_by_variety(bars_2h['high'], bars_2h['low'], bars_2h['close'])

    trade_dates = pd.Series(map_trade_dates(bars_30m['close'].index, calendar),
                           index=bars_30m['close'].index, name='trade_date')
    # 每个交易日的收盘价：取这个品种那天最后一根有价格的 30 分钟K线的收盘。按交易日分，不按日历日分。
    daily_close = bars_30m['close'].groupby(trade_dates).last().sort_index()
    # “日ATR”：最高、最低、收盘都塞同一个收盘价进去，所以算出来就是“每天收盘变了多少”的平均。
    daily_atr = atr_by_variety(daily_close, daily_close, daily_close)
    daily_ma = daily_close.apply(lambda prices: prices.rolling(60).mean())

    # 每天该拿哪两个合约、品种够不够热闹，这两张表都是以前算好存起来的。
    # 合约那张已经往后挪过一天了，这里不能再挪，也不能改合约名字。
    maps = read_pickle('main2_day.pkl')
    main_contracts = maps['main'].reindex(columns=list(pool))
    second_contracts = maps['second'].reindex(columns=list(pool))
    liquidity = read_pickle('liquidity_mask.pkl').reindex(columns=list(pool))

    # 真实合约的每分钟价格。文件里只存了一部分合约、一部分日子，不是全部。
    contracts_1m = read_pickle('con1m_day.pkl')
    lower_to_variety = {v.lower(): v for v in pool}
    contract_bars = {}
    for symbol in list(contracts_1m):
        source = contracts_1m.pop(symbol)  # 拿出来一个处理一个，处理完就扔掉，省内存。
        prefix = re.match(r'[A-Za-z]+', symbol).group().lower()
        if prefix not in lower_to_variety:
            continue
        variety = lower_to_variety[prefix]
        mask = ((source.index >= first_time) & (source.index < last_time)
                & session_mask(source.index, variety))
        source = source.loc[mask]
        if source.empty:
            continue
        # 和指数一样切成错开 δ 分钟的 30 分钟K线。合约的持仓量这里用不到。
        sampled = source.resample('30min', closed='right', label='right',
                                  offset=offset).agg(aggregation)
        sampled.index = sampled.index - offset
        contract_bars[symbol] = sampled.loc[~sampled.isna().all(axis=1)]
    del contracts_1m, source, sampled

    # con15 这个名字里的 15 是老名字，里面这里只用到“每个合约每天的收盘价”。
    daily_contracts = read_pickle('con15.pkl')['daily']
    daily_contracts = daily_contracts.loc[daily_contracts['variety'].isin(pool)]
    daily_contract_close = {
        (symbol, pd.Timestamp(day)): float(close)
        for symbol, day, close in zip(daily_contracts['symbol'], daily_contracts['trade_date'],
                                      daily_contracts['close'])
    }

    # 涨停价和跌停价：按“哪个合约、哪一天”来查。查不到的留空，后面按老规矩不拦。
    limits_frame = read_pickle('limits_day.pkl').drop_duplicates(['symbol', 'trade_date'])
    wanted_symbols = set(daily_contracts['symbol']) | set(contract_bars)
    limits_frame = limits_frame.loc[limits_frame['symbol'].isin(wanted_symbols)]
    limits = {(str(symbol), pd.Timestamp(day).normalize()): (float(up), float(down))
              for symbol, day, up, down in limits_frame[
                  ['symbol', 'trade_date', 'up_limit', 'down_limit']].itertuples(index=False, name=None)}

    # 每个合约每天离到期还剩几天。先整理成“合约名 → 每天剩几天”，后面直接查。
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
