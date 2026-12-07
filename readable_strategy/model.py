"""这里决定“什么时候算有趋势”“什么时候适合买”，并且每年教一次两个小模型。

读的顺序：build_features（算数字）→ build_entry_labels（给历史打对错）
→ train_year（每年学一次）→ predict_entry（今年哪些时刻可以买）。
这个文件只出主意，不真的买卖，也不算赚了多少钱。

为了和老策略的结果一模一样，下面这几处“看起来怪怪的”地方故意没改：
1. 找趋势时从 20 天试到 120 天，用的是第一个合格的，也就是最短的那个。
2. 给入场打对错时，是在一整段趋势里排名，排完才按年份切开去学。
3. 做空时，“最多赚多少”“最多亏多少”还用的是做多的那套最高价、最低价，没有调换过来。
4. 危险模型里的 move_2h/6h/12h，其实是往回看 2、6、12 根 2 小时K线，不是 2、6、12 个小时。
5. 危险模型练习时假装拿着的仓位，只在“没趋势了”才放下，不管止损和连跌三天。
这些只是为了和老结果对得上，不代表这样做就一定是对的。
"""

from dataclasses import dataclass
from typing import Optional, Union

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from .market import MarketData
from .settings import DANGER_FEATURES, ENTRY_FEATURES, Settings


ROOT_MIN_PERIOD = 20                 # 看日线趋势时，最少往回看 20 天。
ROOT_MAX_PERIOD = 120                # 最多往回看 120 天。
ROOT_EFFICIENCY_THRESHOLD = 0.5       # 走势至少要有一半是“直着走”的，才算有趋势。
PULLBACK_PERIOD = 20                 # 算“往回退了多少”时，看最近 20 根 2 小时K线。
LOCAL_EFFICIENCY_PERIOD = 20          # 算“最近走得直不直”时，也看最近 20 根 2 小时K线。
MOVE_PERIOD = 6                      # 算“最近往前走了几步”时，看最近 6 根 2 小时K线。
LABEL_HORIZON = 12                   # 给历史打对错时，往后看 12 根 2 小时K线发生了什么。


@dataclass
class Features:
    """算好的一大堆数字，按品种放好，后面学习和交易都从这里拿。"""

    # 每天有没有趋势。里面四张表，一行一天、一列一个品种：
    # valid=今天有没有趋势；dstar=要往回看几天才看出趋势（没趋势就是空的）；
    # er=那段走势有多直；dir=往哪边走，+1 往上（做多）、-1 往下（做空）、0 没方向。
    root: dict[str, pd.DataFrame]

    # 每一“段”趋势的编号和年龄，也是一行一天、一列一个品种。
    # ep_id=这是这个品种的第几段趋势，没趋势时写 -1；root_age=这段趋势走了几天，第一天是 0。
    # 方向变了、或者断了一天又回来，都算新的一段。后面用它限制“同一段最多买几次”。
    episodes: dict[str, pd.DataFrame]

    # 品种 → 这个品种每根 2 小时K线上的 7 个入场数字，外加一列 _dir（往哪边走）。
    # _dir 只用来决定做多还是做空，不喂给模型。来自日线的数字都已经挪了一天，只用昨天的。
    # 空的格子一般是刚开始数据还不够，指标还在“热身”。
    entry: dict[str, pd.DataFrame]

    # 品种 → 同一根 2 小时K线上，描述行情的 8 个数字。这里没有“我买在多少钱、赚了多少”。
    # 交易时再把“手里这笔仓位怎么样”的 5 个数字拼上，凑成危险模型要的 13 个数字。
    danger_context: dict[str, pd.DataFrame]


@dataclass
class EntryBag:
    """一群小树一起投票：每棵树各说一个概率，最后取平均。

    每棵树都是从同一堆练习题里随机抽题（可以重复抽到同一题）来学的，
    所以每棵树想法略有不同，平均以后更稳。树和树之间不互相纠错。
    """

    # 一起投票的小树们，默认 30 棵，每棵最多问 3 层问题。
    # 第几棵树就用第几号骰子种子，方便每次跑出一样的结果。
    trees: list[DecisionTreeClassifier]

    def predict_proba(self, values: np.ndarray) -> np.ndarray:
        # 每棵树都说一下“是坏的概率、是好的概率”，然后大家取平均。
        return np.mean([tree.predict_proba(values) for tree in self.trees], axis=0)

    @property
    def feature_importances_(self) -> np.ndarray:
        # 每个数字对做决定有多重要，也是所有树取平均。留着给研究用。
        return np.mean([tree.feature_importances_ for tree in self.trees], axis=0)


EntryModel = Union[DecisionTreeClassifier, EntryBag]


@dataclass
class YearModel:
    """某一年要用的全部模型。在这一年开始之前就学好、定好，这一年里不再改。"""

    # 这套模型拿去交易哪一年，比如 2026。不是“从哪年开始学”。
    year: int

    # 入场模型：一棵小树，或者一群小树（EntryBag）。它回答“现在这个时刻，是不是一个好的买点”，给出概率。
    # 能学的题目少于 50 道时就不学了，写 None，这一年就不买。
    entry_model: Optional[EntryModel]

    # 入场门槛：概率至少要到这么高才考虑买。
    # 定法：拿前一年里“真正是好买点”的那些时刻，看模型给它们打的分，取中间那个分数。找不到就用 0.5。
    # 过了门槛也不一定买，还要有方向、品种够热闹、还有空位等等。
    entry_threshold: float

    # 危险模型：一棵小树。它回答“手里这笔仓位，接下来是不是要把赚的钱吐回去了”，给出概率。
    # 用这个概率决定止损放多近。入场模型没学成时它也是 None。
    danger_model: Optional[DecisionTreeClassifier]

    # 学习时的记录：tr_start/tr_end 是学习用的时间段，validation_start/validation_end 是定门槛用的时间段，
    # 都是包含开头、不包含结尾；n_train 是入场模型做了多少道题，danger_n 是危险模型做了多少道题。
    # thr 只是保留 3 位小数给人看的门槛，真正用的是上面的 entry_threshold。
    training_info: dict


def efficiency_ratio(close: Union[pd.Series, pd.DataFrame], period: int):
    """算一段走势有多“直”：从头到尾真正走出去多远 ÷ 一路上来回一共走了多远。

    比如往前走 10 步、每步都往前，就是 10÷10=1，很直；
    前进 5 步、后退 5 步、再前进 5 步，走出去 5 步、一共走了 15 步，就是 5÷15≈0.33，很乱。
    """
    displacement = (close - close.shift(period - 1)).abs()  # period 个收盘价之间只有 period-1 段路。
    distance = close.diff().abs().rolling(period - 1).sum()
    return displacement / distance.replace(0, np.nan)        # 一步都没动的话，没法算，留空。


def build_features(data: MarketData) -> Features:
    """用已经走完的K线，算出“每天有没有趋势”，以及每个品种每根 2 小时K线上的那些数字。"""
    daily = data.daily_close                                 # 一行一天，一列一个品种。
    best_period = pd.DataFrame(np.nan, index=daily.index, columns=daily.columns)
    best_efficiency = best_period.copy()
    direction = pd.DataFrame(0.0, index=daily.index, columns=daily.columns)

    # 从往回看 20 天开始试，21 天、22 天……一直试到 120 天。
    # 只要某个天数下走势够直（≥0.5），今天就算有趋势，并记下这个天数。
    for period in range(ROOT_MIN_PERIOD, ROOT_MAX_PERIOD + 1):
        efficiency = efficiency_ratio(daily, period)         # 用这么多天算一下走得直不直。
        displacement = daily - daily.shift(period - 1)
        qualified = (efficiency >= ROOT_EFFICIENCY_THRESHOLD) & displacement.notna()
        first_match = qualified & best_period.isna()          # 已经找到的就不再换，所以留下的是最短的那个。
        best_period = best_period.mask(first_match, float(period))
        best_efficiency = best_efficiency.mask(first_match, efficiency)
        direction = direction.mask(first_match, np.sign(displacement))

    valid = best_period.notna()                              # 一个都不合格：今天没趋势，方向是 0。
    root = {'valid': valid, 'dstar': best_period, 'er': best_efficiency, 'dir': direction}
    episode_ids = pd.DataFrame(-1, index=daily.index, columns=daily.columns)
    episode_ages = pd.DataFrame(0, index=daily.index, columns=daily.columns)

    # 给每一段趋势编号，就像给一次次“出门散步”编号：
    # 昨天在走、今天还往同一个方向走 → 同一次散步，走的天数加 1；
    # 昨天没走、或者今天掉头了 → 新的一次散步，编号加 1，天数从 0 开始；
    # 今天没在走 → 写 -1。
    for variety in daily.columns:
        episode_number = 0                                  # 每个品种自己从 1 开始编号，互不相干。
        current_episode, age = -1, 0
        previous_valid, previous_direction = False, 0.0
        for trade_date in daily.index:
            today_valid = bool(valid.at[trade_date, variety])
            today_direction = float(direction.at[trade_date, variety])
            if today_valid:
                if current_episode >= 0 and previous_valid and today_direction == previous_direction:
                    age += 1                                # 昨天也在走、方向没变：同一段，多走了一天。
                else:
                    episode_number += 1                     # 掉头了，或者断了又回来：算新的一段。
                    current_episode, age = episode_number, 0
            else:
                current_episode, age = -1, 0                 # 今天没趋势，这一段就结束了。
            episode_ids.at[trade_date, variety] = current_episode
            episode_ages.at[trade_date, variety] = age
            previous_valid, previous_direction = today_valid, today_direction

    episodes = {'ep_id': episode_ids, 'root_age': episode_ages}
    index_2h = data.bars_2h['close'].index
    trade_dates_2h = data.trade_date_of(index_2h)              # 晚上的K线算第二天，所以要查日历。

    # 日线的数字要等那天收盘才知道，所以先往后挪一天（shift(1)），今天的K线只用昨天的数字；
    # 然后再按“这根K线属于哪个交易日”抄到每根 2 小时K线上。
    daily_sources = {
        'root_age': episode_ages.astype(float),
        'lag_dstar': best_period,
        'lag_root_er': best_efficiency,
        '_dir': direction,
        'ma_deviation': (data.daily_ma - daily) / data.daily_atr,
    }
    broadcast = {}
    for name, source in daily_sources.items():
        values = source.shift(1).reindex(trade_dates_2h)
        values.index = index_2h                              # 抄完后把行名换回K线的时间，一行对一行。
        broadcast[name] = values

    entry, danger_context = {}, {}
    for variety in data.pool:
        close = data.bars_2h['close'][variety].dropna()        # 只用这个品种自己开市的K线，别人的空格子不算。
        own_index = close.index
        high = data.bars_2h['high'][variety].reindex(own_index)
        low = data.bars_2h['low'][variety].reindex(own_index)
        atr = data.bars_2h['atr'][variety].reindex(own_index)
        own_direction = broadcast['_dir'][variety].reindex(own_index)
        recent_high = high.rolling(PULLBACK_PERIOD, min_periods=1).max()
        recent_low = low.rolling(PULLBACK_PERIOD, min_periods=1).min()
        # 做多时“最好的位置”是最近的最高点，做空时是最近的最低点。
        trend_extreme = recent_high.where(own_direction.values == 1, recent_low)
        local_efficiency = efficiency_ratio(close, LOCAL_EFFICIENCY_PERIOD)

        # 下面这些数字都乘了方向：顺着趋势就是正数，逆着就是负数；再除以 ATR，变成“走了几步”。
        frame = pd.DataFrame(index=own_index)
        frame['root_age'] = broadcast['root_age'][variety].reindex(own_index)
        frame['lag_dstar'] = broadcast['lag_dstar'][variety].reindex(own_index)
        frame['lag_root_er'] = broadcast['lag_root_er'][variety].reindex(own_index)
        frame['aligned_ma_dev'] = broadcast['ma_deviation'][variety].reindex(own_index) * own_direction
        frame['pullback'] = (trend_extreme - close) * own_direction / atr
        frame['er'] = local_efficiency
        frame['move'] = own_direction * (close - close.shift(MOVE_PERIOD)) / atr
        frame['_dir'] = own_direction                        # 只用来决定做多还是做空，不喂给模型。
        entry[variety] = frame

        context = pd.DataFrame(index=own_index)
        for lag in (2, 6, 12):
            # 名字是老的；这里的 2、6、12 是“几根 2 小时K线”，不是“几个小时”。
            context[f'move_{lag}h'] = own_direction * (close - close.shift(lag)) / atr
        context['vol_ratio'] = atr / atr.rolling(24, min_periods=8).mean()
        context['root_age'] = frame['root_age']
        context['lag_dstar'] = frame['lag_dstar']
        context['lag_root_er'] = frame['lag_root_er']
        context['local_er'] = frame['er']
        danger_context[variety] = context

    return Features(root, episodes, entry, danger_context)


def build_entry_labels(data: MarketData, features: Features) -> pd.DataFrame:
    """给历史上每根 2 小时K线打“对错”：如果在这里买，是不是这一段趋势里最好的那批买点之一。

    做法：看接下来 12 根K线，算一个“好不好”的分数；同一段趋势里排个名，
    前 20% 记 1（好买点），后 20% 记 0（坏买点），中间的不要。
    这些答案要用到“将来”的价格，所以只能在历史上做，拿来当练习题的答案。
    """
    labels = {}
    for variety in data.pool:
        close = data.bars_2h['close'][variety].dropna()
        high = data.bars_2h['high'][variety].reindex(close.index)
        low = data.bars_2h['low'][variety].reindex(close.index)
        atr = data.bars_2h['atr'][variety].reindex(close.index)
        direction = features.entry[variety]['_dir']
        favorable = pd.Series(np.nan, index=close.index)
        adverse = pd.Series(np.nan, index=close.index)

        # 一根一根往后看，记下“最多能赚多少”和“最多要扛多少亏”。
        for step in range(1, LABEL_HORIZON + 1):
            future_high = high.shift(-step) - close
            future_low = low.shift(-step) - close
            # 老规矩：做空也没有把最高价和最低价对调。
            favorable = (future_high * direction).combine(favorable, np.fmax)
            adverse = (future_low * direction).combine(adverse, np.fmin)
        # 分数 = 能赚的（正数）+ 要扛的亏（负数），用 ATR 当尺子。越大越好。
        quality = favorable / atr + adverse / atr

        trade_dates = data.trade_date_of(close.index)
        # 分组用“当天”是第几段趋势；而交易时用的是“昨天”的段号，两个别搞混。
        episode = pd.Series(features.episodes['ep_id'][variety].reindex(trade_dates).values,
                            index=close.index)
        labeled = pd.Series(np.nan, index=close.index)
        usable = quality.notna() & (episode.values >= 0) & direction.notna().values
        group = pd.DataFrame({'quality': quality[usable], 'episode': episode[usable]})
        if len(group):
            # 同一段趋势里排名：排在最后 20% 的记 0，最前 20% 的记 1，中间的留空不用。
            percentile = group.groupby('episode')['quality'].rank(pct=True)
            labeled[usable] = np.where(percentile <= 0.2, 0.0,
                                       np.where(percentile >= 0.8, 1.0, np.nan))
        labels[variety] = labeled
    return pd.DataFrame(labels)


def _entry_probabilities(features: Features, model: EntryModel) -> dict[str, pd.Series]:
    """让入场模型给每根K线打分。定门槛、做危险模型的练习题、真正交易，用的都是这同一份分数。"""
    probabilities = {}
    for variety, frame in features.entry.items():
        usable = frame[list(ENTRY_FEATURES)].notna().all(axis=1)   # 7 个数字缺一个就不打分。
        probability = pd.Series(np.nan, index=frame.index)
        if usable.any():
            probability[usable] = model.predict_proba(frame.loc[usable, list(ENTRY_FEATURES)].values)[:, 1]
        probabilities[variety] = probability
    return probabilities


def collect_danger_samples(data: MarketData, features: Features,
                           probabilities: dict[str, pd.Series], threshold: float,
                           train_start: pd.Timestamp, train_end: pd.Timestamp):
    """给危险模型出练习题：假装按入场模型的意见拿着仓位，看每个时刻接下来会不会吐回利润。

    这只是“出题”，不是真的买卖：不下单，也不算账户里的钱。
    为了和老模型的练习题一模一样，假装的仓位只在“没趋势了”才放下；方向直接掉头时也不放下。
    """
    samples, targets = [], []
    for variety in data.pool:
        frame = features.entry[variety]
        context = features.danger_context[variety]
        close = data.bars_2h['close'][variety].dropna()
        high = data.bars_2h['high'][variety].reindex(close.index)
        low = data.bars_2h['low'][variety].reindex(close.index)
        atr_series = data.bars_2h['atr'][variety].reindex(close.index)
        gate = (probabilities[variety] >= threshold).fillna(False)   # 入场模型的分数过没过门槛。
        in_position = False
        entry_price = favorable = adverse = 0.0
        holding_bars = 0

        for row, timestamp in enumerate(close.index):
            if timestamp >= train_end:
                break                                       # 到了要交易的那一年就停，那一年的事不能拿来学。
            if row + LABEL_HORIZON < len(close) and close.index[row + LABEL_HORIZON] >= train_end:
                break                                       # 往后看的 12 根会跑进交易年的，也不要。
            if not in_position:
                direction = frame['_dir'].iloc[row]
                if bool(gate.iloc[row]) and np.isfinite(direction) and direction != 0:
                    in_position = True
                    entry_price = float(close.iloc[row])    # 假装就按这根K线的收盘价买进。
                    favorable = adverse = 0.0
                    holding_bars = 0
                continue                                    # 刚买的那一根不出题。

            raw_direction = frame['_dir'].iloc[row]
            direction = float(raw_direction) if np.isfinite(raw_direction) else 0.0
            if direction == 0:
                in_position = False                         # 没趋势了，假装的仓位放下。
                continue
            current_profit = direction * (float(close.iloc[row]) - entry_price)    # 现在赚了多少。
            favorable = max(favorable, direction * (float(high.iloc[row]) - entry_price))  # 最多赚到过多少。
            adverse = min(adverse, direction * (float(low.iloc[row]) - entry_price))       # 最多亏到过多少。
            holding_bars += 1
            atr = float(atr_series.iloc[row])
            # 两条线比赛，看接下来谁先被碰到：
            # 好线 = 比最多赚到过的再多赚 1 个 ATR；
            # 危险线 = 从最多赚到过的往回吐 1 个 ATR 或者吐掉一半利润（哪个多算哪个）。
            favorable_threshold = favorable + atr
            danger_threshold = favorable - max(atr, 0.5 * favorable)

            label = np.nan
            future_high = high.iloc[row + 1:row + 1 + LABEL_HORIZON]
            future_low = low.iloc[row + 1:row + 1 + LABEL_HORIZON]
            for step in range(len(future_high)):
                reached_favorable = direction * (float(future_high.iloc[step]) - entry_price) >= favorable_threshold
                reached_danger = direction * (float(future_low.iloc[step]) - entry_price) <= danger_threshold
                if reached_danger:
                    label = 1.0                             # 危险线先碰到：记 1。同一根两条都碰到，也算危险。
                    break
                if reached_favorable:
                    label = 0.0                             # 好线先碰到：记 0。
                    break
            # 12 根里两条线都没碰到，这道题就不要了。

            if np.isfinite(label) and timestamp >= train_start:
                values = danger_vector(current_profit, favorable, adverse, holding_bars,
                                       atr, context.loc[timestamp])
                if values is not None:
                    samples.append(values)
                    targets.append(label)

    if not samples:
        raise RuntimeError('Danger 训练样本为空')
    return np.asarray(samples), np.asarray(targets)


def train_year(data: MarketData, features: Features, year: int, settings: Settings) -> YearModel:
    """为某一年学一套模型。只学这一年的，学哪些年由调用的人决定，这里不做历史模拟交易。

    以交易 2026 年为例（默认学两年）：
    - 入场模型用 2023、2024 两年来学；
    - 用 2025 年来定入场门槛；
    - 危险模型用 2023～2025 三年来学；
    - 2026 年只用，不学。
    """
    training_start = pd.Timestamp(f'{year - 1 - settings.train_years}-01-01')
    training_end = pd.Timestamp(f'{year - 1}-01-01')
    validation_end = pd.Timestamp(f'{year}-01-01')
    labels = build_entry_labels(data, features)               # 先把所有历史都打好对错，老代码就是这个顺序。
    sample_features, sample_labels = [], []
    info = {'tr_start': str(training_start), 'tr_end': str(training_end),
            'validation_start': str(training_end), 'validation_end': str(validation_end)}

    # 把所有品种的练习题收集到一起。一道题 = 7 个数字 + 一个对错答案。
    for variety, frame in features.entry.items():
        target = labels[variety].reindex(frame.index)
        label_end = pd.Series(frame.index, index=frame.index).shift(-LABEL_HORIZON)
        usable = target.notna() & frame[list(ENTRY_FEATURES)].notna().all(axis=1)
        usable &= (frame.index >= training_start) & (frame.index < training_end)
        usable &= label_end < training_end                  # 往后看的第 12 根也得在学习时间段里面，不然就偷看了。
        if usable.any():
            sample_features.append(frame.loc[usable, list(ENTRY_FEATURES)].values)
            sample_labels.append(target[usable].values)

    sample_count = sum(len(values) for values in sample_labels)
    info['n_train'] = sample_count
    if sample_count < 50:
        info.update(thr=0.5, danger_n=0)
        return YearModel(year, None, 0.5, None, info)          # 题太少学不好，这一年就不买。

    x = np.vstack(sample_features)                          # 所有品种的题放在一起，只学一个模型。
    y = np.concatenate(sample_labels)
    # 每片叶子（树最后的结论）至少要有这么多道题撑着，防止树死记硬背。
    minimum_leaf = max(30, sample_count // 200)
    if settings.entry_bag <= 1:
        entry_model = DecisionTreeClassifier(max_depth=3, min_samples_leaf=minimum_leaf,
                                             random_state=0).fit(x, y)
    else:
        random = np.random.RandomState(settings.bag_seed)
        trees = []
        for tree_number in range(settings.entry_bag):
            # 每棵树随机抽同样多道题来学，可以重复抽到同一道。
            sample_rows = random.randint(0, sample_count, sample_count)
            tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=minimum_leaf,
                                          random_state=tree_number)
            trees.append(tree.fit(x[sample_rows], y[sample_rows]))
        entry_model = EntryBag(trees)

    # 定门槛：用学好的模型给第二年（定门槛那一年）打分，
    # 只看其中真正是好买点的那些，把它们的分数排好，取正中间那个当门槛。
    probabilities = _entry_probabilities(features, entry_model)
    validation = []
    for variety, frame in features.entry.items():
        target = labels[variety].reindex(frame.index)
        label_end = pd.Series(frame.index, index=frame.index).shift(-LABEL_HORIZON)
        usable = target.notna() & (frame.index >= training_end) & (frame.index < validation_end)
        usable &= label_end < validation_end                # 同样不能偷看到交易那一年。
        if usable.any():
            validation.append(pd.DataFrame({'probability': probabilities[variety][usable],
                                            'target': target[usable]}))
    threshold = 0.5
    if validation:
        validation_samples = pd.concat(validation)
        good_probabilities = validation_samples.loc[validation_samples.target == 1, 'probability']
        if len(good_probabilities):
            threshold = float(np.nanmedian(good_probabilities))

    # 危险模型：用同一个门槛，在三年里出练习题，然后学一棵树。这里不管品种热不热闹。
    danger_x, danger_y = collect_danger_samples(data, features, probabilities, threshold,
                                               training_start, validation_end)
    danger_model = DecisionTreeClassifier(max_depth=3,
                                          min_samples_leaf=max(30, len(danger_x) // 200),
                                          random_state=0).fit(danger_x, danger_y)
    info.update(thr=round(threshold, 3), danger_n=len(danger_x))
    return YearModel(year, entry_model, threshold, danger_model, info)


def predict_entry(data: MarketData, features: Features, model: YearModel) -> dict[str, pd.DataFrame]:
    """说出今年每个品种在哪些 2 小时K线上“可以考虑买”。只在 2 小时K线收盘那一刻有效，不往后延续。"""
    year_start = pd.Timestamp(f'{model.year}-01-01')
    year_end = pd.Timestamp(f'{model.year + 1}-01-01')
    probabilities = (_entry_probabilities(features, model.entry_model)
                     if model.entry_model is not None else {})
    result = {}
    previous_liquidity = data.liquidity.shift(1)              # 品种热不热闹，也只看昨天的。
    previous_episode = features.episodes['ep_id'].shift(1)     # 第几段趋势，也用昨天的，和方向保持一致。
    for variety, frame in features.entry.items():
        own_index = frame.index[(frame.index >= year_start) & (frame.index < year_end)]
        trade_dates = data.trade_date_of(own_index)
        probability = (probabilities[variety].reindex(own_index) if probabilities
                       else pd.Series(np.nan, index=own_index))
        direction = frame['_dir'].reindex(own_index)
        liquid = (previous_liquidity[variety].reindex(trade_dates).fillna(False).astype(bool).values
                  if variety in previous_liquidity else np.zeros(len(own_index), dtype=bool))
        # 能不能考虑买：分数过门槛 + 昨天有方向 + 昨天品种够热闹，三样都要满足。
        eligible = (probability >= model.entry_threshold) & direction.notna() & (direction != 0) & liquid
        result[variety] = pd.DataFrame({
            'probability': probability,
            'eligible': eligible.fillna(False),
            'direction': direction,
            'move': frame['move'].reindex(own_index),
            'episode': previous_episode[variety].reindex(trade_dates).values,
        }, index=own_index)
    return result


def danger_vector(cur: float, mfe: float, mae: float, hold: int, atr: float,
                  context: pd.Series) -> Optional[list[float]]:
    """把“手里这笔仓位怎么样”的 5 个数字和“行情怎么样”的 8 个数字，按顺序排成 13 个数字。

    cur=现在赚了多少，mfe=最多赚到过多少，mae=最多亏到过多少（负数），hold=拿了几根 2 小时K线，
    atr=现在一根K线大概晃多大，用来当尺子。
    """
    position_values = {'retracement': (mfe - cur) / atr, 'mfe_atr': mfe / atr,
                       'current_profit_atr': cur / atr, 'mae_atr': -mae / atr,
                       'age_2h': float(hold)}
    values = []
    for name in DANGER_FEATURES:
        value = position_values[name] if name in position_values else float(context[name])
        if not np.isfinite(value):
            return None                                      # 有数字还没算出来（还在热身），就先不判断。
        values.append(value)
    return values
