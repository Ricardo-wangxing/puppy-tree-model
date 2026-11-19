"""趋势环境、训练标签、年度模型与每个品种的入场资格。

阅读顺序：build_features → build_entry_labels → train_year → predict_entry。
本文件只生成模型和决策输入，没有成交回放、资金记账或绩效统计。

为保留旧策略的实际行为，下列容易被误读的规则刻意没有顺手修改：
1. Root 从 20 到 120 扫描，取第一个合格周期，即最小合格周期。
2. Entry 标签在完整 Episode 内排名，再按年度训练窗口筛选。
3. Entry 和 Danger 的空头标签仍使用 high 为有利端、low 为不利端。
4. Danger 的 move_2h/6h/12h 实际回看 2/6/12 根 2h bar。
5. Danger 的训练持仓只在方向归零时重置，不使用执行层的止损或 Rev2。
这些是兼容旧实现的语义说明，不代表上述规则已通过独立方法学验证。
"""

from dataclasses import dataclass
from typing import Optional, Union

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from .market import MarketData
from .settings import DANGER_FEATURES, ENTRY_FEATURES, Settings


ROOT_MIN_PERIOD = 20                 # 日线趋势识别的最短观察窗口。
ROOT_MAX_PERIOD = 120                # 日线趋势识别的最长观察窗口。
ROOT_EFFICIENCY_THRESHOLD = 0.5       # 净位移至少达到路径总长度的一半。
PULLBACK_PERIOD = 20                 # 回撤特征观察过去 20 根 2h bar。
LOCAL_EFFICIENCY_PERIOD = 20          # 局部路径效率也观察 20 根 2h bar。
MOVE_PERIOD = 6                      # 顺势位移观察 6 根 2h bar。
LABEL_HORIZON = 12                   # 标签观察随后最多 12 根 2h bar。


@dataclass
class Features:
    """同一条采样腿的日线状态、入场特征和风险上下文。"""

    # 日线趋势状态：每个键对应一张“交易日×品种”的表。
    # valid=趋势是否有效；dstar=最小合格回看周期（日收盘根数，未找到时NaN）；
    # er=该周期的路径效率；dir=净位移方向，+1做多、-1做空、0无趋势。
    root: dict[str, pd.DataFrame]

    # 趋势段状态，同样按交易日和品种排列。
    # ep_id=品种内独立递增的趋势段编号，无效时为-1；root_age=该段持续交易日数，
    # 新段第一天为0。方向翻转或失效后恢复都会开启新段，用于入场次数约束。
    episodes: dict[str, pd.DataFrame]

    # 品种代码→该品种自身有效2h时间轴上的特征表。
    # 列为ENTRY_FEATURES的7项及内部列_dir；_dir用于多空判断，不送入Entry模型。
    # 日线来源的列已滞后一交易日；NaN通常表示指标尚未预热完成。
    entry: dict[str, pd.DataFrame]

    # 品种代码→同一2h轴上的8维市场环境表，不包含具体持仓的入场价和盈亏状态。
    # 运行时与持仓的5维状态拼成Danger的13维输入；字段顺序见DANGER_FEATURES。
    danger_context: dict[str, pd.DataFrame]


@dataclass
class EntryBag:
    """将多棵浅决策树的概率平均；这是装袋，不是树之间依次修正误差。"""

    # 在同一训练样本集上分别自助采样拟合的浅树，默认30棵、每棵最大深度3。
    # 预测取各树概率的算术平均；列表顺序对应各树训练时使用的编号随机种子。
    trees: list[DecisionTreeClassifier]

    def predict_proba(self, values: np.ndarray) -> np.ndarray:
        # 与旧实现一致，平均完整的两类概率数组。
        return np.mean([tree.predict_proba(values) for tree in self.trees], axis=0)

    @property
    def feature_importances_(self) -> np.ndarray:
        # 保留模型研究所需的重要性接口，不在此生成任何图表。
        return np.mean([tree.feature_importances_ for tree in self.trees], axis=0)


EntryModel = Union[DecisionTreeClassifier, EntryBag]


@dataclass
class YearModel:
    """测试年开始前就确定的 Entry、阈值和 Danger 模型。"""

    # 模型用于产生交易信号的目标年份，例如2026；不是训练数据起始年份。
    year: int

    # 入场分类器：单棵浅树或EntryBag装袋树，输出历史标签Good的预测概率。
    # 有效训练样本不足50时为None，predict_entry不会为该年生成可交易资格。
    entry_model: Optional[EntryModel]

    # Entry入场概率门槛，取验证年Good样本预测概率的中位数；无Good样本时为0.5。
    # 预测概率达到门槛只是必要条件，还须满足方向、流动性和执行状态约束。
    entry_threshold: float

    # 单棵Danger风险树，输出未来先发生回吐事件的概率，用于选择止损档位。
    # Entry样本不足、该年未训练时为None；Danger不使用Entry的装袋集成。
    danger_model: Optional[DecisionTreeClassifier]

    # 训练记录：tr_start/tr_end为训练区间，validation_start/validation_end为验证区间，
    # 均左闭右开；n_train是Entry样本数，danger_n是Danger样本数。
    # thr仅为保留3位小数的展示值，真实预测始终使用上面的entry_threshold。
    training_info: dict


def efficiency_ratio(close: Union[pd.Series, pd.DataFrame], period: int):
    """ER = 窗口首尾净位移 / 窗口内逐根位移绝对值之和。"""
    displacement = (close - close.shift(period - 1)).abs()  # D 个收盘价之间有 D-1 段变化。
    distance = close.diff().abs().rolling(period - 1).sum()
    return displacement / distance.replace(0, np.nan)        # 完全不动的窗口没有可定义的 ER。


def build_features(data: MarketData) -> Features:
    """由已完成 K 线生成日线趋势状态及每个品种自身的 2h 特征。"""
    daily = data.daily_close                                 # 行是交易日，列是品种。
    best_period = pd.DataFrame(np.nan, index=daily.index, columns=daily.columns)
    best_efficiency = best_period.copy()
    direction = pd.DataFrame(0.0, index=daily.index, columns=daily.columns)

    for period in range(ROOT_MIN_PERIOD, ROOT_MAX_PERIOD + 1):
        efficiency = efficiency_ratio(daily, period)         # 每个候选窗口单独计算路径效率。
        displacement = daily - daily.shift(period - 1)
        qualified = (efficiency >= ROOT_EFFICIENCY_THRESHOLD) & displacement.notna()
        first_match = qualified & best_period.isna()          # 已找到的短窗口不会被长窗口覆盖。
        best_period = best_period.mask(first_match, float(period))
        best_efficiency = best_efficiency.mask(first_match, efficiency)
        direction = direction.mask(first_match, np.sign(displacement))

    valid = best_period.notna()                              # 没找到合格窗口：Root 无效、方向为 0。
    root = {'valid': valid, 'dstar': best_period, 'er': best_efficiency, 'dir': direction}
    episode_ids = pd.DataFrame(-1, index=daily.index, columns=daily.columns)
    episode_ages = pd.DataFrame(0, index=daily.index, columns=daily.columns)

    for variety in daily.columns:
        episode_number = 0                                  # 每个品种独立编号，不跨品种共享趋势段。
        current_episode, age = -1, 0
        previous_valid, previous_direction = False, 0.0
        for trade_date in daily.index:
            today_valid = bool(valid.at[trade_date, variety])
            today_direction = float(direction.at[trade_date, variety])
            if today_valid:
                if current_episode >= 0 and previous_valid and today_direction == previous_direction:
                    age += 1                                # 连续有效、方向一致，延续同一段趋势。
                else:
                    episode_number += 1                     # 方向翻转或失效后恢复，都建立新 Episode。
                    current_episode, age = episode_number, 0
            else:
                current_episode, age = -1, 0                 # 无趋势时不保留原 Episode 的有效状态。
            episode_ids.at[trade_date, variety] = current_episode
            episode_ages.at[trade_date, variety] = age
            previous_valid, previous_direction = today_valid, today_direction

    episodes = {'ep_id': episode_ids, 'root_age': episode_ages}
    index_2h = data.bars_2h['close'].index
    trade_dates_2h = data.trade_date_of(index_2h)              # 夜盘的自然日与所属交易日可能不同。

    # 所有日频入场特征只用前一个已完成交易日；先 shift，再广播到 2h。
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
        values.index = index_2h                              # 映射后恢复 K 线时间戳，保持特征逐行对齐。
        broadcast[name] = values

    entry, danger_context = {}, {}
    for variety in data.pool:
        close = data.bars_2h['close'][variety].dropna()        # 按自身实际 bar 计算，避免其他品种的空洞。
        own_index = close.index
        high = data.bars_2h['high'][variety].reindex(own_index)
        low = data.bars_2h['low'][variety].reindex(own_index)
        atr = data.bars_2h['atr'][variety].reindex(own_index)
        own_direction = broadcast['_dir'][variety].reindex(own_index)
        recent_high = high.rolling(PULLBACK_PERIOD, min_periods=1).max()
        recent_low = low.rolling(PULLBACK_PERIOD, min_periods=1).min()
        trend_extreme = recent_high.where(own_direction.values == 1, recent_low)
        local_efficiency = efficiency_ratio(close, LOCAL_EFFICIENCY_PERIOD)

        frame = pd.DataFrame(index=own_index)
        frame['root_age'] = broadcast['root_age'][variety].reindex(own_index)
        frame['lag_dstar'] = broadcast['lag_dstar'][variety].reindex(own_index)
        frame['lag_root_er'] = broadcast['lag_root_er'][variety].reindex(own_index)
        frame['aligned_ma_dev'] = broadcast['ma_deviation'][variety].reindex(own_index) * own_direction
        frame['pullback'] = (trend_extreme - close) * own_direction / atr
        frame['er'] = local_efficiency
        frame['move'] = own_direction * (close - close.shift(MOVE_PERIOD)) / atr
        frame['_dir'] = own_direction                        # 用于决定多空；不作为 Entry 树的第八个特征。
        entry[variety] = frame

        context = pd.DataFrame(index=own_index)
        for lag in (2, 6, 12):
            # 沿用旧字段名；这里的 lag 是 2h bar 根数，而不是小时数。
            context[f'move_{lag}h'] = own_direction * (close - close.shift(lag)) / atr
        context['vol_ratio'] = atr / atr.rolling(24, min_periods=8).mean()
        context['root_age'] = frame['root_age']
        context['lag_dstar'] = frame['lag_dstar']
        context['lag_root_er'] = frame['lag_root_er']
        context['local_er'] = frame['er']
        danger_context[variety] = context

    return Features(root, episodes, entry, danger_context)


def build_entry_labels(data: MarketData, features: Features) -> pd.DataFrame:
    """将完整 Episode 内 quality 排名前后 20% 的历史状态标成 Good / Bad。"""
    labels = {}
    for variety in data.pool:
        close = data.bars_2h['close'][variety].dropna()
        high = data.bars_2h['high'][variety].reindex(close.index)
        low = data.bars_2h['low'][variety].reindex(close.index)
        atr = data.bars_2h['atr'][variety].reindex(close.index)
        direction = features.entry[variety]['_dir']
        favorable = pd.Series(np.nan, index=close.index)
        adverse = pd.Series(np.nan, index=close.index)

        for step in range(1, LABEL_HORIZON + 1):
            future_high = high.shift(-step) - close
            future_low = low.shift(-step) - close
            # 保留旧标签的高低价约定；空头也不交换 high / low。
            favorable = (future_high * direction).combine(favorable, np.fmax)
            adverse = (future_low * direction).combine(adverse, np.fmin)
        quality = favorable / atr + adverse / atr

        trade_dates = data.trade_date_of(close.index)
        # 标签分组使用当日 Episode；执行的 Episode 键则会使用前日值，两者不能混用。
        episode = pd.Series(features.episodes['ep_id'][variety].reindex(trade_dates).values,
                            index=close.index)
        labeled = pd.Series(np.nan, index=close.index)
        usable = quality.notna() & (episode.values >= 0) & direction.notna().values
        group = pd.DataFrame({'quality': quality[usable], 'episode': episode[usable]})
        if len(group):
            percentile = group.groupby('episode')['quality'].rank(pct=True)
            labeled[usable] = np.where(percentile <= 0.2, 0.0,
                                       np.where(percentile >= 0.8, 1.0, np.nan))
        labels[variety] = labeled
    return pd.DataFrame(labels)


def _entry_probabilities(features: Features, model: EntryModel) -> dict[str, pd.Series]:
    """同一套特征预测既用于验证阈值，也用于 Danger 采样与执行入场。"""
    probabilities = {}
    for variety, frame in features.entry.items():
        usable = frame[list(ENTRY_FEATURES)].notna().all(axis=1)
        probability = pd.Series(np.nan, index=frame.index)
        if usable.any():
            probability[usable] = model.predict_proba(frame.loc[usable, list(ENTRY_FEATURES)].values)[:, 1]
        probabilities[variety] = probability
    return probabilities


def collect_danger_samples(data: MarketData, features: Features,
                           probabilities: dict[str, pd.Series], threshold: float,
                           train_start: pd.Timestamp, train_end: pd.Timestamp):
    """用 Entry 命中的虚拟持仓状态，构造 Danger 的 13 维训练样本。

    这里的持仓递推是标签构造方法，不是成交回测：不下单、不计算收益账户。
    为保持旧模型训练样本不变，方向归零才清空虚拟持仓，非零翻向不平仓。
    """
    samples, targets = [], []
    for variety in data.pool:
        frame = features.entry[variety]
        context = features.danger_context[variety]
        close = data.bars_2h['close'][variety].dropna()
        high = data.bars_2h['high'][variety].reindex(close.index)
        low = data.bars_2h['low'][variety].reindex(close.index)
        atr_series = data.bars_2h['atr'][variety].reindex(close.index)
        gate = (probabilities[variety] >= threshold).fillna(False)
        in_position = False
        entry_price = favorable = adverse = 0.0
        holding_bars = 0

        for row, timestamp in enumerate(close.index):
            if timestamp >= train_end:
                break                                       # 测试年的状态不能进入 Danger 训练。
            if row + LABEL_HORIZON < len(close) and close.index[row + LABEL_HORIZON] >= train_end:
                break                                       # 剔除未来事件窗口跨入测试年的段尾样本。
            if not in_position:
                direction = frame['_dir'].iloc[row]
                if bool(gate.iloc[row]) and np.isfinite(direction) and direction != 0:
                    in_position = True
                    entry_price = float(close.iloc[row])    # 标签用当前 2h 收盘作虚拟入场价。
                    favorable = adverse = 0.0
                    holding_bars = 0
                continue                                    # 虚拟开仓当根不采集持仓状态。

            raw_direction = frame['_dir'].iloc[row]
            direction = float(raw_direction) if np.isfinite(raw_direction) else 0.0
            if direction == 0:
                in_position = False
                continue
            current_profit = direction * (float(close.iloc[row]) - entry_price)
            favorable = max(favorable, direction * (float(high.iloc[row]) - entry_price))
            adverse = min(adverse, direction * (float(low.iloc[row]) - entry_price))
            holding_bars += 1
            atr = float(atr_series.iloc[row])
            favorable_threshold = favorable + atr           # 从当前最大浮盈继续推进 1 ATR。
            danger_threshold = favorable - max(atr, 0.5 * favorable)

            label = np.nan
            future_high = high.iloc[row + 1:row + 1 + LABEL_HORIZON]
            future_low = low.iloc[row + 1:row + 1 + LABEL_HORIZON]
            for step in range(len(future_high)):
                reached_favorable = direction * (float(future_high.iloc[step]) - entry_price) >= favorable_threshold
                reached_danger = direction * (float(future_low.iloc[step]) - entry_price) <= danger_threshold
                if reached_danger:
                    label = 1.0                             # 同根同时触达时，旧实现优先记危险。
                    break
                if reached_favorable:
                    label = 0.0
                    break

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
    """训练一个目标年的模型；调用者决定训练哪些年，而非在此运行回测。"""
    training_start = pd.Timestamp(f'{year - 1 - settings.train_years}-01-01')
    training_end = pd.Timestamp(f'{year - 1}-01-01')
    validation_end = pd.Timestamp(f'{year}-01-01')
    labels = build_entry_labels(data, features)               # 保留先做完整 Episode 排名的旧顺序。
    sample_features, sample_labels = [], []
    info = {'tr_start': str(training_start), 'tr_end': str(training_end),
            'validation_start': str(training_end), 'validation_end': str(validation_end)}

    for variety, frame in features.entry.items():
        target = labels[variety].reindex(frame.index)
        label_end = pd.Series(frame.index, index=frame.index).shift(-LABEL_HORIZON)
        usable = target.notna() & frame[list(ENTRY_FEATURES)].notna().all(axis=1)
        usable &= (frame.index >= training_start) & (frame.index < training_end)
        usable &= label_end < training_end                  # 未来第 12 根 bar 必须仍在训练段内。
        if usable.any():
            sample_features.append(frame.loc[usable, list(ENTRY_FEATURES)].values)
            sample_labels.append(target[usable].values)

    sample_count = sum(len(values) for values in sample_labels)
    info['n_train'] = sample_count
    if sample_count < 50:
        info.update(thr=0.5, danger_n=0)
        return YearModel(year, None, 0.5, None, info)          # 训练不足时该年不发入场资格。

    x = np.vstack(sample_features)                          # 多品种样本合在一起拟合一个年度模型。
    y = np.concatenate(sample_labels)
    minimum_leaf = max(30, sample_count // 200)
    if settings.entry_bag <= 1:
        entry_model = DecisionTreeClassifier(max_depth=3, min_samples_leaf=minimum_leaf,
                                             random_state=0).fit(x, y)
    else:
        random = np.random.RandomState(settings.bag_seed)
        trees = []
        for tree_number in range(settings.entry_bag):
            sample_rows = random.randint(0, sample_count, sample_count)
            tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=minimum_leaf,
                                          random_state=tree_number)
            trees.append(tree.fit(x[sample_rows], y[sample_rows]))
        entry_model = EntryBag(trees)

    probabilities = _entry_probabilities(features, entry_model)
    validation = []
    for variety, frame in features.entry.items():
        target = labels[variety].reindex(frame.index)
        label_end = pd.Series(frame.index, index=frame.index).shift(-LABEL_HORIZON)
        usable = target.notna() & (frame.index >= training_end) & (frame.index < validation_end)
        usable &= label_end < validation_end                # 同样禁止验证标签跨入测试年。
        if usable.any():
            validation.append(pd.DataFrame({'probability': probabilities[variety][usable],
                                            'target': target[usable]}))
    threshold = 0.5
    if validation:
        validation_samples = pd.concat(validation)
        good_probabilities = validation_samples.loc[validation_samples.target == 1, 'probability']
        if len(good_probabilities):
            threshold = float(np.nanmedian(good_probabilities))

    # Danger 使用同一 Entry gate，在两年训练段和一年验证段共同构造样本；不加流动性门。
    danger_x, danger_y = collect_danger_samples(data, features, probabilities, threshold,
                                               training_start, validation_end)
    danger_model = DecisionTreeClassifier(max_depth=3,
                                          min_samples_leaf=max(30, len(danger_x) // 200),
                                          random_state=0).fit(danger_x, danger_y)
    info.update(thr=round(threshold, 3), danger_n=len(danger_x))
    return YearModel(year, entry_model, threshold, danger_model, info)


def predict_entry(data: MarketData, features: Features, model: YearModel) -> dict[str, pd.DataFrame]:
    """生成目标年 2h 入场候选；只 reindex，不把信号向普通 30min bar 前向填充。"""
    year_start = pd.Timestamp(f'{model.year}-01-01')
    year_end = pd.Timestamp(f'{model.year + 1}-01-01')
    probabilities = (_entry_probabilities(features, model.entry_model)
                     if model.entry_model is not None else {})
    result = {}
    previous_liquidity = data.liquidity.shift(1)              # 日频流动性数据同样只看前日已完成值。
    previous_episode = features.episodes['ep_id'].shift(1)     # 执行用前日 Episode，与方向来源一致。
    for variety, frame in features.entry.items():
        own_index = frame.index[(frame.index >= year_start) & (frame.index < year_end)]
        trade_dates = data.trade_date_of(own_index)
        probability = (probabilities[variety].reindex(own_index) if probabilities
                       else pd.Series(np.nan, index=own_index))
        direction = frame['_dir'].reindex(own_index)
        liquid = (previous_liquidity[variety].reindex(trade_dates).fillna(False).astype(bool).values
                  if variety in previous_liquidity else np.zeros(len(own_index), dtype=bool))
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
    """把持仓状态的 5 项与行情上下文的 8 项按训练顺序连接。"""
    position_values = {'retracement': (mfe - cur) / atr, 'mfe_atr': mfe / atr,
                       'current_profit_atr': cur / atr, 'mae_atr': -mae / atr,
                       'age_2h': float(hold)}
    values = []
    for name in DANGER_FEATURES:
        value = position_values[name] if name in position_values else float(context[name])
        if not np.isfinite(value):
            return None                                      # 指标预热未完成的持仓状态不做风险评分。
        values.append(value)
    return values
