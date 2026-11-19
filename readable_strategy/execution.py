"""执行状态机：行情产生计划，真实成交回报才改变持仓，不撮合历史成交。"""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np
import pandas as pd

from .settings import Settings
from .market import MarketData
from .model import Features, YearModel, predict_entry, danger_vector


@dataclass(frozen=True)
class Order:
    # 具体月份合约标签，例如rb2505；生成计划时确定，回报必须按同一标签匹配。
    # 它决定订单送到哪个合约，不能传rb品种名或品种指数代码代替。
    symbol: str
    # 实际买卖方向：BUY买入、SELL卖出。多头开仓和空头平仓都为BUY。
    side: str
    # OPEN开仓、CLOSE平仓；与side合起来才能确定交易意图。
    # 策略不维护今昨仓分布，需要平今/平昨的交易所由外部适配器转换。
    offset: str
    # 本订单目标手数，正整数；开仓时由资金预算及主次权重计算，平仓取已持有手数。
    # 市价补单视图中的quantity只代表原订单尚未成交的剩余手数。
    quantity: int
    # 限价的绝对价格，单位沿用该合约报价单位；例如螺纹钢为元/吨。
    # None只表示市价成交意图，不是策略保证的成交价格，真实价格以Fill为准。
    limit_price: float | None
    # enter入场、stop_loss止损、close_no_signal日线反向退出、roll换月。
    # 发单时记录，供外部交易记录解释触发原因，不参与合约和手数计算。
    reason: str


@dataclass(frozen=True)
class Fill:
    # 真实成交所属的合约；与side、offset共同标识原计划中的一笔订单。
    symbol: str
    # 实际成交方向BUY/SELL；平仓回报也使用实际买卖方向，不使用long/short。
    side: str
    # OPEN/CLOSE，必须与原订单对应；外部先把券商平今/平昨回报汇总为CLOSE。
    offset: str
    # 同一原订单已全部成交的总手数；on_fills一次接收整组完成后的汇总。
    # 原限价单与市价补单分批成交时，外部先合并为这一总数量。
    quantity: int
    # 按成交手数加权的真实均价，单位与该合约报价一致，未折算乘数或现金盈亏。
    # 用它建立新子腿入场价；不能用委托价或历史bar中的理论触发价替代。
    price: float


@dataclass
class OrderPlan:
    # 当前执行实例内递增的组号；一组可含主、次两腿或换月的平旧、开新多笔订单。
    # 回报、拒单和补单都引用它；补单沿用同组号，原完整计划保留至汇总成交。
    plan_id: str
    # 品种代码，例如rb；整组按品种占用一个持仓名额，并限制同品种重复派单。
    variety: str
    # enter建立品种持仓、exit整体离场、roll替换部分月份合约。
    # on_fills据此选择更新持仓的路径；订单BUY/SELL方向另见各Order.side。
    kind: str
    # 品种持仓方向：1为多头，-1为空头；exit保存的是被平持仓方向，不是下单方向。
    direction: int
    # 这笔持仓归属的趋势段编号，来自前一已完成交易日的Episode状态。
    # 开仓成交后写入Position；换月仍保留原编号，用于限制同趋势段的重入次数。
    episode: int
    # 本组的订单列表；self.plans保存原始完整目标，补单返回的视图可只含剩余部分。
    # 完整成交回调必须覆盖原列表中的每笔订单，不能只回报最后一次补单。
    orders: list[Order]
    # 整组触发原因，含义与Order.reason相同；止损成交据此标记该Episode允许重入。
    reason: str
    # 发单时主力合约标签；成交后优先以该合约入场价作为基差投影的价格参考。
    # 回报到达时主力可能已变化，因此保留发单快照；未持有该腿时改用首个持有腿。
    reference_symbol: str | None = None
    # 产生原计划的名义bar标签，北京时间无时区；不是券商委托/成交的墙钟时间。
    # 用于判断止损成交是否仍处在同一个已处理2h边界，从而安排下一bar重入。
    # 市价补单保留原created_at，不把补单发生时间冒充最初决策边界。
    created_at: pd.Timestamp | None = None


@dataclass
class ContractPosition:
    # 已确认持有的具体月份合约；真实开仓回报建立，换月平掉该腿后删除。
    symbol: str
    # 此子腿已确认持有的正整数手数；多空符号统一放在所属Position.direction中。
    quantity: int
    # 此子腿真实开仓均价，单位沿用合约报价；保留腿换月时不改写为当前价格。
    # 用于重置品种级加权入场价和基差比例，不在本模块计算现金盈亏。
    entry_price: float
    # 每手的合约乘数；price×quantity×unit得到名义金额。
    # 例如螺纹钢10吨/手，报价元/吨；该值在成交建仓时取自品种规格表。
    unit: float
    # 最小报价跳动，单位与价格相同；例如螺纹钢为1元/吨。
    # 保存合约价格网格规格，与quantity或资金比例无关。
    tick: float
    # 上一已知日收盘价；新开时先用真实入场价，on_day_end再用当日收盘更新。
    # 当前合约缺bar时供止损/退出的可交易性判断回退，不会据此伪造成交回报。
    last_close: float


@dataclass
class Position:
    # 整个品种的多空方向：1多、-1空；主力与次主力子腿保持同方向。
    direction: int
    # 成功开仓所归属的趋势段编号；部分换月不改变，整仓退出时随持仓一同删除。
    episode: int
    # 该品种实际持有的月份子腿列表，通常为主力、次主力，也可能因预算只持一腿。
    # on_fills按真实开平仓回报增删；整个列表合计占用一个pos_cap名额。
    contracts: list[ContractPosition]


@dataclass
class PositionState:
    # 以手数加权入场价和MFE锚点计算的品种级公共止损值，单位为该品种报价。
    # 原公式混用了指数high/low与加权合约入场价，不能认作某一主力合约的真实价格。
    # 实际子腿止损阈值=stop×basis[合约]。None表示尚未由Danger建立止损，
    # 新开/换月均重置为None，持仓中只向保护盈利方向推进，整仓退出后清空。
    stop: float | None = None
    # 持仓以来累积的价格差，单位是报价点数而非元现金，初始0、始终不小于0。
    # 忠实保留原式max(旧值, direction×(2h指数high-entry_price))；空头也用high，
    # 所以不可直接解释为按空头正确交换高低价后的“最大有利波动”。
    mfe: float = 0.0
    # 持仓以来累积的非正价格差，初始0；原式min(旧值,direction×(2h指数low-entry_price))。
    # 空头也使用low而不改为high，保留旧版口径；同样不是乘手数/乘数后的现金亏损。
    mae: float = 0.0
    # 新开或换月重置后经过的2h持仓决策次数；每次有持仓的有效2h决策加1。
    # 它不是自然小时、30min数量或交易日数，作为Danger的age_2h输入。
    hold: int = 0
    # 当前全部子腿按手数加权的真实入场均价，单位沿用品种报价。
    # 新开及发生实际换月成交后重算；用于MFE/MAE、浮动价格差和止损锚点。
    entry_price: float = 0.0
    # 合约标签→该腿入场价/参考腿入场价，比例无量纲。
    # 新开/换月重置时形成；把公共stop投影到各子腿自己的价格空间。
    basis: dict[str, float] = field(default_factory=dict)
    # Episode编号→该段已成功开仓次数；只有enter完整成交后加1，换月不增加。
    # 三个Episode字典随实例保存，开平仓或换月不会清空；新趋势段使用新的键。
    episode_entries: dict[int, int] = field(default_factory=dict)
    # Episode编号→是否曾有整仓止损成功成交；普通反向退出不会设为True。
    # 与episode_reentry一起判断该趋势段是否还可进行唯一一次止损后重入。
    episode_stopped: dict[int, bool] = field(default_factory=dict)
    # Episode编号→唯一一次重入机会是否已经消耗；安排重入PendingAction时即设True。
    # 沿用原行为：随后未成交或被拒也不退还机会，重新出现同Episode信号不再重入。
    episode_reentry: dict[int, bool] = field(default_factory=dict)


@dataclass
class PendingAction:
    # 等待下一根开盘处理的动作类别：enter入场、exit全平、roll部分换月。
    # 此时只是策略决定，还未形成OrderPlan，更不表示已成交。
    kind: str
    # 入场时的目标持仓方向，或退出/换月时原持仓方向，取值1多、-1空。
    direction: int
    # 决策所属的趋势段编号，随动作传到计划和最终持仓，换月沿用持仓原Episode。
    episode: int
    # 动作决策的名义bar标签：普通入场/换月来自2h边界，止损也可来自30min bar。
    # 入场执行时用这个索引查决策时ATR%，不能偷换成下一执行bar的波动值。
    decision_time: pd.Timestamp
    # 入场时Entry给出的Good概率，范围0～1；多个品种争抢名额时由大到小排序。
    # 退出与换月不依赖入场概率，保留默认0用于动作队列的统一排序字段。
    probability: float = 0.0
    # exit通常填写close_no_signal或stop_loss；空字符串表示沿用动作kind作为原因。
    reason: str = ''


def compute_beta_weights(data: MarketData, shift_result: bool = True) -> pd.DataFrame:
    """同相位30min收益滚动回归：abs(beta)系数比，60根窗、至少30根、最后shift1。"""
    index = data.bars_30m['close'].index
    days = pd.DatetimeIndex(data.trade_dates.reindex(index).values)
    index_returns = np.log(data.bars_30m['close'].where(lambda x: x > 0)).diff()
    result = pd.DataFrame(np.nan, index=index, columns=data.pool)
    for variety in data.pool:
        returns = []
        # 分别拼出每日主力和次主力在30min轴上的价格，合约切换处不计算跨合约收益。
        for mapping in (data.main_contracts, data.second_contracts):
            symbols = (mapping[variety].reindex(days).to_numpy() if variety in mapping
                       else np.full(len(index), None))
            price = pd.Series(np.nan, index=index)
            for symbol in pd.unique(pd.Series(symbols).dropna()):
                if symbol not in data.contract_bars:
                    continue             # 原缓存只保留部分合约窗口，缺bar是正常数据稀疏。
                chosen = symbols == symbol
                price.loc[index[chosen]] = data.contract_bars[symbol]['close'].reindex(index[chosen]).values
            r = np.log(price.where(price > 0)).diff()
            changed = pd.Series(symbols, index=index).ne(pd.Series(symbols, index=index).shift())
            r.loc[changed] = np.nan       # 原实现只抹掉换月点，未清空此前整个滚动窗口。
            returns.append(r)
        underlying = index_returns[variety]
        variance = underlying.rolling(60, min_periods=30).var()
        beta_main = returns[0].rolling(60, min_periods=30).cov(underlying) / variance
        beta_second = returns[1].rolling(60, min_periods=30).cov(underlying) / variance
        weight = beta_main.abs() / (beta_main.abs() + beta_second.abs()).replace(0, np.nan)
        result[variety] = weight.clip(.2, .8).where(np.isfinite(weight), .8)
    return result.shift(1) if shift_result else result


class ExecutionEngine:
    """一个相位、一份独立资金预算的状态机；10个相位由外层创建10个实例。

    生命周期：on_bar_open → 发单/汇总成交 → on_fills → on_bar_close。
    如开盘先产生退出计划，收到退出成交后应以同一time再次调用on_bar_open，
    才能利用真实腾出的名额发送本轮入场。计划未完成前不假定已平仓。
    每个计划必须由适配器汇总全部订单的完整成交回报；本类不累计部分成交。
    """

    def __init__(self, data: MarketData, features: Features,
                 models: dict[int, YearModel], settings: Settings | None = None):
        # 当前这一相位的行情快照：指数30min/2h面板、合约bar、交易日映射和合约辅助表。
        # 新bar完成后由update_market整体替换；它不包含策略持仓或券商成交状态。
        self.data = data
        # 与data同轴的Root、Episode、每品种Entry特征和Danger上下文，供模型评分。
        # 这里只消费已构造好的特征，不在执行状态机中重新训练或生成训练标签。
        self.features = features
        # 测试交易年→该年YearModel；每项包含Entry树、入场阈值和Danger树。
        # 决策按bar所属交易年选模型，夜盘不能按自然日期误选上一年的模型。
        self.models = models
        # 该执行实例的资金、品种名额、仓位、止损执行和复利参数；创建时确定。
        self.settings = settings or Settings()
        # 品种→已完整确认的Position；只有完整成交回调才增删，不把发单当作成交。
        # 主力、次主力多个子腿归到一个键，因此len(positions)是持仓品种数。
        self.positions: dict[str, Position] = {}
        # 全部池内品种→PositionState，包括当前空仓品种；跨开平仓保留Episode历史。
        # 它保存止损和风险模型状态，与真实合约持仓列表分开，不能用它判断是否持仓。
        self.states = {v: PositionState() for v in data.pool}
        # 品种→上一已完成2h边界安排的动作；下一开盘再按当时价格计算具体订单。
        # 此表尚未占用未完成订单组；被取出执行后会删除或转入plans。
        self.pending: dict[str, PendingAction] = {}
        # plan_id→尚未完整结束的原始OrderPlan；保留整组原数量供完整成交回调核对。
        # 补单返回的剩余订单视图不会覆盖这里的原组，防止遗漏原单已经成交的部分。
        self.plans: dict[str, OrderPlan] = {}
        # 品种→当前未完成计划号；同品种有组未结束时不重复发单。
        # 与positions取并集统计已持有/已预留的品种名额，避免未成交开仓提前超额。
        self.active_by_variety: dict[str, str] = {}
        # 本实例订单组流水号，每产生一个新组加1；市价补单复用原组号，不另加流水。
        self._next_plan = 0
        # 上次已处理的30min收盘名义标签；用于阻止重复处理同bar，并识别同边界止损回报。
        # None表示还没处理过收盘。它不代表最后委托时间，也不代表真实成交时间。
        self._last_close_time: pd.Timestamp | None = None
        # 当前下单使用的资金预算基准，单位为账户计价金额（本项目为元）。
        # 名义额=本字段×每仓预算比例×ATR权重；默认off固定，其他模式在日终更新。
        self.capital_reference = self.settings.capital
        # 上次on_day_end传入的实际权益，初值为初始资金；只作日收益率的分母。
        # 账户实际现金、持仓浮盈等由外部账户计算，这里不自行盯市或记账。
        self.previous_equity = self.settings.capital
        # 已知日终权益历史最高值，初值为初始资金；ddstop用它计算当前比例回撤。
        # 每次on_day_end只会更新为更高值，开平仓和换月不会重置。
        self.peak_equity = self.settings.capital
        # 按日保存equity/previous_equity-1的无量纲小数，例如0.01代表1%。
        # voltarget只取最近compound_vol_window项求日标准差，不把它们当作现金PnL。
        self.daily_returns: list[float] = []
        # 首次也走同一行情更新路径，初始化下列beta、评分和ATR参考派生数据。
        self.update_market(data, features)

    def update_market(self, data: MarketData, features: Features) -> None:
        """替换包含最新已完成bar的行情/特征，保留持仓、挂起动作和全部订单状态。"""
        if tuple(data.pool) != tuple(self.states):
            raise ValueError('更新行情时不能改变这个策略实例的品种池')
        # 替换行情快照引用，执行状态仍由原positions/states/pending/plans继续承接。
        self.data = data
        # 同时替换与该行情对应的完整特征，防止最新价格配上旧特征形成信号错位。
        self.features = features
        # 时间×品种的主力权重表，值为0.2～0.8的无量纲比例，未估出时按原式填0.8。
        # 这里保存各已完成30min bar刚算出的未shift结果；开盘取严格早于本bar的最后一行。
        # 在完整历史轴上等价默认函数的shift1；缺少可用前值时执行端回到全主力权重1。
        self.beta_weights = compute_beta_weights(data, shift_result=False)
        # 交易年→品种→自身2h轴DataFrame；列为probability/eligible/direction/move/episode。
        # probability是Good概率，eligible是入场资格，move是顺势位移/ATR；不是实际开仓结果。
        # 更新行情后用既有年度模型重新评分，决策时只选当前交易年的表，不混用未来年模型。
        self.signals = {year: predict_entry(data, features, model) for year, model in self.models.items()}
        atr_percent = data.bars_30m['atr'] / data.bars_30m['close']
        # 时间×品种的30min相对波动表，ATR/close是无量纲小数，例如0.005代表0.5%。
        # 入场/换月时按PendingAction.decision_time取值，不能改取下一bar的波动。
        self.atr_percent = atr_percent
        # 交易年→参考ATR%标量；每年由指定历史窗内全池有效样本的中位数生成。
        # 与当前品种atr_percent相除得到R2仓位倍率；没有参考值时下单端沿用倍率1。
        self.reference_atr = {}
        # 把30min标签转换为所属交易日；夜盘样本按交易日落入训练参考窗，而非按自然日。
        days = data.trade_dates.reindex(atr_percent.index)
        for year in self.models:
            # 原仓位参考始终用2年训练窗，独立于可实验调整的Entry训练窗长度。
            selected = (days >= pd.Timestamp(year - 3, 1, 1)) & (days < pd.Timestamp(year - 1, 1, 1))
            values = atr_percent.loc[selected].to_numpy()
            self.reference_atr[year] = float(np.nanmedian(values)) if values.size else np.nan

    def _pair(self, variety: str, day: pd.Timestamp) -> tuple[str | None, str | None]:
        pair = []
        for mapping in (self.data.main_contracts, self.data.second_contracts):
            symbol = mapping.at[day, variety] if day in mapping.index and variety in mapping else None
            pair.append(symbol if isinstance(symbol, str) else None)
        return pair[0], pair[1]

    def _allowed(self, symbol: str, day: pd.Timestamp, price: float) -> bool:
        upper, lower = self.data.limits.get((symbol, day), (np.nan, np.nan))
        # 保留原策略不分方向的保守限制；未提供某合约涨跌停时不额外拦截。
        return not ((np.isfinite(upper) and price >= upper) or
                    (np.isfinite(lower) and price <= lower))

    def _register(self, variety: str, action: PendingAction, orders: list[Order],
                  time: pd.Timestamp) -> OrderPlan:
        self._next_plan += 1
        plan = OrderPlan(f'plan_{self._next_plan:06d}', variety, action.kind,
                         action.direction, action.episode, orders, action.reason or action.kind,
                         self._pair(variety, self.data.trade_date_of(pd.DatetimeIndex([time]))[0])[0], time)
        self.plans[plan.plan_id] = plan
        self.active_by_variety[variety] = plan.plan_id
        return plan

    def _entry_orders(self, variety: str, action: PendingAction, time: pd.Timestamp,
                      opens: dict[str, float]) -> tuple[list[Order], bool]:
        day = self.data.trade_date_of(pd.DatetimeIndex([time]))[0]
        main, second = self._pair(variety, day)
        if main is None:
            return [], False
        if second == main:
            second = None
        unit, tick = self.data.specs[variety]
        sizing = 1.0
        if self.settings.sizing != 'fixed':
            volatility = self.atr_percent.at[action.decision_time, variety]
            decision_day = self.data.trade_dates.at[action.decision_time]
            reference = self.reference_atr.get(decision_day.year, np.nan)
            if np.isfinite(volatility) and volatility > 1e-9 and np.isfinite(reference):
                sizing = float(np.clip(np.clip(reference / volatility, .3, 2.5), .2, 3.0))
        notional = self.capital_reference * self.settings.notional_per_position * sizing
        previous = self.beta_weights.index.searchsorted(time, side='left') - 1
        weight = self.beta_weights.iloc[previous][variety] if previous >= 0 else np.nan
        weight = float(weight) if np.isfinite(weight) else 1.0
        candidates = []
        for symbol, fraction in ((main, weight), (second, 1.0 - weight)):
            if symbol is None or symbol not in opens or fraction <= 0:
                continue
            # 真实执行只使用当前开盘信息，不用本bar尚未发生的high/low/close定成交价。
            limit = opens[symbol] - action.direction * self.settings.entry_ticks * tick
            estimate = limit if self.settings.execution_mode == 'passive' else opens[symbol]
            if not self._allowed(symbol, day, estimate):
                return [], True         # 任一拟开子腿碰板，整个品种本轮不开。
            candidates.append((symbol, fraction, estimate, limit))
        if not candidates:
            return [], False
        if len(candidates) == 1:
            quantities = [int(notional / (candidates[0][2] * unit))]
        else:
            average = sum(c[1] * c[2] * unit for c in candidates)
            total = int(notional / max(average, 1e-9))
            if total == 0:
                quantities = [0, 0]
            elif total == 1:
                quantities = [1, 0] if candidates[0][1] >= candidates[1][1] else [0, 1]
            else:
                first = min(max(round(total * candidates[0][1]), 1), total - 1)
                quantities = [first, total - first]
        side = 'BUY' if action.direction == 1 else 'SELL'
        return [Order(symbol, side, 'OPEN', quantity,
                      limit if self.settings.execution_mode == 'passive' else None,
                      action.reason or action.kind)
                for (symbol, _, _, limit), quantity in zip(candidates, quantities) if quantity > 0], False

    def on_bar_open(self, time, opens: dict[str, float]) -> list[OrderPlan]:
        """输入本根已知开盘价，生成上根决策的订单；全部退出成交后可同时间再调。"""
        time = pd.Timestamp(time)
        if any(not math.isfinite(price) or price <= 0 for price in opens.values()):
            raise ValueError('opens中的价格必须为有限正数')
        day = self.data.trade_date_of(pd.DatetimeIndex([time]))[0]
        if pd.isna(day):
            raise ValueError('开盘时间必须能映射到交易日')
        results = []
        actions = sorted(self.pending.items(), key=lambda x: (x[1].kind == 'enter', -x[1].probability))
        for variety, action in actions:
            if variety in self.active_by_variety:
                continue                # 同品种未完成计划不能重复下单。
            if action.kind == 'enter' and any(p.kind == 'exit' for p in self.plans.values()):
                continue                # 等待真实退出回报，保留入场候选供同一开盘后续调用。
            del self.pending[variety]
            main, second = self._pair(variety, day)
            if main is None:
                continue                # 兼容旧执行器：包括退出也要求当前主力映射存在。
            if action.kind == 'enter':
                occupied = set(self.positions) | set(self.active_by_variety)
                if variety in occupied or len(occupied) >= self.settings.pos_cap:
                    continue
                orders, _ = self._entry_orders(variety, action, time, opens)
            elif action.kind == 'roll':
                position = self.positions[variety]
                target = {s for s in (main, second) if s is not None}
                held = {c.symbol for c in position.contracts}
                opening, blocked = self._entry_orders(variety, action, time, opens)
                # 与旧版一致：完整计划先检查碰板，然后才选出真正缺失的目标子腿。
                if blocked:
                    continue
                side = 'SELL' if position.direction == 1 else 'BUY'
                closing = [Order(c.symbol, side, 'CLOSE', c.quantity, None, 'roll')
                           for c in position.contracts if c.symbol not in target]
                orders = closing + [o for o in opening if o.symbol not in held]
            else:
                position = self.positions[variety]
                _, tick = self.data.specs[variety]
                prices = {c.symbol: opens.get(c.symbol, c.last_close) for c in position.contracts}
                if self.settings.execution_mode == 'passive':
                    prices = {symbol: price + position.direction * self.settings.exit_ticks * tick
                              for symbol, price in prices.items()}
                if any(not self._allowed(s, day, price) for s, price in prices.items()):
                    continue
                side = 'SELL' if position.direction == 1 else 'BUY'
                orders = [Order(c.symbol, side, 'CLOSE', c.quantity,
                                prices[c.symbol]
                                if self.settings.execution_mode == 'passive' else None,
                                action.reason) for c in position.contracts]
            if orders:
                results.append(self._register(variety, action, orders, time))
        return results

    def _stop_plan(self, variety: str, time: pd.Timestamp) -> OrderPlan | None:
        state = self.states[variety]
        if state.stop is None:
            return None
        position = self.positions[variety]
        day = self.data.trade_dates.at[time]
        hit = False
        indicative = {}
        for contract in position.contracts:
            level = state.stop * state.basis[contract.symbol]
            bars = self.data.contract_bars.get(contract.symbol)
            bar = bars.loc[time] if bars is not None and time in bars.index else None
            if bar is None:
                extreme = self.data.bars_30m['low' if position.direction == 1 else 'high'].at[time, variety]
                touched = np.isfinite(extreme) and (extreme - level) * position.direction <= 0
                indicative[contract.symbol] = level if touched else contract.last_close
            else:
                extreme = bar['low'] if position.direction == 1 else bar['high']
                touched = (bar['open'] - level) * position.direction <= 0 or (extreme - level) * position.direction <= 0
                # 这里只判是否触发，不把开盘/止损价伪造成真实成交价。
                indicative[contract.symbol] = (float(bar['open']) if (bar['open'] - level) * position.direction <= 0
                                               else level if touched else float(bar['close']))
            hit = hit or touched
        if not hit or any(not self._allowed(symbol, day, price) for symbol, price in indicative.items()):
            return None
        side = 'SELL' if position.direction == 1 else 'BUY'
        orders = [Order(c.symbol, side, 'CLOSE', c.quantity, None, 'stop_loss') for c in position.contracts]
        action = PendingAction('exit', position.direction, position.episode, time, reason='stop_loss')
        return self._register(variety, action, orders, time)

    def on_bar_close(self, time) -> list[OrderPlan]:
        """读取本根已完成行情；普通动作留到下一开盘，止损触发则立即输出市价意图。"""
        time = pd.Timestamp(time)
        if time not in self.data.trade_dates.index:
            raise ValueError('收盘时间必须在该相位的30min行情轴上')
        if self._last_close_time is not None and time <= self._last_close_time:
            raise ValueError('每根已完成bar只能按时间顺序处理一次')
        self._last_close_time = time
        day = self.data.trade_dates.at[time]
        if pd.isna(day):
            return []                    # 凌晨空桶可能无交易日映射，沿用原策略直接跳过。
        immediate = []
        # 原有止损先检查；尚未完成的交易组等待成交回报，不重复发出整仓指令。
        for variety in list(self.positions):
            if variety not in self.active_by_variety:
                plan = self._stop_plan(variety, time)
                if plan is not None:
                    immediate.append(plan)
        for variety in self.data.pool:
            if variety in self.active_by_variety or variety in self.pending:
                continue
            close2 = self.data.bars_2h['close'][variety]
            if time not in close2.index or not np.isfinite(close2.at[time]):
                continue                 # 各品种仅在自身有效2h边界做决策。
            state = self.states[variety]
            if variety in self.positions:
                position = self.positions[variety]
                main, second = self._pair(variety, day)
                target = {s for s in (main, second) if s is not None}
                held = {c.symbol for c in position.contracts}
                roll = bool(target and target != held and held - target)
                if target and target != held and not roll:
                    roll = any(c.symbol in self.data.days_to_expiry and
                               day in self.data.days_to_expiry[c.symbol].index and
                               self.data.days_to_expiry[c.symbol].at[day] < self.settings.roll_days
                               for c in position.contracts)
                if self.settings.roll_guard and roll:
                    self.pending[variety] = PendingAction('roll', position.direction, position.episode, time)
                    continue             # 换月优先，原策略跳过本边界的Rev2和Danger。
                direction = position.direction
                current = direction * (close2.at[time] - state.entry_price)
                # 忠实保留旧版高/低的取法；空头也不交换high、low，见迁移说明。
                state.mfe = max(state.mfe, direction * (self.data.bars_2h['high'].at[time, variety] - state.entry_price))
                state.mae = min(state.mae, direction * (self.data.bars_2h['low'].at[time, variety] - state.entry_price))
                state.hold += 1
                daily = self.data.daily_close[variety].dropna()
                # 用自然时间判断当日日盘是否真的结束，夜盘不能借用次交易日15:00收盘。
                completed_today = time >= pd.Timestamp(day) + pd.Timedelta(hours=15)
                end = daily.index.searchsorted(day, side='right' if completed_today else 'left')
                prices = daily.iloc[max(0, end - 3):end]
                reverse = len(prices) == 3 and np.isfinite(prices.values).all() and (
                    prices.iloc[2] < prices.iloc[1] < prices.iloc[0] if direction == 1
                    else prices.iloc[2] > prices.iloc[1] > prices.iloc[0])
                if reverse:
                    self.pending[variety] = PendingAction('exit', direction, position.episode,
                                                          time, reason='close_no_signal')
                    continue
                atr = self.data.bars_2h['atr'].at[time, variety]
                model = self.models.get(day.year)
                if model is not None and model.danger_model is not None and np.isfinite(atr):
                    vector = danger_vector(current, state.mfe, state.mae, state.hold, atr,
                                           self.features.danger_context[variety].loc[time])
                    if vector is not None:
                        probability = float(model.danger_model.predict_proba([vector])[0, 1])
                        level = 0 if probability < .78 else 1 if probability < .92 else 2 if probability < .99 else 3
                        if level:
                            buffer = {1: 4.0, 2: 3.0, 3: 1.5}[level]
                            advance = {1: .10, 2: .25, 3: .50}[level]
                            desired = state.entry_price + direction * state.mfe - direction * buffer * atr
                            if state.stop is None:
                                state.stop = desired
                            else:
                                change = max(0.0, min((desired - state.stop) * direction, advance * atr))
                                state.stop += direction * change
                            # 原版同根回查新止损；此处仅发当前市价指令，成交价等待真实回报。
                            plan = self._stop_plan(variety, time)
                            if plan is not None:
                                immediate.append(plan)
                continue                 # 持仓仍由真实回报释放；本次不假定止损已经成交。
            self._queue_entry(variety, time)
        return immediate

    def _queue_entry(self, variety: str, time: pd.Timestamp) -> None:
        """空仓边界与同边界止损成交共用入场规则，动作仍留给下一bar开盘。"""
        day = self.data.trade_dates.at[time]
        signals = self.signals.get(day.year)
        if signals is None or time not in signals[variety].index:
            return
        row = signals[variety].loc[time]
        if not bool(row['eligible']) or not np.isfinite(row['episode']) or row['episode'] < 0:
            return
        state = self.states[variety]
        episode = int(row['episode'])
        first = state.episode_entries.get(episode, 0) == 0
        reentry = (state.episode_stopped.get(episode, False) and
                   not state.episode_reentry.get(episode, False) and
                   np.isfinite(row['move']) and row['move'] > 0)
        if first or reentry:
            if not first:
                state.episode_reentry[episode] = True       # 保留原版在入队时消耗重入机会。
            self.pending[variety] = PendingAction('enter', int(row['direction']), episode,
                                                  time, float(row['probability']))

    def on_fills(self, plan_id: str, fills: list[Fill]) -> None:
        """适配器先汇总一个计划的全部成交，再一次回调；不在此累计部分成交。"""
        plan = self.plans[plan_id]
        expected = {(o.symbol, o.side, o.offset): o.quantity for o in plan.orders}
        actual = {(f.symbol, f.side, f.offset): f.quantity for f in fills}
        if (len(actual) != len(fills) or actual != expected or
                any(not math.isfinite(f.price) or f.price <= 0 for f in fills)):
            raise ValueError('fills必须是该计划所有订单的完整汇总成交，均价为有限正数')
        variety = plan.variety
        state = self.states[variety]
        if plan.kind == 'enter':
            self.positions[variety] = Position(plan.direction, plan.episode, [])
            state.episode_entries[plan.episode] = state.episode_entries.get(plan.episode, 0) + 1
        if plan.kind == 'exit':
            if plan.reason == 'stop_loss':
                state.episode_stopped[plan.episode] = True
            del self.positions[variety]
            state.stop = None
        else:
            position = self.positions[variety]
            closed = {f.symbol for f in fills if f.offset == 'CLOSE'}
            position.contracts = [c for c in position.contracts if c.symbol not in closed]
            unit, tick = self.data.specs[variety]
            for fill in fills:
                if fill.offset == 'OPEN':
                    position.contracts.append(ContractPosition(fill.symbol, fill.quantity, fill.price,
                                                               unit, tick, fill.price))
            if position.contracts:
                # 换月保留原子腿入场价与手数，并按合并后的真实持仓重置持仓指标。
                total = sum(c.quantity for c in position.contracts)
                state.entry_price = sum(c.entry_price * c.quantity for c in position.contracts) / total
                reference = next((c.entry_price for c in position.contracts if c.symbol == plan.reference_symbol), position.contracts[0].entry_price)
                state.basis = {c.symbol: c.entry_price / reference for c in position.contracts}
                state.stop, state.mfe, state.mae, state.hold = None, 0.0, 0.0, 0
            else:
                del self.positions[variety]
                state.stop = None
        del self.plans[plan_id]
        del self.active_by_variety[variety]
        if plan.reason == 'stop_loss' and plan.created_at == self._last_close_time:
            close2 = self.data.bars_2h['close'][variety]
            if plan.created_at in close2.index and np.isfinite(close2.at[plan.created_at]):
                # 同一个2h边界内收到真实止损成交，可照原规则安排下一bar重入。
                # 回报晚于后续bar时不追溯已过期的历史边界。
                self._queue_entry(variety, plan.created_at)

    def on_rejected(self, plan_id: str) -> None:
        """仅用于整组未成交且已经终止的计划；实际有部分成交时不能调用此接口。"""
        plan = self.plans.pop(plan_id)
        del self.active_by_variety[plan.variety]

    def on_unfilled_at_bar_end(self, plan_id: str, time,
                               current_prices: dict[str, float],
                               remaining_orders: list[Order] | None = None) -> OrderPlan | None:
        """原未成交订单确认取消后，返回同组号的剩余市价补单，不改原完整计划。

        默认None表示原组全部未成交。混合换月中，已成交的平旧腿不再补单，
        外部传入尚未成交的订单及剩余数量；最后将原单与补单成交按原订单
        汇总为一个Fill，再对原plan_id调用一次on_fills。部分成交累计由外部完成。
        """
        original = self.plans[plan_id]
        if self.settings.execution_mode != 'passive':
            raise ValueError('该接口用于被动订单窗口结束后的补单')
        remaining = original.orders if remaining_orders is None else remaining_orders
        expected = {(o.symbol, o.side, o.offset): o.quantity for o in original.orders}
        actual = {(o.symbol, o.side, o.offset): o.quantity for o in remaining}
        if (len(actual) != len(remaining) or any(key not in expected or quantity <= 0 or
                quantity > expected[key] for key, quantity in actual.items())):
            raise ValueError('剩余订单必须是原组的子集，数量为不超过原数量的正整数')
        if any(not math.isfinite(price) or price <= 0 for price in current_prices.values()):
            raise ValueError('current_prices中的价格必须为有限正数')
        if any(order.symbol not in current_prices for order in remaining):
            raise ValueError('必须提供每个剩余合约的当前价格')
        time = pd.Timestamp(time)
        day = self.data.trade_date_of(pd.DatetimeIndex([time]))[0]
        if pd.isna(day):
            raise ValueError('补单时间必须能映射到交易日')
        if not remaining or any(not self._allowed(o.symbol, day, current_prices[o.symbol])
                                for o in remaining):
            return None                  # 碰板后原未完成组仍保留；已经成交的旧腿不会撤销。
        # 手数保持原订单尚未成交的部分；不使用未来收盘重新猜测原订单数量。
        orders = [Order(o.symbol, o.side, o.offset, o.quantity, None, o.reason) for o in remaining]
        return OrderPlan(original.plan_id, original.variety, original.kind, original.direction,
                         original.episode, orders, original.reason, original.reference_symbol,
                         original.created_at)

    def on_day_end(self, equity: float) -> None:
        """外部传入当日实际权益；策略只更新风险预算，不计算收益和账户资金。"""
        if not math.isfinite(equity) or equity <= 0:
            raise ValueError('equity必须为有限正数')
        if self._last_close_time is not None:
            day = self.data.trade_dates.at[self._last_close_time]
            for position in self.positions.values():
                for contract in position.contracts:
                    price = self.data.daily_contract_close.get((contract.symbol, day), np.nan)
                    if np.isfinite(price):
                        contract.last_close = float(price)
        self.daily_returns.append(equity / self.previous_equity - 1.0)
        self.previous_equity = equity
        self.peak_equity = max(self.peak_equity, equity)
        mode = self.settings.compound
        multiplier = 1.0
        if mode == 'full':
            multiplier = equity / self.settings.capital
        elif mode == 'gamma':
            multiplier = (equity / self.settings.capital) ** self.settings.compound_gamma
        elif mode == 'voltarget' and len(self.daily_returns) >= self.settings.compound_vol_window:
            deviation = np.std(self.daily_returns[-self.settings.compound_vol_window:], ddof=1)
            multiplier = self.settings.compound_target_vol / deviation if deviation > 1e-9 else 1.0
        elif mode == 'ddstop':
            drawdown = 1.0 - equity / self.peak_equity
            multiplier = (max(1.0 - drawdown / self.settings.compound_dd_stop, 0.0)
                          if self.settings.compound_dd_stop > 1e-9 else 1.0)
        if mode == 'off':
            self.capital_reference = self.settings.capital
        else:
            # 沿用旧版的日波动比率，没有擅自对target_vol做年化转换。
            self.capital_reference = self.settings.capital * float(np.clip(
                multiplier, self.settings.compound_floor, self.settings.compound_cap))
