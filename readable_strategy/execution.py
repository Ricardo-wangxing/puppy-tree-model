"""真正交易时用的“小管家”：看到行情就说出想怎么下单；只有券商说“成交了”，才算手里真的有了。

它不会自己假装成交。下单、等成交这些事交给外面的程序（比如券商接口）去做。
"""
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
    """一张下单小纸条：买还是卖、哪个合约、几手、什么价。"""

    # 具体是哪个月份的合约，比如 rb2505。下单只能写这种名字，不能只写 rb。
    # 券商回话时也要按这个名字对上。
    symbol: str
    # BUY 买、SELL 卖。注意：开多是买，平空也是买；开空是卖，平多也是卖。
    side: str
    # OPEN 开仓（新拿一份）、CLOSE 平仓（把手里的还回去）。和上面的买卖合起来才知道到底想干嘛。
    # 有的交易所要分“平今天的”还是“平以前的”，这件事交给外面的程序处理。
    offset: str
    # 要几手，正整数。开仓时按钱数算出来，平仓时就是手里有几手。
    # 如果是“补单”，这里只写还没成交的那几手。
    quantity: int
    # 想按什么价格买卖，单位和这个合约的报价一样，比如螺纹钢是“元/吨”。
    # 写 None 表示“按市场价，有就成交”，真正成交在多少钱要看券商回话。
    limit_price: float | None
    # 为什么下这张单：enter 想买进、stop_loss 止损、close_no_signal 连跌三天要走、roll 换月。
    # 只是记个原因给人看，不影响买卖哪个合约、买几手。
    reason: str


@dataclass(frozen=True)
class Fill:
    """券商的回话小纸条：哪个合约、真的成交了几手、平均多少钱。"""

    # 真成交的是哪个合约；和下面的买卖、开平一起，对上当初的哪张下单纸条。
    symbol: str
    # 真实的买卖方向 BUY/SELL。平仓也写真实买卖方向，不写“多/空”。
    side: str
    # OPEN/CLOSE，要和当初下的单对得上。“平今/平昨”外面先合并成 CLOSE。
    offset: str
    # 这张单一共成交了几手。必须等这张单全部成交完，外面把几次成交加起来再一起告诉小管家。
    quantity: int
    # 这些手数平均成交在多少钱（按手数加权平均）。只是价格，不是赚了多少钱。
    # 小管家用它当作“买入价”，不能拿当初想的价格或者历史K线上的价格来顶替。
    price: float


@dataclass
class OrderPlan:
    """同一个品种、同一件事要一起下的几张单，装成一包。比如同时买主力和次主力两个合约。"""

    # 这一包的编号，一包比一包大。券商回话、没成交、补单，都用这个编号来指是哪一包。
    plan_id: str
    # 哪个品种，比如 rb。一包只管一个品种，占一个持仓位置；这个品种的包没结束前，不会再发新的。
    variety: str
    # 这包要干什么：enter 买进、exit 全部卖掉、roll 换月。
    kind: str
    # 这个品种的方向：1 做多、-1 做空。如果是 exit，写的是“要卖掉的那份仓位”原来的方向。
    direction: int
    # 这笔仓位属于第几段趋势（用的是昨天的段号）。换月时段号不变，用来限制同一段最多买几次。
    episode: int
    # 这一包里的所有下单纸条。外面回话时，必须把每一张都回到，不能只回最后一次补的那张。
    orders: list[Order]
    # 整包的原因，意思和 Order.reason 一样。如果是止损卖掉的，会记下“这段趋势被止损过”。
    reason: str
    # 发单那一刻主力合约是哪个。成交后拿它的买入价当“基准”，用来换算其他合约的止损价。
    # 真成交时主力可能已经变了，所以要在发单时就记下来；手里没有它时就用第一个合约。
    reference_symbol: str | None = None
    # 这包是在哪根K线做的决定（K线的名字，北京时间）。不是券商真正下单或成交的钟点。
    # 用来判断止损回话是不是在同一根 2 小时K线里就回来了，回来得及就安排下一根重新买。
    # 补单时也保留最初的这个时间。
    created_at: pd.Timestamp | None = None


@dataclass
class ContractPosition:
    """手里拿着的一个具体合约：哪个合约、几手、买在多少钱。"""

    # 是哪个月份的合约。券商说开仓成交了才会有它，换月卖掉后就删掉。
    symbol: str
    # 拿了几手，正数。做多还是做空记在 Position.direction 里。
    quantity: int
    # 真实的买入均价。换月时没动的那个合约，买入价也不改。
    entry_price: float
    # 一手有多大，比如螺纹钢一手 10 吨。价格 × 手数 × 一手多大 = 这些货值多少钱。
    unit: float
    # 价格最小能动多少，比如螺纹钢是 1 元/吨。只是价格的“格子大小”，和手数、钱数没关系。
    tick: float
    # 上一次知道的收盘价。刚买进时先用买入价，每天收工后再换成当天收盘价。
    # 万一这个合约某根K线没有价格，就先拿它顶一下判断止损，但不会拿它假装成交。
    last_close: float


@dataclass
class Position:
    """一个品种的仓位。里面可能有一两个具体合约（主力、次主力），方向都一样。"""

    # 整个品种做多还是做空：1 做多、-1 做空。
    direction: int
    # 这份仓位是在第几段趋势里买的。换月不变，全部卖掉时跟着一起删。
    episode: int
    # 手里拿着的具体合约，通常是主力和次主力两个，钱不够时也可能只有一个。
    # 不管几个，整个品种只占一个持仓位置。
    contracts: list[ContractPosition]


@dataclass
class PositionState:
    """每个品种的“小本子”，记着止损线、最多赚过多少、拿了多久，还有每段趋势买过几次。

    空仓的品种也有小本子，因为“这段趋势买过几次”要一直记着。
    """

    # 止损线在哪（一个价格）。价格碰到它就全部卖掉。
    # 注意：它是拿指数价和合约买入价混着算出来的，不是某一个合约的真实价格；
    # 每个合约自己的止损价 = stop × basis[这个合约]。
    # None 表示还没设止损。新买进、换月后都清空成 None；之后只会往“保护利润”的方向挪，不会往回放松。
    stop: float | None = None
    # 拿着以来最多“赚到过”多少（价格差，不是钱），从 0 开始，只会变大。
    # 老算法：用的是 2 小时指数最高价减买入价；做空也用最高价，没有换成最低价。
    mfe: float = 0.0
    # 拿着以来最多“亏到过”多少（价格差，是 0 或负数），从 0 开始，只会变小。
    # 老算法：用的是 2 小时指数最低价减买入价；做空也用最低价，没有换。
    mae: float = 0.0
    # 拿着以来经过了几次“2 小时K线收盘想一想”。新买或换月后从 0 数。不是小时数，也不是天数。
    hold: int = 0
    # 所有合约按手数加权的平均买入价。新买或换月后重新算。
    entry_price: float = 0.0
    # 合约名 → 这个合约的买入价 ÷ 基准合约的买入价。
    # 用来把同一条止损线，换算成每个合约自己的价格。
    basis: dict[str, float] = field(default_factory=dict)
    # 第几段趋势 → 这段已经成功买进过几次。只有买进真的成交了才加 1，换月不算。
    # 下面三个本子一直保留，买了卖了都不清空；新的一段趋势会用新的编号。
    episode_entries: dict[int, int] = field(default_factory=dict)
    # 第几段趋势 → 这段有没有被止损卖掉过。因为“连跌三天”卖掉的不算。
    episode_stopped: dict[int, bool] = field(default_factory=dict)
    # 第几段趋势 → 唯一一次“止损后再买回来”的机会用掉没有。
    # 只要安排了再买，机会就算用掉了；就算后来没成交，也不还回来（老规矩）。
    episode_reentry: dict[int, bool] = field(default_factory=dict)


@dataclass
class PendingAction:
    """记在便签上的“下一根K线开盘时要做的事”。这时只是想法，还没变成下单纸条。"""

    # 要做什么：enter 买进、exit 全部卖掉、roll 换月。
    kind: str
    # 买进时是想要的方向；卖掉或换月时是原来仓位的方向。1 做多、-1 做空。
    direction: int
    # 这件事属于第几段趋势；换月时用原来仓位的段号。
    episode: int
    # 是在哪根K线做的这个决定。买的时候要按这根K线的波动大小来算买多少，不能换成下一根的。
    decision_time: pd.Timestamp
    # 买进时入场模型给的分数（0～1）。好几个品种抢位置时，分数高的先买。
    # 卖掉和换月用不到，就写 0。
    probability: float = 0.0
    # 卖掉的原因，通常是 close_no_signal（连跌三天）或 stop_loss（止损）。空着就用 kind 当原因。
    reason: str = ''


def compute_beta_weights(data: MarketData, shift_result: bool = True) -> pd.DataFrame:
    """算“钱分给主力多少、分给次主力多少”。

    看最近 60 根 30 分钟K线（至少要 30 根），主力和次主力各自跟着指数动得有多紧（叫 beta）。
    主力该拿的比例 = 主力的 beta ÷ (主力的 beta + 次主力的 beta)，限制在 0.2～0.8 之间，算不出来就给 0.8。
    最后往后挪一根，保证只用已经走完的K线。
    """
    index = data.bars_30m['close'].index
    days = pd.DatetimeIndex(data.trade_dates.reindex(index).values)
    index_returns = np.log(data.bars_30m['close'].where(lambda x: x > 0)).diff()   # 指数每根涨跌了多少。
    result = pd.DataFrame(np.nan, index=index, columns=data.pool)
    for variety in data.pool:
        returns = []
        # 把每天的主力（和次主力）合约价格接成一条线。换了合约的那一根不算涨跌，免得把两个合约的价差当成涨跌。
        for mapping in (data.main_contracts, data.second_contracts):
            symbols = (mapping[variety].reindex(days).to_numpy() if variety in mapping
                       else np.full(len(index), None))
            price = pd.Series(np.nan, index=index)
            for symbol in pd.unique(pd.Series(symbols).dropna()):
                if symbol not in data.contract_bars:
                    continue             # 文件里本来就只存了一部分合约，找不到很正常。
                chosen = symbols == symbol
                price.loc[index[chosen]] = data.contract_bars[symbol]['close'].reindex(index[chosen]).values
            r = np.log(price.where(price > 0)).diff()
            changed = pd.Series(symbols, index=index).ne(pd.Series(symbols, index=index).shift())
            r.loc[changed] = np.nan       # 老规矩：只把换合约那一根抹掉，前面的不管。
            returns.append(r)
        underlying = index_returns[variety]
        variance = underlying.rolling(60, min_periods=30).var()
        beta_main = returns[0].rolling(60, min_periods=30).cov(underlying) / variance
        beta_second = returns[1].rolling(60, min_periods=30).cov(underlying) / variance
        weight = beta_main.abs() / (beta_main.abs() + beta_second.abs()).replace(0, np.nan)
        result[variety] = weight.clip(.2, .8).where(np.isfinite(weight), .8)
    return result.shift(1) if shift_result else result


class ExecutionEngine:
    """交易小管家。一条腿一个管家，管着这条腿自己的钱和仓位；10 条腿就要 10 个管家。

    每根 30 分钟K线，外面的程序要按这个顺序叫它：
    1. on_bar_open：K线刚开盘，告诉它开盘价，它把上一根想好的事变成下单纸条；
    2. 外面去下单，等全部成交后，把结果加起来；
    3. on_fills：告诉它成交结果，它才更新手里的仓位；
    4. on_bar_close：K线走完了，它检查止损、想想要不要买卖，把想法记在便签上留到下一根开盘。
    如果开盘时先卖了东西，等卖出成交后，要用同一个时间再叫一次 on_bar_open，
    这样空出来的位置才能马上拿来买新的。卖单没成交之前，它不会假设已经卖掉了。
    每包单子，外面都要等全部成交、加起来以后再告诉它，它自己不管“只成交了一部分”的情况。
    """

    def __init__(self, data: MarketData, features: Features,
                 models: dict[int, YearModel], settings: Settings | None = None):
        # 这条腿现在看到的行情。有新K线走完时，用 update_market 整个换掉。这里没有仓位和成交信息。
        self.data = data
        # 和行情配套的那些数字（趋势、入场数字、危险数字）。这里只拿来用，不在这里学习。
        self.features = features
        # 年份 → 那一年的模型。用哪一年的模型看的是“交易日属于哪一年”，晚上的夜盘别按日历日选错。
        self.models = models
        # 这条腿的设置：多少钱、最多几个品种、怎么下单等等。
        self.settings = settings or Settings()
        # 品种 → 手里真实拿着的仓位。只有券商说成交了才增减，光下单不算。
        # 一个品种就一个位置，所以 len(positions) 就是拿着几个品种。
        self.positions: dict[str, Position] = {}
        # 品种 → 小本子（止损线、最多赚过多少、每段趋势买过几次……）。空仓品种也有。
        # 判断“手里有没有”要看 positions，别看这个。
        self.states = {v: PositionState() for v in data.pool}
        # 品种 → 便签上“下一根开盘要做的事”。开盘时取出来变成下单纸条。
        self.pending: dict[str, PendingAction] = {}
        # 包编号 → 还没结束的那包下单纸条（保留最初的完整版本，用来核对回话）。
        self.plans: dict[str, OrderPlan] = {}
        # 品种 → 这个品种正在等成交的包编号。有包没结束，就不给这个品种再发新单。
        # 等着买进的品种也算占了位置，免得一下子买超了。
        self.active_by_variety: dict[str, str] = {}
        # 包编号用的计数器，每发一包新的就加 1。补单还用原来的编号。
        self._next_plan = 0
        # 上一次处理过的K线收盘时间，防止同一根K线被处理两次；None 表示还没处理过。
        self._last_close_time: pd.Timestamp | None = None
        # 现在按多少钱来算“每次买多少”（元）。默认一直是一开始的钱数，开了复利模式会每天变。
        self.capital_reference = self.settings.capital
        # 上一天收工时账户有多少钱，一开始就是初始资金。只用来算“今天涨跌了百分之几”。
        # 账户里到底有多少钱，由外面告诉它，它自己不记账。
        self.previous_equity = self.settings.capital
        # 账户曾经最多有过多少钱，只会变大。ddstop 模式用它算“从最高点亏了多少”。
        self.peak_equity = self.settings.capital
        # 每天账户涨跌了百分之几（0.01 就是 1%）。voltarget 模式用最近几天的来看波动大不大。
        self.daily_returns: list[float] = []
        # 第一次也走一遍“换行情”，把下面要用的几张表算出来。
        self.update_market(data, features)

    def update_market(self, data: MarketData, features: Features) -> None:
        """换上最新的行情和数字；手里的仓位、便签、没结束的单子都不动。"""
        if tuple(data.pool) != tuple(self.states):
            raise ValueError('更新行情时不能改变这个策略实例的品种池')
        # 换上新行情。
        self.data = data
        # 数字也一起换，不然新价格配旧数字就对不上了。
        self.features = features
        # 每个时间、每个品种，主力该拿的比例（0.2～0.8）。这里存的是没挪过的；
        # 开盘下单时会取“这根开盘之前”最后一行，效果就等于挪了一根。前面一行都没有时，全部给主力。
        self.beta_weights = compute_beta_weights(data, shift_result=False)
        # 年份 → 品种 → 每根 2 小时K线上：分数、能不能买、方向、最近走了几步、第几段趋势。
        # “能不能买”只是有资格，真买没买还要看后面。
        self.signals = {year: predict_entry(data, features, model) for year, model in self.models.items()}
        atr_percent = data.bars_30m['atr'] / data.bars_30m['close']
        # 每个品种每根 30 分钟K线“晃多大占价格的百分之几”，比如 0.005 就是 0.5%。
        # 买的时候按做决定那根K线的值来算，不能换成下一根的。
        self.atr_percent = atr_percent
        # 年份 → 一个“平时大家晃多大”的参考数：前两年里所有品种所有K线的百分比，取正中间那个。
        # 某个品种比参考晃得厉害就少买，安静就多买。没有参考数时就不调整。
        self.reference_atr = {}
        # 用交易日来分年份，夜盘按交易日算，不按日历日。
        days = data.trade_dates.reindex(atr_percent.index)
        for year in self.models:
            # 老规矩：参考数固定看前两年，不跟着“入场模型学几年”变。
            selected = (days >= pd.Timestamp(year - 3, 1, 1)) & (days < pd.Timestamp(year - 1, 1, 1))
            values = atr_percent.loc[selected].to_numpy()
            self.reference_atr[year] = float(np.nanmedian(values)) if values.size else np.nan

    def _pair(self, variety: str, day: pd.Timestamp) -> tuple[str | None, str | None]:
        """查这一天这个品种的主力、次主力合约分别是哪个。"""
        pair = []
        for mapping in (self.data.main_contracts, self.data.second_contracts):
            symbol = mapping.at[day, variety] if day in mapping.index and variety in mapping else None
            pair.append(symbol if isinstance(symbol, str) else None)
        return pair[0], pair[1]

    def _allowed(self, symbol: str, day: pd.Timestamp, price: float) -> bool:
        """这个价格能不能下单：碰到涨停或跌停就不行。"""
        upper, lower = self.data.limits.get((symbol, day), (np.nan, np.nan))
        # 老规矩：不管买还是卖，碰到涨停或跌停都不下。查不到涨跌停价就不拦。
        return not ((np.isfinite(upper) and price >= upper) or
                    (np.isfinite(lower) and price <= lower))

    def _register(self, variety: str, action: PendingAction, orders: list[Order],
                  time: pd.Timestamp) -> OrderPlan:
        """把一堆下单纸条装成一包、编上号，记下来等回话。"""
        self._next_plan += 1
        plan = OrderPlan(f'plan_{self._next_plan:06d}', variety, action.kind,
                         action.direction, action.episode, orders, action.reason or action.kind,
                         self._pair(variety, self.data.trade_date_of(pd.DatetimeIndex([time]))[0])[0], time)
        self.plans[plan.plan_id] = plan
        self.active_by_variety[variety] = plan.plan_id
        return plan

    def _entry_orders(self, variety: str, action: PendingAction, time: pd.Timestamp,
                      opens: dict[str, float]) -> tuple[list[Order], bool]:
        """算买进要下哪几张单：先算这个品种能花多少钱，再算一共几手，最后分给主力和次主力。

        返回（下单纸条, 是不是因为碰到涨跌停才没下）。
        """
        day = self.data.trade_date_of(pd.DatetimeIndex([time]))[0]
        main, second = self._pair(variety, day)
        if main is None:
            return [], False
        if second == main:
            second = None
        unit, tick = self.data.specs[variety]
        # 晃得厉害就少买、安静就多买：倍数 = 参考晃动 ÷ 这个品种现在的晃动，限制在 0.3～2.5 倍。
        sizing = 1.0
        if self.settings.sizing != 'fixed':
            volatility = self.atr_percent.at[action.decision_time, variety]
            decision_day = self.data.trade_dates.at[action.decision_time]
            reference = self.reference_atr.get(decision_day.year, np.nan)
            if np.isfinite(volatility) and volatility > 1e-9 and np.isfinite(reference):
                sizing = float(np.clip(np.clip(reference / volatility, .3, 2.5), .2, 3.0))
        # 这个品种一共买多少货值 = 钱数 × 0.6 × 上面的倍数。
        notional = self.capital_reference * self.settings.notional_per_position * sizing
        # 主力该拿的比例：取这根开盘之前最后一个算好的。
        previous = self.beta_weights.index.searchsorted(time, side='left') - 1
        weight = self.beta_weights.iloc[previous][variety] if previous >= 0 else np.nan
        weight = float(weight) if np.isfinite(weight) else 1.0
        candidates = []
        for symbol, fraction in ((main, weight), (second, 1.0 - weight)):
            if symbol is None or symbol not in opens or fraction <= 0:
                continue
            # 只用现在已经知道的开盘价。这根K线后面会怎么走还不知道，不能用。
            # 挂单模式：买就比开盘价便宜几格挂，卖就贵几格挂。
            limit = opens[symbol] - action.direction * self.settings.entry_ticks * tick
            estimate = limit if self.settings.execution_mode == 'passive' else opens[symbol]
            if not self._allowed(symbol, day, estimate):
                return [], True         # 有一个合约碰到涨跌停，这个品种这次就都不买。
            candidates.append((symbol, fraction, estimate, limit))
        if not candidates:
            return [], False
        # 算手数：只能是整数，零头舍掉。
        if len(candidates) == 1:
            # 只有一个合约能买：全部钱都给它。
            quantities = [int(notional / (candidates[0][2] * unit))]
        else:
            # 两个合约：先按比例算出“平均一手多少钱”，再算一共能买几手。
            average = sum(c[1] * c[2] * unit for c in candidates)
            total = int(notional / max(average, 1e-9))
            if total == 0:
                quantities = [0, 0]
            elif total == 1:
                # 只够买 1 手：给比例大的那个。
                quantities = [1, 0] if candidates[0][1] >= candidates[1][1] else [0, 1]
            else:
                # 够 2 手以上：按比例分，四舍五入（Python 的 round，2.5 会变成 2），两个都至少 1 手。
                first = min(max(round(total * candidates[0][1]), 1), total - 1)
                quantities = [first, total - first]
        side = 'BUY' if action.direction == 1 else 'SELL'
        return [Order(symbol, side, 'OPEN', quantity,
                      limit if self.settings.execution_mode == 'passive' else None,
                      action.reason or action.kind)
                for (symbol, _, _, limit), quantity in zip(candidates, quantities) if quantity > 0], False

    def on_bar_open(self, time, opens: dict[str, float]) -> list[OrderPlan]:
        """K线刚开盘：告诉它开盘价，它把便签上的事变成下单纸条交出来。

        先处理卖和换月，再处理买；要买的品种多时，分数高的先买。
        如果有卖单还没成交，买的事先放着，等卖完后用同一个时间再叫它一次。
        """
        time = pd.Timestamp(time)
        if any(not math.isfinite(price) or price <= 0 for price in opens.values()):
            raise ValueError('opens中的价格必须为有限正数')
        day = self.data.trade_date_of(pd.DatetimeIndex([time]))[0]
        if pd.isna(day):
            raise ValueError('开盘时间必须能映射到交易日')
        results = []
        # 排队：卖和换月排前面，买排后面；买的里面分数高的排前面。
        actions = sorted(self.pending.items(), key=lambda x: (x[1].kind == 'enter', -x[1].probability))
        for variety, action in actions:
            if variety in self.active_by_variety:
                continue                # 这个品种还有单子在等成交，先不发新的。
            if action.kind == 'enter' and any(p.kind == 'exit' for p in self.plans.values()):
                continue                # 还有卖单没成交，买的事先留在便签上，等会儿再来。
            del self.pending[variety]   # 从便签上撕下来。后面就算没发出去，这张便签也没了。
            main, second = self._pair(variety, day)
            if main is None:
                continue                # 老规矩：今天查不到主力合约，就什么都不做（卖也不做）。
            if action.kind == 'enter':
                # 已经拿着的品种 + 正在等成交的品种，加起来满了就不买。
                occupied = set(self.positions) | set(self.active_by_variety)
                if variety in occupied or len(occupied) >= self.settings.pos_cap:
                    continue
                orders, _ = self._entry_orders(variety, action, time, opens)
            elif action.kind == 'roll':
                # 换月：只卖掉“已经不是主力/次主力”的那个合约，只买“该有但手里没有”的那个合约。
                # 手里没变的那个合约，手数和买入价都不动。
                position = self.positions[variety]
                target = {s for s in (main, second) if s is not None}
                held = {c.symbol for c in position.contracts}
                opening, blocked = self._entry_orders(variety, action, time, opens)
                # 和老代码一样：先按“整套重新买”检查一遍涨跌停，碰到了就整个不换。
                if blocked:
                    continue
                side = 'SELL' if position.direction == 1 else 'BUY'
                closing = [Order(c.symbol, side, 'CLOSE', c.quantity, None, 'roll')
                           for c in position.contracts if c.symbol not in target]
                orders = closing + [o for o in opening if o.symbol not in held]
            else:
                # 全部卖掉：手里每个合约都平掉。
                position = self.positions[variety]
                _, tick = self.data.specs[variety]
                # 用开盘价；这个合约没有开盘价就用上次知道的收盘价。
                prices = {c.symbol: opens.get(c.symbol, c.last_close) for c in position.contracts}
                if self.settings.execution_mode == 'passive':
                    # 挂单模式：卖就挂高几格，买回就挂低几格。
                    prices = {symbol: price + position.direction * self.settings.exit_ticks * tick
                              for symbol, price in prices.items()}
                if any(not self._allowed(s, day, price) for s, price in prices.items()):
                    continue            # 碰到涨跌停，这次不卖。
                side = 'SELL' if position.direction == 1 else 'BUY'
                orders = [Order(c.symbol, side, 'CLOSE', c.quantity,
                                prices[c.symbol]
                                if self.settings.execution_mode == 'passive' else None,
                                action.reason) for c in position.contracts]
            if orders:
                results.append(self._register(variety, action, orders, time))
        return results

    def _stop_plan(self, variety: str, time: pd.Timestamp) -> OrderPlan | None:
        """看这根K线有没有碰到止损线。碰到了就马上交出“全部按市场价卖掉”的单子。"""
        state = self.states[variety]
        if state.stop is None:
            return None                 # 还没设止损线，就不用看。
        position = self.positions[variety]
        day = self.data.trade_dates.at[time]
        hit = False
        indicative = {}
        for contract in position.contracts:
            # 把同一条止损线换算成这个合约自己的价格。
            level = state.stop * state.basis[contract.symbol]
            bars = self.data.contract_bars.get(contract.symbol)
            bar = bars.loc[time] if bars is not None and time in bars.index else None
            if bar is None:
                # 这个合约这根没有K线：只好拿指数的最低价（做空用最高价）去比一比，先凑合判断。
                extreme = self.data.bars_30m['low' if position.direction == 1 else 'high'].at[time, variety]
                touched = np.isfinite(extreme) and (extreme - level) * position.direction <= 0
                indicative[contract.symbol] = level if touched else contract.last_close
            else:
                # 有K线：开盘就已经越过止损线，或者这根中间碰到过，都算碰到。
                extreme = bar['low'] if position.direction == 1 else bar['high']
                touched = (bar['open'] - level) * position.direction <= 0 or (extreme - level) * position.direction <= 0
                # 这里只算“大概会在什么价成交”用来查涨跌停，不会拿它当真实成交价。
                indicative[contract.symbol] = (float(bar['open']) if (bar['open'] - level) * position.direction <= 0
                                               else level if touched else float(bar['close']))
            hit = hit or touched
        # 没碰到，或者有合约碰到涨跌停卖不了，这次就先不卖。
        if not hit or any(not self._allowed(symbol, day, price) for symbol, price in indicative.items()):
            return None
        # 任何一个合约碰到了，整个品种全部卖掉。
        side = 'SELL' if position.direction == 1 else 'BUY'
        orders = [Order(c.symbol, side, 'CLOSE', c.quantity, None, 'stop_loss') for c in position.contracts]
        action = PendingAction('exit', position.direction, position.episode, time, reason='stop_loss')
        return self._register(variety, action, orders, time)

    def on_bar_close(self, time) -> list[OrderPlan]:
        """K线走完了：先看止损，再在 2 小时K线收盘时想想要不要买卖、换月。

        止损碰到了就马上交出卖单；其他想法都写在便签上，留到下一根开盘再做。
        """
        time = pd.Timestamp(time)
        if time not in self.data.trade_dates.index:
            raise ValueError('收盘时间必须在该相位的30min行情轴上')
        if self._last_close_time is not None and time <= self._last_close_time:
            raise ValueError('每根已完成bar只能按时间顺序处理一次')
        self._last_close_time = time
        day = self.data.trade_dates.at[time]
        if pd.isna(day):
            return []                    # 这个时间不属于任何交易日（比如凌晨的空档），老规矩直接跳过。
        immediate = []
        # 第一步：每根 30 分钟K线都看一次止损。正在等成交的品种先不管，免得重复下单。
        for variety in list(self.positions):
            if variety not in self.active_by_variety:
                plan = self._stop_plan(variety, time)
                if plan is not None:
                    immediate.append(plan)
        # 第二步：只在每个品种自己的 2 小时K线收盘时，才想“要不要买卖”。
        for variety in self.data.pool:
            if variety in self.active_by_variety or variety in self.pending:
                continue
            close2 = self.data.bars_2h['close'][variety]
            if time not in close2.index or not np.isfinite(close2.at[time]):
                continue                 # 现在不是这个品种的 2 小时K线收盘，跳过。
            state = self.states[variety]
            if variety in self.positions:
                position = self.positions[variety]
                # ① 要不要换月？
                main, second = self._pair(variety, day)
                target = {s for s in (main, second) if s is not None}
                held = {c.symbol for c in position.contracts}
                # 手里有合约已经不是主力/次主力了 → 换。
                roll = bool(target and target != held and held - target)
                # 手里的都还在名单上，但名单上还有没拿的，而且手里有合约快到期了 → 也换。
                if target and target != held and not roll:
                    roll = any(c.symbol in self.data.days_to_expiry and
                               day in self.data.days_to_expiry[c.symbol].index and
                               self.data.days_to_expiry[c.symbol].at[day] < self.settings.roll_days
                               for c in position.contracts)
                if self.settings.roll_guard and roll:
                    self.pending[variety] = PendingAction('roll', position.direction, position.episode, time)
                    continue             # 要换月就先换，这一次不看连跌三天和危险模型。
                # ② 更新小本子：现在赚多少、最多赚过多少、最多亏过多少、拿了多久。
                direction = position.direction
                current = direction * (close2.at[time] - state.entry_price)
                # 老算法：用的是指数的最高、最低价减合约的买入价；做空也没有对调最高和最低。
                state.mfe = max(state.mfe, direction * (self.data.bars_2h['high'].at[time, variety] - state.entry_price))
                state.mae = min(state.mae, direction * (self.data.bars_2h['low'].at[time, variety] - state.entry_price))
                state.hold += 1
                # ③ 连跌三天（做空就是连涨三天）就走，这条规则叫 Rev2。
                daily = self.data.daily_close[variety].dropna()
                # 只用已经收盘的日子。白天 15:00 以后，今天才算收盘；晚上的夜盘不能偷看第二天的收盘价。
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
                # ④ 问危险模型：“利润是不是要吐回去了？”越危险，止损线就放得越近、往前挪得越快。
                atr = self.data.bars_2h['atr'].at[time, variety]
                model = self.models.get(day.year)
                if model is not None and model.danger_model is not None and np.isfinite(atr):
                    vector = danger_vector(current, state.mfe, state.mae, state.hold, atr,
                                           self.features.danger_context[variety].loc[time])
                    if vector is not None:
                        probability = float(model.danger_model.predict_proba([vector])[0, 1])
                        # 危险程度分 4 档：<0.78 没事；0.78～0.92 第 1 档；0.92～0.99 第 2 档；≥0.99 第 3 档。
                        level = 0 if probability < .78 else 1 if probability < .92 else 2 if probability < .99 else 3
                        if level:
                            # 止损线离“最多赚到过的位置”退回几个 ATR：档位越高退得越少（4 → 3 → 1.5）。
                            buffer = {1: 4.0, 2: 3.0, 3: 1.5}[level]
                            # 一次最多往前挪几个 ATR：档位越高挪得越多（0.1 → 0.25 → 0.5）。
                            advance = {1: .10, 2: .25, 3: .50}[level]
                            desired = state.entry_price + direction * state.mfe - direction * buffer * atr
                            if state.stop is None:
                                state.stop = desired       # 第一次设止损：直接放到想要的位置。
                            else:
                                # 之后只往保护利润的方向挪，而且一次不超过 advance 个 ATR；不会往回放松。
                                change = max(0.0, min((desired - state.stop) * direction, advance * atr))
                                state.stop += direction * change
                            # 止损线挪了以后，马上看看这根K线是不是已经碰到了。碰到就按市场价卖，成交价等券商说。
                            plan = self._stop_plan(variety, time)
                            if plan is not None:
                                immediate.append(plan)
                continue                 # 手里有仓位的品种到这里就结束；卖没卖掉要等券商回话。
            self._queue_entry(variety, time)   # 手里没有这个品种：看看要不要买。
        return immediate

    def _queue_entry(self, variety: str, time: pd.Timestamp) -> None:
        """看看这个空仓品种要不要买。要买就写在便签上，下一根开盘再下单。

        规矩：同一段趋势里，第一次可以买；如果被止损卖掉过，还能再买回来一次，
        但要求最近这几根K线是顺着趋势往前走的（move > 0）。
        """
        day = self.data.trade_dates.at[time]
        signals = self.signals.get(day.year)
        if signals is None or time not in signals[variety].index:
            return
        row = signals[variety].loc[time]
        if not bool(row['eligible']) or not np.isfinite(row['episode']) or row['episode'] < 0:
            return                      # 没资格，或者昨天不在趋势里，不买。
        state = self.states[variety]
        episode = int(row['episode'])
        first = state.episode_entries.get(episode, 0) == 0          # 这段趋势还没买成过。
        reentry = (state.episode_stopped.get(episode, False) and    # 这段被止损过，
                   not state.episode_reentry.get(episode, False) and   # 再买的机会还没用，
                   np.isfinite(row['move']) and row['move'] > 0)       # 而且最近在往前走。
        if first or reentry:
            if not first:
                state.episode_reentry[episode] = True       # 老规矩：写上便签那一刻，再买的机会就算用掉了。
            self.pending[variety] = PendingAction('enter', int(row['direction']), episode,
                                                  time, float(row['probability']))

    def on_fills(self, plan_id: str, fills: list[Fill]) -> None:
        """券商说“这包单子全成交了”：这时才真正更新手里的仓位和小本子。

        外面要先把这包里每张单的成交都加起来，一次告诉它；只成交一部分的情况它不管。
        """
        plan = self.plans[plan_id]
        # 核对：回话里的每张单要和当初下的单一一对上，手数一样，价格是正常的正数。
        expected = {(o.symbol, o.side, o.offset): o.quantity for o in plan.orders}
        actual = {(f.symbol, f.side, f.offset): f.quantity for f in fills}
        if (len(actual) != len(fills) or actual != expected or
                any(not math.isfinite(f.price) or f.price <= 0 for f in fills)):
            raise ValueError('fills必须是该计划所有订单的完整汇总成交，均价为有限正数')
        variety = plan.variety
        state = self.states[variety]
        if plan.kind == 'enter':
            # 买进成交了：新开一份仓位，这段趋势“买过的次数”加 1。
            self.positions[variety] = Position(plan.direction, plan.episode, [])
            state.episode_entries[plan.episode] = state.episode_entries.get(plan.episode, 0) + 1
        if plan.kind == 'exit':
            # 全部卖掉了：如果是止损卖的，记下“这段趋势被止损过”；然后删掉仓位、清掉止损线。
            if plan.reason == 'stop_loss':
                state.episode_stopped[plan.episode] = True
            del self.positions[variety]
            state.stop = None
        else:
            # 买进或换月：先去掉卖掉的合约，再加上新买的合约。
            position = self.positions[variety]
            closed = {f.symbol for f in fills if f.offset == 'CLOSE'}
            position.contracts = [c for c in position.contracts if c.symbol not in closed]
            unit, tick = self.data.specs[variety]
            for fill in fills:
                if fill.offset == 'OPEN':
                    position.contracts.append(ContractPosition(fill.symbol, fill.quantity, fill.price,
                                                               unit, tick, fill.price))
            if position.contracts:
                # 重新算平均买入价和各合约的换算比例；止损线、最多赚过、最多亏过、拿了多久都清零重来。
                # 换月时没动的那个合约，还是用它原来的买入价和手数。
                total = sum(c.quantity for c in position.contracts)
                state.entry_price = sum(c.entry_price * c.quantity for c in position.contracts) / total
                reference = next((c.entry_price for c in position.contracts if c.symbol == plan.reference_symbol), position.contracts[0].entry_price)
                state.basis = {c.symbol: c.entry_price / reference for c in position.contracts}
                state.stop, state.mfe, state.mae, state.hold = None, 0.0, 0.0, 0
            else:
                del self.positions[variety]
                state.stop = None
        # 这包单子结束了，从“等回话”的名单上划掉。
        del self.plans[plan_id]
        del self.active_by_variety[variety]
        if plan.reason == 'stop_loss' and plan.created_at == self._last_close_time:
            close2 = self.data.bars_2h['close'][variety]
            if plan.created_at in close2.index and np.isfinite(close2.at[plan.created_at]):
                # 止损卖单在同一根 2 小时K线里就成交了：马上看看能不能再买回来，下一根开盘买。
                # 回话来得太晚、K线都过去了，就不追着补。
                self._queue_entry(variety, plan.created_at)

    def on_rejected(self, plan_id: str) -> None:
        """这包单子一手都没成交、已经作废了，就叫这个。只要成交了哪怕一点点，就不能用它。"""
        plan = self.plans.pop(plan_id)
        del self.active_by_variety[plan.variety]

    def on_unfilled_at_bar_end(self, plan_id: str, time,
                               current_prices: dict[str, float],
                               remaining_orders: list[Order] | None = None) -> OrderPlan | None:
        """挂单模式下，K线走完了还没成交的部分：外面先撤单，再叫它，它给出“按市场价补上”的单子。

        remaining_orders 不填，表示整包都没成交。换月时可能卖旧合约已经成交、买新合约还没成交，
        这时只把没成交的那几张（和剩下的手数）传进来。
        最后外面要把原来的成交和补单的成交按每张原单加起来，再用原来的包编号叫一次 on_fills。
        """
        original = self.plans[plan_id]
        if self.settings.execution_mode != 'passive':
            raise ValueError('该接口用于被动订单窗口结束后的补单')
        remaining = original.orders if remaining_orders is None else remaining_orders
        # 核对：剩下的单必须是原来那包里的，手数不能超过原来的。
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
            return None                  # 碰到涨跌停就先不补，原来那包继续挂着；已经成交的部分不会撤回。
        # 手数就是还没成交的那些，不重新算。
        orders = [Order(o.symbol, o.side, o.offset, o.quantity, None, o.reason) for o in remaining]
        return OrderPlan(original.plan_id, original.variety, original.kind, original.direction,
                         original.episode, orders, original.reason, original.reference_symbol,
                         original.created_at)

    def on_day_end(self, equity: float) -> None:
        """每天收工时，外面告诉它账户现在有多少钱。它据此调整“以后每次买多少”，自己不记账。"""
        if not math.isfinite(equity) or equity <= 0:
            raise ValueError('equity必须为有限正数')
        if self._last_close_time is not None:
            # 记下手里每个合约今天的收盘价，万一明天某根K线没有价格，就先用它。
            day = self.data.trade_dates.at[self._last_close_time]
            for position in self.positions.values():
                for contract in position.contracts:
                    price = self.data.daily_contract_close.get((contract.symbol, day), np.nan)
                    if np.isfinite(price):
                        contract.last_close = float(price)
        self.daily_returns.append(equity / self.previous_equity - 1.0)   # 今天涨跌了百分之几。
        self.previous_equity = equity
        self.peak_equity = max(self.peak_equity, equity)
        # 按设置里选的模式，算一个倍数：以后每次买的量 = 一开始的钱 × 这个倍数 × ……
        mode = self.settings.compound
        multiplier = 1.0
        if mode == 'full':
            multiplier = equity / self.settings.capital                  # 钱涨几倍，就买几倍。
        elif mode == 'gamma':
            multiplier = (equity / self.settings.capital) ** self.settings.compound_gamma   # 涨得慢一点。
        elif mode == 'voltarget' and len(self.daily_returns) >= self.settings.compound_vol_window:
            # 最近每天涨跌晃得越厉害，倍数越小。
            deviation = np.std(self.daily_returns[-self.settings.compound_vol_window:], ddof=1)
            multiplier = self.settings.compound_target_vol / deviation if deviation > 1e-9 else 1.0
        elif mode == 'ddstop':
            # 从最高点亏得越多，倍数越小，像踩刹车。
            drawdown = 1.0 - equity / self.peak_equity
            multiplier = (max(1.0 - drawdown / self.settings.compound_dd_stop, 0.0)
                          if self.settings.compound_dd_stop > 1e-9 else 1.0)
        if mode == 'off':
            self.capital_reference = self.settings.capital
        else:
            # 倍数夹在最小值和最大值之间。老规矩：voltarget 的 0.20 没有换算成“一年”的口径。
            self.capital_reference = self.settings.capital * float(np.clip(
                multiplier, self.settings.compound_floor, self.settings.compound_cap))
