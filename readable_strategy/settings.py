"""当前策略的参数入口；实例创建后不再从环境变量读取或修改参数。"""

from dataclasses import dataclass
from typing import Literal


# 顺序就是树模型训练、预测时输入列的顺序，不能只换列名而不换公式。
ENTRY_FEATURES = (
    'root_age',        # 前一交易日趋势段已持续的交易日数，新段从0计数。
    'lag_dstar',       # 前一交易日Root选中的回看周期，单位为日收盘根数。
    'lag_root_er',     # 前一交易日上述周期的路径效率，净位移绝对值/累计路径长度。
    'aligned_ma_dev',  # 前日(MA60-日收盘)/日ATR，再乘前日趋势方向；无价格单位。
    'pullback',        # 近20根2h的趋势方向回撤幅度/2h ATR；无价格单位。
    'er',              # 本品种近20根2h的路径效率，表示走势的方向一致程度。
    'move',            # 趋势方向×近6根2h收盘位移/2h ATR；正数表示顺势推进。
)

# 前五项随持仓变化，后八项描述该品种当前的市场环境。
DANGER_FEATURES = (
    'retracement',        # (累计有利位移-当前方向化位移)/当前ATR，衡量利润回吐。
    'mfe_atr',            # 累计有利位移/当前ATR；沿用旧版空头也使用high的约定。
    'current_profit_atr', # 当前方向化价格位移/当前ATR，并非账户资金收益率。
    'mae_atr',            # -累计不利位移/当前ATR；沿用旧版空头也使用low的约定。
    'age_2h',             # 持仓后经历的2h状态更新次数，换月重置时重新从0计数。
    'move_2h',            # 旧字段名；实际为方向化的过去2根2h位移/当前ATR。
    'move_6h',            # 旧字段名；实际回看6根2h bar，不是6个自然小时。
    'move_12h',           # 旧字段名；实际回看12根2h bar，不是12个自然小时。
    'vol_ratio',          # 当前2h ATR/近24根2h ATR均值，均值至少需要8根有效bar。
    'root_age',           # 前一交易日趋势段年龄，与Entry中的同名列一致。
    'lag_dstar',          # 前一交易日Root回看周期，与Entry中的同名列一致。
    'lag_root_er',        # 前一交易日Root路径效率，与Entry中的同名列一致。
    'local_er',           # 本品种2h路径效率，即Entry中的er列。
)


@dataclass(frozen=True)
class Settings:
    """一条采样相位的策略参数。十条腿使用独立实例，不共享持仓或模型。"""

    # 单腿初始资金基准，单位为人民币元；用来计算名义预算，不代表实时现金余额。
    capital: float = 1_000_000.0
    # 单腿最多同时占用的品种名额；一个品种内的主次两合约合计占一个名额。
    pos_cap: int = 4
    # 单品种基准名义金额占资金基准的比例，之后再乘ATR权重；不是保证金率或止损率。
    notional_per_position: float = 0.60
    # Entry装袋子树数量；每棵使用有放回抽样，0或1时退回单棵决策树。
    entry_bag: int = 30
    # 装袋抽样的随机种子；固定它便于复现，各子树另使用其编号作为树的随机种子。
    bag_seed: int = 12345
    # Entry训练窗长度（年）。目标年Y默认训练[Y-3,Y-1)，再用[Y-1,Y)验证。
    # Danger使用训练与验证合并的区间；ATR仓位参考窗仍固定为两年，不跟随此值变化。
    train_years: int = 2
    # atr_r2按相对波动率调整各品种名义预算；fixed仅使用资金基准×上述名义比例。
    sizing: Literal['atr_r2', 'fixed'] = 'atr_r2'
    # 是否开启换月检查；只更换淡出当前主次pair的子腿，保留其他子腿原价和手数。
    roll_guard: bool = True
    # 剩余到期天数低于此值时满足到期类换月条件，单位为日历天；pair==持仓时仍不换。
    roll_days: int = 30
    # mkt输出市价意图；passive输出退让价格的限价单，未成交部分由外部撤单后补市价。
    execution_mode: Literal['mkt', 'passive'] = 'mkt'
    # 被动开仓相对下一bar开盘退让的tick数：买入挂低、卖出挂高。
    entry_ticks: int = 1
    # 被动普通平仓退让的tick数：平多卖出挂高、平空买入挂低；止损仍为市价意图。
    exit_ticks: int = 2

    # 以下资金预算模式来自原策略；权益由外部账户在日终提供，不在此计算PnL。
    # off固定预算；full随权益等比例增长；gamma部分复利；voltarget按波动调节；ddstop按回撤刹车。
    compound: Literal['off', 'full', 'gamma', 'voltarget', 'ddstop'] = 'off'
    # gamma模式的幂指数：预算倍数=(当前权益/初始资金)**gamma，0.5表示开平方增长。
    compound_gamma: float = 0.5
    # voltarget计算日收益标准差的最近交易日数量；历史不足时暂不缩放预算。
    compound_vol_window: int = 20
    # voltarget预算倍数的分子；保留原式直接除以日收益标准差，没有年化换算。
    # 因此0.20不能直接解释为“目标年化波动率20%”。
    compound_target_vol: float = 0.20
    # ddstop的回撤尺度：预算倍数=max(1-当前权益回撤/此值, 0)，回撤按历史权益峰值计算。
    compound_dd_stop: float = 0.10
    # 非off模式下资金预算/初始资金的最低倍数；即使回撤刹车到0，最终仍受此下限约束。
    compound_floor: float = 0.25
    # 非off模式下资金预算/初始资金的最高倍数，限制复利或波动缩放后的预算扩张。
    compound_cap: float = 3.0

    def __post_init__(self):
        # 参数只在这个公开边界校验一次；执行和训练函数内部不反复核对配置。
        if self.capital <= 0 or self.pos_cap < 1 or self.train_years < 1:
            raise ValueError('capital、pos_cap、train_years必须为正数')
        if self.sizing not in ('atr_r2', 'fixed'):
            raise ValueError('sizing只支持atr_r2或fixed')
        if self.execution_mode not in ('mkt', 'passive'):
            raise ValueError('execution_mode只支持mkt或passive')
        if self.compound not in ('off', 'full', 'gamma', 'voltarget', 'ddstop'):
            raise ValueError('未知的资金预算模式')
