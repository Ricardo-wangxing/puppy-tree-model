"""策略的“设置面板”：能调的数字都在这里；设置做好后就不能再改，想试别的数字就新建一份。"""

from dataclasses import dataclass
from typing import Literal


# 下面是喂给“入场模型”的 7 个数字，顺序不能乱：模型只记得“第几个数”，不认名字。
# 好比排队领糖，换了位置就领错了。
ENTRY_FEATURES = (
    'root_age',        # 昨天为止，这一波趋势已经走了几天。刚开始的那天算 0。
    'lag_dstar',       # 昨天要往回看几天的收盘价，才能看出“它一直在往一个方向走”。数字小=最近走得很顺。
    'lag_root_er',     # 昨天这段走势有多“直”：0 是原地乱晃，1 是一条直线。
    'aligned_ma_dev',  # 昨天价格离 60 日平均价有多远，并按趋势方向换算：顺着趋势回落得越多，数字越大。
    'pullback',        # 最近 20 根 2 小时 K 线里，价格从最好的位置往回退了多少步（1 步=1 个 ATR）。
    'er',              # 最近 20 根 2 小时 K 线走得有多“直”，和上面 lag_root_er 一样的算法，只是看得更近。
    'move',            # 最近 6 根 2 小时 K 线顺着趋势走了几步；正数=在往前走，负数=在往回退。
)
# “ATR”可以理解成“这个品种平时一根 K 线大概晃多大”，拿它当尺子，
# 这样螺纹钢和铜这种价格差很多的品种也能用同一把尺子比较。

# 下面是喂给“危险模型”的 13 个数字。前 5 个说的是“我手里这笔仓位现在怎么样”，
# 后 8 个说的是“这个品种现在的行情怎么样”。顺序同样不能乱。
DANGER_FEATURES = (
    'retracement',        # 已经吐回去了多少利润：曾经最多赚到的 减去 现在赚的，用 ATR 当尺子量。
    'mfe_atr',            # 拿着这笔仓位以来，最多时赚到过几个 ATR。（空头这里沿用旧算法，见 model.py 说明）
    'current_profit_atr', # 现在赚（或亏）了几个 ATR。只是价格差，不是账户里的钱。
    'mae_atr',            # 拿着以来，最多时亏到过几个 ATR，写成正数。（空头同样沿用旧算法）
    'age_2h',             # 拿了多少根 2 小时 K 线了。换月时重新从 0 数。
    'move_2h',            # 最近 2 根 2 小时 K 线顺着趋势走了几步。名字里的 “2h” 是老名字，其实是“2 根”。
    'move_6h',            # 最近 6 根 2 小时 K 线顺着趋势走了几步（不是 6 个小时）。
    'move_12h',           # 最近 12 根 2 小时 K 线顺着趋势走了几步（不是 12 个小时）。
    'vol_ratio',          # 现在比平时晃得厉害还是安静：当前 ATR ÷ 最近 24 根的平均 ATR，至少要有 8 根才算。
    'root_age',           # 和入场模型里同名的那个一样：昨天为止趋势走了几天。
    'lag_dstar',          # 和入场模型里同名的那个一样。
    'lag_root_er',        # 和入场模型里同名的那个一样。
    'local_er',           # 就是入场模型里的 er：最近 20 根 2 小时 K 线走得有多直。
)


@dataclass(frozen=True)
class Settings:
    """一条“腿”用的全部设置。策略一共跑 10 条腿，每条腿有自己的一份钱、一份模型、一份仓位，互不干扰。"""

    # 这条腿一开始有多少钱（人民币元）。只用来算“每次买多少”，不是账户里实时剩的钱。
    capital: float = 1_000_000.0
    # 同一时间最多拿几个品种。一个品种就算同时拿了两个月份的合约，也只占 1 个位置。
    pos_cap: int = 4
    # 每个品种先分到“总钱数 × 这个比例”的货值，再按波动大小打折或加倍。它不是保证金比例，也不是止损比例。
    notional_per_position: float = 0.60
    # 入场模型由几棵小树一起投票（取平均）。写 0 或 1 就只用一棵树。
    entry_bag: int = 30
    # 每棵小树练习时随机抽题的“骰子种子”。种子固定，每次跑出来的结果就一模一样。
    bag_seed: int = 12345
    # 入场模型用前面几年的数据来学。要交易 Y 年时：学 [Y-3, Y-1) 这两年，再用 Y-1 这一年来定门槛。
    # 危险模型用这三年一起学；按波动定仓位用的参考数字固定看两年，不跟着这里变。
    train_years: int = 2
    # atr_r2：晃得厉害的品种少买、安静的品种多买；fixed：每个品种都买一样多的货值。
    sizing: Literal['atr_r2', 'fixed'] = 'atr_r2'
    # 要不要自动换月。期货合约会到期，像牛奶有保质期，快过期就要换成新的那个月份。
    roll_guard: bool = True
    # 合约离到期还剩不到这么多天（按日历天数，周末也算）就考虑换月。手里拿的正好就是该拿的那一对时不换。
    roll_days: int = 30
    # mkt：直接按市场价买卖；passive：先挂一个稍微划算一点的价格等别人来成交，等不到再按市场价补。
    execution_mode: Literal['mkt', 'passive'] = 'mkt'
    # 挂单买入时比开盘价便宜几格挂、卖出时贵几格挂。“1 格”是这个品种价格能变动的最小一步。
    entry_ticks: int = 1
    # 普通平仓时让几格：卖出挂高一点，买回挂低一点。止损不挂单，直接按市场价走。
    exit_ticks: int = 2

    # 下面这些决定“赚了钱以后每次买多少要不要跟着变”。账户里有多少钱由外面每天告诉策略，策略自己不算。
    # off：永远按一开始的钱数买；full：钱涨了多少，买的量就跟着涨多少；gamma：涨得慢一点；
    # voltarget：最近账户波动大就少买；ddstop：从最高点亏得越多，买得越少，像踩刹车。
    compound: Literal['off', 'full', 'gamma', 'voltarget', 'ddstop'] = 'off'
    # gamma 模式用：买的量倍数 = (现在的钱 ÷ 一开始的钱) 的这个次方。0.5 就是开平方，钱翻 4 倍只买 2 倍。
    compound_gamma: float = 0.5
    # voltarget 模式看最近多少天的涨跌来判断“最近晃不晃”。天数不够时先不调整。
    compound_vol_window: int = 20
    # voltarget 模式的分子：倍数 = 这个数 ÷ 最近每天涨跌的标准差。沿用旧算法，没有换算成“一年”的口径，
    # 所以 0.20 不是“一年波动 20%”的意思。
    compound_target_vol: float = 0.20
    # ddstop 模式用：倍数 = max(1 - 从最高点亏掉的比例 ÷ 这个数, 0)。亏 5% 时倍数是 0.5，亏到 10% 就是 0。
    compound_dd_stop: float = 0.10
    # 除了 off 以外，倍数最少不能低于这个数。就算刹车踩到底，也还按 0.25 倍买。
    compound_floor: float = 0.25
    # 除了 off 以外，倍数最多不能超过这个数，防止越滚越大。
    compound_cap: float = 3.0

    def __post_init__(self):
        # 设置刚做好时检查一次填得对不对；后面的代码就放心用，不再一遍遍检查。
        if self.capital <= 0 or self.pos_cap < 1 or self.train_years < 1:
            raise ValueError('capital、pos_cap、train_years必须为正数')
        if self.sizing not in ('atr_r2', 'fixed'):
            raise ValueError('sizing只支持atr_r2或fixed')
        if self.execution_mode not in ('mkt', 'passive'):
            raise ValueError('execution_mode只支持mkt或passive')
        if self.compound not in ('off', 'full', 'gamma', 'voltarget', 'ddstop'):
            raise ValueError('未知的资金预算模式')
