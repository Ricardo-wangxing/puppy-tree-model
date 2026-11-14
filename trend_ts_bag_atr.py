# -*- coding: utf-8 -*-
"""树模型趋势策略 · 纯时序全品种版【初稿·装袋+ATR风险平价】(77全品种池 · 去截面 · 按品种时段覆盖 · 持有上限4)。

★★ 本初稿 = 上述"纯时序全品种版"定稿 + 两项已采纳改进(其余策略逻辑逐行不变), 并就近复制依赖模块:
   (A) **Entry 树由单树改为装袋 B=30**(训练实验 EXP4 的 ent_bag30, 已过 10 腿组合复核):
       每棵 depth-3 子树在"自助采样样本"上训练, prob=子树均值, feature_importances_=子树均值
       → 平滑"可压缩装袋方差", 属纯风险侧(曲线更平滑)改进。
       开关 TS_ENTRY_BAG(默认 30; 置 0/1 = 退回定稿单树, 逐分钱等价, 供幂等校验)。
   (B) **开仓名义额由"静态 60 万"改为 ATR 风险平价 R2**(仓位研究 §7.3 首选项):
       notional = CAPITAL×LEV_PER_POS×clip(ref_Y/atr%, 0.3, 2.5), 再全局 clip[0.2,3.0];
       atr%=30min ATR/close(该品种自身、决策 bar 处已完成值), ref_Y=训练窗[Y-3,Y-1)内"池内
       atr%"中位数(逐年, 因果)。开关 TS_SIZING(默认 'atr_r2'; 置 'fixed' = 退回定稿口径)。
   (C) **数据层按品种真实交易时段过滤"非交易时段脏 bar"**(见 `_deps/ts_data.py` 的
       `TS_SESSION_FILTER`, 默认 1 = 只保留各品种名义真实时段; 置 0 = 含脏数据的定稿同源口径)。

★ 本文件 = "全品种版"(`树模型趋势策略全品种/trend_xsec_all.py`)的**纯时序改造版**。
  两版是同一策略族, 本版按用户要求**去掉全部截面特征**, 于是特征计算不再需要跨品种时间对齐,
  时间网格随之**由"公共日盘时间点"放开为"按品种自身交易时段覆盖"(夜盘/凌晨盘亦可调仓)**。

与全品种版的三处差别(其余逐行一致):

  1) **去掉 7 个池内截面因子** → Entry 特征只剩该品种自身的时序特征 7 维:
     `root_age, lag_dstar, lag_root_er, aligned_ma_dev, pullback, er, move`。
     其中 `root_age/lag_dstar/lag_root_er/aligned_ma_dev` 来自该品种的**日线**(as-of + shift1),
     `pullback/er/move` 来自该品种的**2h 序列**; Danger 上下文特征 (`move_2h/6h/12h`、`vol_ratio`
     等) 原本就只依赖该品种自身序列, 未变。
     原截面因子 `xl/nc/carry_al/coskew_al/leadlag/mkt_sync/ac2h` 全部移除(不再调用 factor_layer,
     也不再需要 `factors_daily.pkl` / `index_30min.pkl` / `index_2h.pkl`)。

  2) **时间网格按品种覆盖(含夜盘/凌晨盘)**:
     `_shift_30min` 不再叠加日盘掩码 → 30min 网格 = 全部品种全部时段的并集;
     2h 决策网格沿用"整点对齐"公式 → 每个品种只在自己有 bar 的 2h 桶上出现。
     某品种的**实际入场触发点** = (该品种自身 2h 桶标签) ∩ (30min bar 标签):
       框架既有口径: 午休跨桶 13:00 桶(仅含 11:30 那根)标签无同刻 30min bar → 不触发入场
       (其 2h 状态仍参与标签构造与 Danger 训练); 3:00 桶同理(且 `map_trade_date` 对 03:00
       无覆盖 → NaT), 02:00/02:30 的 bar 仍参与 ATR/止损判定。
     各品种覆盖**由数据源中该品种的实际 bar 决定**(非按 variety_book 名义分组), 实测样例:
       jd / SF(无夜盘, 仅日盘): 11:00 / 15:00;
       TA / m / y(普通夜盘, 至 23:00): 23:00 / 11:00 / 15:00;
       cu / al / ni(加长夜盘, 至次日 01:00): 01:00 / 23:00 / 11:00 / 15:00;
       au / ag / sc(超长夜盘, 至次日 02:30): 01:00 / 23:00 / 11:00 / 15:00;
     ★数据源稀疏记录(与定稿同源, 非真实交易时段): j/p/bu/rb/hc/a/b/i/jm/m/y 等**非凌晨盘**品种,
       其数据源仅在**少数交易日**另含 00:00~02:30 的 bar(实测 j/p 199 天、bu/rb/hc 315 天、
       a/b/i/jm/m/y 82 天, 相对全期约 3%~11%, 样本自 2014-12-27 起) → 这些日子会额外出现
       01:00 触发点。定稿与本初稿同源处理(数据驱动、不对该稀疏 bar 做特殊剔除), 此处如实标注
       —— 注意这些品种**不应**按"凌晨盘品种"理解。
     实测 30min 网格时刻分布 = {0,1,2, 9,10,11,14,15, 21,22,23}; 夜盘/凌晨 30min bar 33567 根
     (对比全品种版公共日盘网格的 0 根); 2h 桶标签分布 = {01:00, 03:00, 11:00, 13:00, 15:00, 23:00}。
     注: 30min/2h 的**交易日归属**由 `data_layer.map_trade_date` 决定(夜盘 21:00–24:00 与
     凌晨 00:00–02:30 归次一交易日), 日线收盘仍取该交易日 15:00 的日盘收盘。

  3) **入场由"截面 top2"改为"逐品种独立判定"**:
     `run_folds_aw` 不再做跨品种排序取前 N, 而是对**每个品种**独立判定
     `prob ≥ thr 且 Root 方向有效 且通过 Y02 流动性门` → 该 (bar, 品种) 取得入场资格。
     这使单腿并发持仓上限 `POS_CAP` 第一次被**结构性打满**(截面版只有 top2 可能触发),
     故 `simulate_leg` 在多个品种同时触发时**按 Entry 信号强度(prob)降序填格**
     (先执行出场动作腾格, 再填入场), 避免结果被"遍历顺序靠前的品种"系统性占位。

沿用不变(与全品种版/夜盘版/日盘版一致): 品种池 77(剔中金所)、Y02 流动性门(前一日收盘 as-of)、
  10 腿 3min 相位错位、每腿独立错位 30min/2h 网格(特征/标签/Root/Episode 重算 + Entry/Danger 重训)、
  指数侧与合约侧同相位、品种内主力/次主力 β 系数比双合约、执行层默认关闭(市价成交)、
  框架成本口径(费万1+1tick滑点)、`POS_CAP=4`、`LEV_PER_POS=0.60`。

因果约束: 全部特征/β系数/主力映射/流动性掩码均 shift(1)/as-of; 训练仅 [Y-3,Y-1),
          阈值仅 [Y-1,Y), 测试年 [Y,Y+1) 不参与任何选择。
运行: python trend_ts_bag_atr.py [--legs-only|--ablation|--portfolio-only|--viz-only]  (依赖就近复制于 _deps/)
输出: ./ts_xsec/leg_k/ | ./ts_xsec/portfolio/
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

_HERE = os.path.dirname(os.path.abspath(__file__))
# ★初稿: 依赖模块(config/data_layer/metrics/variety_book/trade_calendar/puppy_core/
#   trend_strategy/ts_data/viz_ts)均已"就近复制"到本目录 _deps/ → 只依赖本文件夹, 不污染他处
_DEPS = os.path.join(_HERE, '_deps')
for _p in (_HERE, _DEPS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ts_data as D                                                       # noqa: E402
import puppy_core as P                                                    # noqa: E402
import trend_strategy as T                                                # noqa: E402

# ---- 对照实验开关(仅通过环境变量启用; 默认 = 定稿口径) ----
# TS_POS_CAP: 单腿并发持仓上限。定稿 = 4 → 输出 ts_xsec/; 取 2/3 → 输出 ts_xsec_pc{N}/,
#             不覆盖定稿结果(腿级 meta.json 断点续跑按各自目录判定, 两套互不干扰)。
POS_CAP = int(os.environ.get('TS_POS_CAP', '4'))
# TS_XROOT: 覆盖输出根目录(用于把"换月守卫版/审计版"写到独立目录, 不覆盖定稿 ts_xsec/)
XROOT = os.environ.get('TS_XROOT') or os.path.join(
    _HERE, 'ts_xsec' if POS_CAP == 4 else f'ts_xsec_pc{POS_CAP}')
PORT_ROOT = os.path.join(XROOT, 'portfolio')
ABL_ROOT = os.path.join(XROOT, 'ablation')
os.makedirs(XROOT, exist_ok=True)

POOL = list(D.ALL_POOL)        # 全品种池(非中金所 77 品种; 含仅日盘+全部夜盘品种)
CAPITAL = T.CAPITAL
BACKTEST_START = T.BACKTEST_START
END = T.END

# ---- 全天候/执行/仓位参数 ----
N_LEGS = 10                # 3min 间隔 × 10 = 覆盖 30min 一个完整周期
PHASE_STEP = 3             # 腿间隔(分钟)
# POS_CAP 定义在文件头(由环境变量 TS_POS_CAP 决定; 定稿 = 4, 对照实验可切 2/3)
LEV_PER_POS = 0.60         # 单仓名义 = 腿资金 × 60%(合约级整数手)
ENTRY_TICKS = 1            # 入场被动挂单偏移(tick)
EXIT_TICKS = 2             # 出场被动挂单偏移(tick)
BETA_WINDOW = 60           # β 滚动回归窗(30min根)
BETA_CLIP = (0.2, 0.8)     # 主力权重 clip 下/上界

# ---- 持仓换月守卫(新增): 持有合约"临到期"或"已淡出当前因果主/次 pair"时强制换月 ----
# TS_ROLL_GUARD=0 → 关闭守卫(= 与定稿逐行等价); 默认 1 启用。
# TS_ROLL_TTM: 持仓合约剩余到期(日历天)低于该值 → 触发换月(与入场 MIN_TTM_DAYS 同源口径)。
ROLL_GUARD = os.environ.get('TS_ROLL_GUARD', '1') == '1'
ROLL_TTM_DAYS = int(os.environ.get('TS_ROLL_TTM', '30'))

# ---- ★初稿两项改动开关(默认=改进口径; 置回基线可做幂等/对照) ----
# TS_ENTRY_BAG: Entry 树装袋棵数。默认 30(= 训练实验 ent_bag30, 已过 10 腿组合复核);
#               置 0/1 → 退回定稿单树(与定稿逐分钱等价, 供幂等校验)。
ENTRY_BAG = int(os.environ.get('TS_ENTRY_BAG', '30'))
# TS_BAG_SEED: Entry 装袋的"自助采样"随机源种子(默认 12345 = 定稿/训练实验口径)。
#              仅用于"装袋多 seed"研究(方向①); 改变它不影响单树口径(ENTRY_BAG<=1 时不使用)。
BAG_SEED = int(os.environ.get('TS_BAG_SEED', '12345'))
# TS_SIZING: 仓位分配规则。默认 'atr_r2'(R2: 名义 × clip(ref_Y/atr%, 0.3, 2.5));
#            置 'fixed' → 退回定稿"品种相同、静态 60 万"口径(逐分钱等价, 供幂等校验)。
SIZING = os.environ.get('TS_SIZING', 'atr_r2')
SIZING_CLIP = (0.3, 2.5)          # R2 专用截断(仓位研究 R2_CLIP)
SIZING_BASE_CLIP = (0.2, 3.0)     # 全局安全截断(仓位研究 BASE_CLIP)

# ---- ★2026-10-20 审计修复开关: 消除"当日最终收盘"类前视 + 标签 embargo ----
# 默认 = 修复后口径(全部因果); 置回 legacy/0 可复现修复前基线(逐分钱等价, 供幂等校验)。
# TS_REV2_MODE: Rev2(日线连续反向硬退出)的因果口径。
#   'asof'  (默认) 只用"该决策 bar 时刻已完成"的日线收盘 —— 15:00 桶(当日日盘收盘)及其后用
#                  当日收盘; 夜盘/凌晨/11:00/13:00 桶(次日 15:00 尚未发生)只用前一日收盘;
#   'shift1'        统一后移一个交易日(等价"day d 只用 Root_{d-1}", 更保守, 作为对照臂);
#   'legacy'        旧口径(任何 bar 都直接读当日最终收盘 → 夜盘/盘中前视, 仅供幂等对照)。
# TS_EP_MODE: Episode 归属(每 Episode 1 主开 + 1 次 Stop 后重入)的因果口径。
#   'shift1' (默认) 用"上一已完成交易日"的 ep_id(与特征层 day d 只用 Root_{d-1} 同约定);
#   'legacy'        用当日 ep_id(由当日最终收盘派生 → 盘中前视, 仅供幂等对照)。
# TS_PURGE: 标签 embargo 开关。Entry/Danger 标签前视 HORIZON 根 2h bar, 训练/验证段末端
#           会越过段边界 → 默认剔除这类"标签窗口跨界"的边界样本(精确按 bar 判, 非固定天数)。
# TS_LEG: 单腿进程模式(供 10 腿并行驱动); -1 = 顺序全流程。
REV2_MODE = os.environ.get('TS_REV2_MODE', 'asof')
EP_MODE = os.environ.get('TS_EP_MODE', 'shift1')
LABEL_PURGE = os.environ.get('TS_PURGE', '1') == '1'
SINGLE_LEG = int(os.environ.get('TS_LEG', '-1'))
# TS_FREE_HEAVY: 单腿进程在构建完该腿数据后释放契约层重对象(con1m≈5.3GB / p1m≈2.9GB),
#                使 10 腿可并行而峰值内存不随腿数线性增长(见 _run_legs_parallel.py)。
FREE_HEAVY = os.environ.get('TS_FREE_HEAVY', '1') == '1'

# ---- ★研究方向③(2026-10-20): 复利 / 动态风险预算(默认 off = 定稿"固定名义"= 单利口径) ----
# 全部按"每交易日末的当日盯市权益"更新风险预算档(严格因果: 只用已完成交易日)。
# TS_COMPOUND: 'off'(默认) | 'full' | 'gamma' | 'voltarget' | 'ddstop'
#   full     : 名义 ∝ 当前权益(全复利)
#   gamma    : 名义 ∝ CAPITAL×(权益/CAPITAL)^GAMMA (部分复利; GAMMA∈(0,1))
#   voltarget: 名义 ∝ CAPITAL×clip(目标波动/近 VOLWIN 日已实现波动, FLOOR, CAP)(波动目标)
#   ddstop   : 名义 ∝ CAPITAL×clip(1 − 当前回撤/DDSTOP, FLOOR, CAP)(回撤刹车)
COMPOUND = os.environ.get('TS_COMPOUND', 'off')
COMPOUND_GAMMA = float(os.environ.get('TS_COMPOUND_GAMMA', '0.5'))
COMPOUND_VOLWIN = int(os.environ.get('TS_COMPOUND_VOLWIN', '20'))
COMPOUND_TARGET_VOL = float(os.environ.get('TS_COMPOUND_TARGET_VOL', '0.20'))
COMPOUND_DDSTOP = float(os.environ.get('TS_COMPOUND_DDSTOP', '0.10'))
COMPOUND_FLOOR = float(os.environ.get('TS_COMPOUND_FLOOR', '0.25'))
COMPOUND_CAP = float(os.environ.get('TS_COMPOUND_CAP', '3.0'))

# ---- ★研究方向④(2026-10-20): 滚动训练窗长度(默认 2y/1y/1y = 定稿口径) ----
# TS_TRAIN_YEARS: 训练窗长度(年)。训练窗 = [Y-1-TRAIN_YEARS, Y-1), 验证 = [Y-1, Y), 测试 = [Y, Y+1)。
#   2(默认) → [Y-3,Y-1) = 定稿; 3 → [Y-4,Y-1); 5 → [Y-6,Y-1)。
TRAIN_YEARS = int(os.environ.get('TS_TRAIN_YEARS', '2'))

# ---- Entry 特征(纯时序: 仅该品种自身序列, 无任何截面特征) ----
XFEATS = ['root_age', 'lag_dstar', 'lag_root_er', 'aligned_ma_dev', 'pullback', 'er',
          'move']
USE_LIMITS = True          # 涨跌停判定开关(True=启用; 仅用于幂等对照, 默认启用)


# ============================================================
# 涨跌停判定(照搬框架 data_layer.can_trade: 任一板触价即禁, 不论方向)
# ============================================================
def limit_ok(limits, sym, td, direction, price):
    """涨跌停可成交判定(与 jesse 框架 can_trade 完全同源, 保守口径)。

    Args:
        limits(dict|None): (合约, 交易日)→(up_limit, down_limit) 查找表
            (puppy_core.build_limits_lookup 构建; 全品种版数据由 ts_data.build_limits 提供);
            None/空 → fail-open
        sym(str): 合约代码; td(交易日 Timestamp); direction(+1=买/-1=卖)
        price(float): 拟成交价
    Returns:
        bool(True=可成交)
    算法:
        1. 取 (sym, td) 的 up_limit/down_limit(缺失 → 双 NaN);
        2. 调 P.can_trade(direction, price, up, dn): price>=up 或 price<=down 即禁
           (不论方向, 与框架既定设计一致);
    边界:
        - limits 缺失/price 非有限 → True(不拦截, fail-open, 保证"关闭对照"与冒烟可跑);
        - 双板 NaN(无当日涨跌停数据) → True(框架 can_trade 原生语义)。
    """
    if not USE_LIMITS or not limits or sym is None or not np.isfinite(price):
        return True
    up, dn = limits.get((str(sym), pd.Timestamp(td).normalize()),
                        (np.nan, np.nan))
    return bool(P.can_trade(int(direction), float(price), up, dn))


# ============================================================
# ★审计修复(2026-10-20): Rev2 日线反向退出的"因果可见域"判定
# ============================================================
def _rev2_check(data, v, td, t, d):
    """Rev2 判定(因果版): 只用该决策 bar 时刻**已完成**的日线收盘。

    Args:
        data(load_data_aw 结果, 需含 'daily_close'); v(品种);
        td(当前 bar 所属交易日 Timestamp); t(当前决策 bar 时间戳, 判"当日日盘是否已收盘");
        d(持仓方向, +1=多 / -1=空)
    Returns:
        bool(True = 触发 Rev2 两日反向硬退出)
    算法:
        REV2_MODE=='legacy' → 旧口径 T._rev2_fired(直接读当日最终收盘 = 前视, 仅幂等对照);
        'shift1'  → 取**严格早于 td** 的最近已完成日线收盘作为 c0(统一后移一个交易日);
        'asof'    → 若 t 的"分钟-of-day" ≥ 15:00(即当日 15:00 桶已收盘、当日日线已完成),
                    取 **≤ td** 的最近已完成收盘; 否则取**严格 < td** 的最近已完成收盘。
        三口径统一判据: 多单要求 c0<c1<c2(连跌三日), 空单要求 c0>c1>c2。
    边界:
        - dc 已完成收盘不足 3 个 / 任一非有限 → False;
        - td 不在 dc.index(该品种当日无日线 bar)→ searchsorted 自然落到前一交易日;
        - 15:00 桶: `_derive_from_30min` 的 2h 桶 15:00 = 30min 标签 {13:30,14:00,14:30,15:00},
          其收盘即当日日盘收盘 → 该桶决策合法使用当日日线收盘(asof 分支)。
    说明(与 外部评审建议 建议的差异): advisor 建议无条件 shift1; 本实现默认更精确的 'asof'
        (恰为"只看已完成交易日收盘": 15:00 桶当日收盘确已完成), 并把 'shift1' 作为对照臂保留,
        以便用实测比较两种口径, 不做无声切换。
    """
    if REV2_MODE == 'legacy':
        return T._rev2_fired(data, v, td, d)
    dc = data['daily_close'][v].dropna()
    if len(dc) < 3:
        return False
    idx = dc.index
    td = pd.Timestamp(td)
    if REV2_MODE == 'shift1':
        pos = int(idx.searchsorted(td, side='left')) - 1            # 严格 < td
    else:                                                           # 'asof'(默认)
        tt = pd.Timestamp(t)
        if tt.hour * 60 + tt.minute >= 15 * 60:
            pos = int(idx.searchsorted(td, side='right')) - 1       # ≤ td(当日已收盘)
        else:
            pos = int(idx.searchsorted(td, side='left')) - 1        # < td(夜盘/盘中/凌晨)
    if pos < 2:
        return False
    c0, c1, c2_ = float(dc.iloc[pos]), float(dc.iloc[pos - 1]), float(dc.iloc[pos - 2])
    if not (np.isfinite(c0) and np.isfinite(c1) and np.isfinite(c2_)):
        return False
    if d == 1:
        return bool(c0 < c1 and c1 < c2_)
    return bool(c0 > c1 and c1 > c2_)


# ============================================================
# ★审计修复(2026-10-20): Episode 归属键的"因果可见域"判定
# ============================================================
def _ep_key(Sv, td, t):
    """按 EP_MODE 取当前 Episode 键(用于"每 Episode 1 主开 + Stop 后 1 次重入")。

    Args: Sv(sig['v'][v], 含 'ep_prev'/'ep_cur' 两个 Series), td(交易日), t(决策 bar)
    Returns: Episode 键(数值; <0 表示无 Episode)
    算法:
        legacy → 当日 ep_id(前视, 仅幂等对照);
        shift1(默认) → 一律用"上一已完成交易日"ep_id(与特征层 day d 只用 Root_{d-1} 同约定,
                        且避免"Episode 在当日翻向时按旧方向开仓"的语义错配);
        asof   → 15:00 桶(当日日线已收盘)用当日 ep_id, 其余 bar 用上一已完成交易日 ep_id。
    边界: 缺键/NaN → 由调用方的 isfinite/>=0 判定自然落空。
    """
    if EP_MODE == 'legacy':
        return Sv['ep_cur'].get(td, -1)
    if EP_MODE == 'shift1':
        return Sv['ep_prev'].get(td, -1)
    tt = pd.Timestamp(t)
    if tt.hour * 60 + tt.minute >= 15 * 60:
        return Sv['ep_cur'].get(td, -1)
    return Sv['ep_prev'].get(td, -1)


# ============================================================
# ★初稿改动(A): Entry 树装袋集成(与训练实验 train_lab.BagEnsemble 同口径)
# ============================================================
class BagEnsemble:
    """Entry 决策树的装袋集成(B 棵 depth-3 子树, 各在自助采样样本上训练)。

    语义: 直接嵌入既有 run_folds_aw 消费路径 —— 提供 predict_proba(X) 与 feature_importances_
          两个接口, 与单个 DecisionTreeClassifier 完全同形同义。
    算法: predict_proba = B 棵子树正类概率的算术平均; feature_importances_ = 子树重要性平均。
    边界: models 非空由调用方保证(ENTRY_BAG<=1 时走单树分支, 不构造本类)。
    """

    def __init__(self, models):
        """Args: models(list[DecisionTreeClassifier]) 已拟合子树。"""
        self.models = list(models)

    def predict_proba(self, X):
        """B 棵子树正类概率的算术平均。Args: X(2d); Returns: (n,2) ndarray"""
        return np.mean([m.predict_proba(X) for m in self.models], axis=0)

    @property
    def feature_importances_(self):
        """子树重要性平均。Returns: ndarray"""
        return np.mean([m.feature_importances_ for m in self.models], axis=0)


# ============================================================
# 持仓换月守卫辅助: 到期天数查找表(供 _need_roll 因果判定)
# ============================================================
def build_ttm_map(ttm_df):
    """由到期表构建 {symbol: Series(index=交易日, value=到期天数)} 查找结构。

    Args:
        ttm_df(DataFrame|None): ts_data.build_ttm 结果, 列 [symbol, trade_date,
            time_to_maturity]; None/空 → {}
    Returns:
        dict{symbol(str): pd.Series(index=DatetimeIndex 交易日)}
    算法: 按 symbol 分组, 组内以 trade_date 为索引取 time_to_maturity
    边界: 空表/缺列 → 空 dict(调用方据此视为"无到期信息", 不触发到期类换月)
    """
    if ttm_df is None or len(ttm_df) == 0 or 'symbol' not in getattr(ttm_df, 'columns', []):
        return {}
    out = {}
    for sym, g in ttm_df.groupby('symbol', sort=False):
        out[str(sym)] = pd.Series(
            pd.to_numeric(g['time_to_maturity'], errors='coerce').values,
            index=pd.DatetimeIndex(g['trade_date']))
    return out


# ============================================================
# 数据层(全品种77池; 契约层/主力映射/1min合约由 ts_data 自建)
# ============================================================
def _shift_30min(delta_min, p1m):
    """由 1min 指数面板构建"相位错位 δ 分钟"的 30min 面板(标签仍为整半点, 内容右移 δ)。

    Args: delta_min(int, 0/3/…/27), p1m(dict{'open','high','low','close','oi'} 1min 面板)
    Returns: dict(同构, index=整半点标签 30min)
    算法: resample('30min', closed/label=right, offset=δ) 得 bin=(t-30+δ, t+δ] 标签 t+δ,
          再把索引减 δ 还原为整半点标签(so 下游 map_trade_date / 2h 整点对齐全部复用)
    边界: δ=0 与基准网格等价; 时段首末的 bar 因错位而天然残缺(相位固有);
          ★纯时序版: **不叠加日盘掩码** → 网格 = 全部品种全部时段(含夜盘/凌晨盘)的并集;
          各品种只在自己有 bar 的标签上出现(其余为 NaN), 后续特征/标签/选种/模拟全部
          逐品种在"该品种自身非空 2h/30min 序列"上进行 → 无需跨品种时间对齐
    """
    off = pd.Timedelta(minutes=delta_min)
    out = {}
    for k, how in [('open', 'first'), ('high', 'max'), ('low', 'min'),
                   ('close', 'last'), ('oi', 'last')]:
        r = p1m[k].resample('30min', closed='right', label='right', offset=off).agg(how)
        r.index = pd.DatetimeIndex(r.index) - off
        out[k] = r
    mask = ~out['close'].isna().all(axis=1)      # 仅剔"全品种皆空"的行(午休/无成交)
    return {k: v[mask] for k, v in out.items()}


def load_contract_layer():
    """加载与相位无关的全品种契约层(自建缓存: 1min指数 + 1min合约 + 主/次主力映射 + 流动性掩码)。

    Args: 无
    Returns: dict(cache,con1m,main_map,second_map,dclose,delist,limits,p1m,liq)
    算法: 全部委托 ts_data.load_contract_layer(): 1min 指数(全时段, 含夜盘/凌晨盘、仅池内)、
          15min 聚合的合约日频(免二次扫)/期限结构、主力-次主力映射(因果 shift1)、
          仅被使用合约的 1min 紧致窗口抽取(逐腿按相位 resample 出各自合约网格)、
          涨跌停查找表(ts_data.build_limits, 供成交可交易判定)、
          Y02 流动性掩码(ts_data.build_liquidity_mask, 日频 bool)
    边界: 缓存缺失自动构建; 1min 合约首次数十分钟(读 53GB), 之后走缓存;
          缺失品种/合约自动落选
    """
    print('[data-ts] 契约层(自建缓存: 1min指数/合约(全时段), 主次主力映射, 流动性掩码) ...',
          flush=True)
    return D.load_contract_layer()


def build_signal_layer(delta_min, p1m):
    """构建某腿(相位 δ)的信号侧面板: 错位 30min/2h + Daily Root/Episode + 均线等。

    Args: delta_min(int), p1m(1min 指数面板)
    Returns: dict(b30,b2h,daily_close,daily_atr,ma_daily,root,episode)
    算法: _shift_30min(δ) → 30min; _derive_from_30min → 2h; 逐品种 ATR(避开联合索引空洞);
          daily_close=30min收盘按交易日last; compute_daily_root/compute_episodes(因果)
    边界: 品种缺失自动落选
    """
    b30p = _shift_30min(delta_min, p1m)
    b30p = {k: v[[c for c in v.columns if c in POOL]] for k, v in b30p.items()}
    b2hp = P._derive_from_30min(b30p, 4)
    b30 = {k: b30p[k] for k in ['open', 'high', 'low', 'close']}
    b2h = {k: b2hp[k] for k in ['open', 'high', 'low', 'close']}
    b30['atr'] = T._atr_by_var(b30['high'], b30['low'], b30['close'])
    b2h['atr'] = T._atr_by_var(b2h['high'], b2h['low'], b2h['close'])
    daily_close = P.daily_close_from_bars(b30['close'])
    daily_atr = T._atr_by_var(daily_close, daily_close, daily_close)
    ma_daily = daily_close.apply(lambda s: s.rolling(T.MA_WIN).mean())
    root = T.compute_daily_root(daily_close)
    episode = T.compute_episodes(root)
    return {'b30': b30, 'b2h': b2h, 'daily_close': daily_close,
            'daily_atr': daily_atr, 'ma_daily': ma_daily, 'root': root,
            'episode': episode}


def load_data_aw(delta_min=0, contract=None, p1m=None):
    """加载某腿全部数据 = 合约层(相位无关) + 该腿错位合约网格 + 信号层(相位 δ)。

    Args: delta_min, contract(load_contract_layer 结果, 复用), p1m(1min 面板, 复用)
    Returns: dict(合约层 fields + con30_by_symbol[该腿错位网格] + 信号层 fields)
    算法: 由 con1m(相位无关) 现算"δ 错位"的 30min 合约网格 → data['con30_by_symbol'];
          再叠加 δ 错位的指数信号层(特征/标签/成交判定全部同相位, 消除跨相位错配)
    边界: contract/p1m 为 None 时现场构建; 空 con1m → 空网格(该腿无合约bar, 自然不交易)
    """
    c = contract or load_contract_layer()
    p1m = p1m if p1m is not None else c['p1m']
    # 换月守卫需要"持仓合约剩余到期"信息: 一次性构建并挂在共享契约层上(各腿复用)
    if ROLL_GUARD and '_ttm_by_sym' not in c:
        c['_ttm_by_sym'] = build_ttm_map(c.get('cache', {}).get('ttm'))
    data = dict(c)
    data.pop('p1m', None)
    print(f'[data-day] 信号层(相位 +{delta_min}min) ...', flush=True)
    data['con30_by_symbol'] = P.build_shifted_contract_30min(c['con1m'], delta_min)
    data.update(build_signal_layer(delta_min, p1m))
    return data


# ============================================================
# Y02 流动性过滤(品种全合约总成交额&总持仓额连续40日>1亿元) → 选种候选门
# ============================================================
def build_liq_2h(liq, b2h_idx):
    """把日频 Y02 流动性掩码广播到 2h 决策网格, 作为(2h bar, 品种)的开仓候选门(严格因果)。

    Args:
        liq(DataFrame bool, index=交易日, columns=品种): ts_data.build_liquidity_mask 结果
        b2h_idx(DatetimeIndex): 该腿 2h 决策网格(11:00/13:00/15:00)
    Returns:
        DataFrame(bool)(index=b2h_idx, columns=POOL): True=该(2h bar, 品种)通过流动性门
    算法:
        1. 掩码转 float → 复用 T._broadcast_daily_to_2h(内部先 shift(1) 再按 trade_date 映射),
           得到"仅用前一日收盘(及之前)已完成信息"的流动性状态 → 对 11:00/13:00/15:00 三个
           当日边界口径一致(15:00 亦只用前一日值, 不引入当日未完成信息)
        2. 列重排到 POOL; NaN(品种无数据/未上市/上市不足40日) → False(不纳入候选)
    边界:
        - liq 为 None/空 或 b2h_idx 为空 → 返回同形全 False 的 DataFrame(策略退化为零候选, 不崩)
        - 品种列缺失 → 该列全 False(自然落选)
    """
    if liq is None or len(liq) == 0 or len(b2h_idx) == 0:
        return pd.DataFrame(False, index=pd.DatetimeIndex(b2h_idx), columns=POOL)
    f = T._broadcast_daily_to_2h(liq.astype(float), b2h_idx)
    f = f.reindex(columns=POOL)
    return (f.fillna(0.0) > 0.5)


def _reindex_mr(data):
    """把保证金率表(逐合约精确 + 品种级中位数)按该腿交易日重采样/前向填充。

    Args: data(含 'mr'(dict{'con','var'}) 与 'b30')
    Returns: dict{'con': 精确表(不 ffill), 'var': 品种级表(已 ffill)} 或 None
    边界: 无 mr / 无交易日 → None
    """
    mr = data.get('mr')
    if not mr:
        return None
    idx = data['b30']['close'].index
    days = pd.DatetimeIndex(sorted(set(
        pd.DatetimeIndex(P.map_trade_date(idx)).dropna())))
    if len(days) == 0:
        return None
    out = {}
    con = mr.get('con')
    if con is not None and len(con):
        out['con'] = con.reindex(days)
    var = mr.get('var')
    if var is not None and len(var):
        out['var'] = (var.reindex(var.index.union(days)).sort_index()
                      .ffill().reindex(days).fillna(0.12))
    return out or None


# ============================================================
# 特征层(纯时序: 仅该品种自身序列, 无任何截面特征)
# ============================================================
def build_features_aw(data):
    """纯时序版 Entry 特征: 只使用该品种自身的时间序列特征。

    Args: data(load_data_aw 结果)
    Returns: dict{variety: DataFrame(index=该品种自身2h bar, cols=[7 时序特征 + '_dir'])}
    算法: 直接返回 T.build_entry_features(data), 即:
          - root_age / lag_dstar / lag_root_er / aligned_ma_dev:
            由该品种日线派生(daily_close → Root/Episode/MA60), 经 T._broadcast_daily_to_2h
            先 shift(1) 再按 bar 所属交易日映射 → 仅使用**前一日已收盘**信息;
          - pullback / er / move: 由该品种自身 2h 序列派生(各品种只在自己有 bar 的 2h 桶上取值)
    边界: 相比全品种版去掉了 7 个池内因子(xl/nc/carry_al/coskew_al/leadlag/mkt_sync/ac2h),
          因此不再需要 factor_layer 与因子磁盘缓存(也不产生 index_30min/index_2h 缓存),
          且**不需要任何跨品种时间对齐** —— 这是网格得以按品种自身时段覆盖的前提。
    """
    return T.build_entry_features(data)


# ============================================================
# 训练/入场资格(前推 2/1/1, **逐品种独立**判定)
# ============================================================
def train_entry_aw(feats, labels, tr0, tr1):
    """pooled(全池)训练 Entry 模型(仅用 [tr0,tr1) 已标注样本)。

    Args: feats, labels, tr0/tr1(训练窗, 排他上界)
    Returns: (model, n_train) 或 (None,0); model 具备 predict_proba/feature_importances_
    算法: 堆叠全池样本 → 标签=Episode内Good/Bad;
          ENTRY_BAG<=1 → 单棵 DecisionTreeClassifier(depth3)(定稿口径);
          否则 ★初稿改动(A) → B 棵子树各在"自助采样样本"上训练, 由 BagEnsemble 聚合(概率/重要性均值)
    边界: 样本<50→(None,0); 装袋随机状态固定(RandomState(12345), 子树 random_state=b) → 可复现
    """
    tr0, tr1 = pd.Timestamp(tr0), pd.Timestamp(tr1)
    Xs, ys = [], []
    for v in feats:
        f = feats[v]
        lb = labels[v].reindex(f.index)
        m = lb.notna() & f[XFEATS].notna().all(axis=1) & (f.index >= tr0) & (f.index < tr1)
        if LABEL_PURGE:
            # ★审计修复(标签 embargo): 标签前视 HORIZON 根 2h bar, 训练段末端样本的"第 HORIZON 根
            #   未来 bar"(= le)会越过训练段上界 tr1 → 用未来信息参与本段训练, 剔除这类边界样本。
            #   精确按 bar 判(不是固定天数): le[t]=该品种 t 之后第 HORIZON 根 2h bar 的时间戳。
            le = pd.Series(f.index, index=f.index).shift(-T.HORIZON)
            m = m & (le < tr1)
        if m.any():
            Xs.append(f.loc[m, XFEATS].values)
            ys.append(lb[m].values)
    if not Xs:
        return None, 0
    X, y = np.vstack(Xs), np.concatenate(ys)
    if len(X) < 50:
        return None, len(X)
    msl = max(30, len(X) // 200)
    if ENTRY_BAG <= 1:                      # 定稿单树(幂等/对照口径)
        model = DecisionTreeClassifier(max_depth=3, min_samples_leaf=msl,
                                       random_state=0).fit(X, y)
    else:                                   # ★初稿改动(A): 装袋 B 棵子树各在自助采样上训练
        rng = np.random.RandomState(BAG_SEED)           # 默认 12345 = 与 train_lab.fit_model(seed=0) 一致
        n = len(X)
        subs = []
        for b in range(ENTRY_BAG):
            idx = rng.randint(0, n, n)                  # 自助采样(有放回)
            subs.append(DecisionTreeClassifier(max_depth=3, min_samples_leaf=msl,
                                               random_state=b).fit(X[idx], y[idx]))
        model = BagEnsemble(subs)
    return model, len(X)


def prob_series_aw(feats, model):
    """全池 2h 状态的 EntryState=P(Good)。

    Args: feats, model; Returns: dict{v: Series(prob, index=2h bar)}; 边界: 特征不全→NaN
    """
    out = {}
    for v in feats:
        f = feats[v]
        m = f[XFEATS].notna().all(axis=1)
        pr = pd.Series(np.nan, index=f.index)
        if m.any():
            pr[m] = model.predict_proba(f.loc[m, XFEATS].values)[:, 1]
        out[v] = pr
    return out


def run_folds_aw(data, feats, labels, liq2h=None):
    """前推 2/1/1 rolling: 逐测试年训练+验证定阈值+测试年**逐品种独立**判定入场资格(含 Y02 流动性门)。

    Args:
        data, feats, labels
        liq2h(DataFrame bool|None): build_liq_2h 结果(index=2h bar, cols=品种);
              None → 不加流动性门(供旧调用/对照)
    Returns: (entry_ok_by_year, danger_by_year, info, diag, prob30_by)
      diag 供特色可视化: {'imp'(逐年特征重要性),'thr'(逐年阈值),
                          'sel_prob'(入场资格处的信号强度), 'liq_drop'(被流动性门剔除数)}
      prob30_by: dict{Y: {品种: ndarray(len(30min轴))}} —— 该年 Entry 模型对每个品种在
                 30min 轴上的输出概率, 供 simulate_leg 在并发打满时按信号强度填格
    算法: 对 Y∈WF_YEARS: 训练 [Y-3,Y-1) → Entry树; 验证 [Y-1,Y) Good 标签 prob 中位数=thr;
          测试 [Y,Y+1) **逐品种**判定(不做任何跨品种排序/取前N):
              入场资格 = (该品种在该 2h bar 的 prob ≥ thr) 且 (Root 方向有效) 且 (通过流动性门)
          Danger 树在 [Y-3,Y) 以 (prob≥thr) 为门采样后拟合
    边界: 训练样本不足→该年不交易; 品种在该 bar 无 bar → reindex 为 NaN → 无资格;
          流动性门缺失该 bar/品种 → 视为不通过
    """
    b2h_idx = data['b2h']['close'].index
    idx30 = data['b30']['close'].index
    vars_list = list(feats.keys())
    entry_ok_by_year, danger_by_year, info = {}, {}, {}
    imp_rows, sel_prob, sel_years = [], [], []
    thr_by_year, prob30_by = {}, {}
    liq_drop = [0]                        # 被流动性门剔除的(2h bar×品种)资格计数
    for Y in T.WF_YEARS:
        tr0 = pd.Timestamp(f'{Y - 1 - TRAIN_YEARS}-01-01')   # ★方向④: 训练窗长度可调(默认 2 → Y-3)
        tr1 = pd.Timestamp(f'{Y-1}-01-01')
        va0, va1 = tr1, pd.Timestamp(f'{Y}-01-01')
        te0, te1 = va1, pd.Timestamp(f'{Y+1}-01-01')
        model, n_tr = train_entry_aw(feats, labels, tr0, tr1)
        if model is None:
            print(f'[AW {Y}] 训练样本不足({n_tr}) → 该年不交易', flush=True)
            entry_ok_by_year[Y] = {v: pd.Series(False, index=feats[v].index) for v in feats}
            danger_by_year[Y] = None
            info[Y] = {'n_train': n_tr}
            prob30_by[Y] = {v: np.full(len(idx30), np.nan) for v in vars_list}
            continue
        imp_rows.append(pd.Series(model.feature_importances_, index=XFEATS, name=Y))
        prob = prob_series_aw(feats, model)
        pv = []
        for v in feats:
            f = feats[v]
            lb = labels[v].reindex(f.index)
            m = lb.notna() & (f.index >= va0) & (f.index < va1)
            if LABEL_PURGE:
                # ★审计修复: 验证段末端样本的标签同样前视 HORIZON 根 2h bar(会越过验证段上界
                #   进入测试年)→ 剔除, 避免"验证集阈值 thr"用测试年未来信息选出。
                le = pd.Series(f.index, index=f.index).shift(-T.HORIZON)
                m = m & (le < va1)
            if m.any():
                pv.append(pd.DataFrame({'p': prob[v][m], 'y': lb[m]}))
        thr = 0.5
        if pv:
            pv = pd.concat(pv)
            g = pv.loc[pv['y'] == 1, 'p']
            if len(g):
                thr = float(np.nanmedian(g))
        thr_by_year[Y] = thr
        sub = b2h_idx[(b2h_idx >= te0) & (b2h_idx < te1)]
        # 该测试年的流动性门(按 2h bar, 严格因果: 前一日收盘 as-of); 缺列 → 该品种全不通过
        sel = pd.DataFrame(False, index=sub, columns=vars_list)
        p30_by = {}                    # {品种: 该年 prob 在 30min 轴上的取值}(供填格优先级)
        for v in vars_list:
            p = prob[v].reindex(sub)
            dv = feats[v]['_dir'].reindex(sub)
            base = (p >= thr) & dv.notna() & (dv != 0)
            if liq2h is not None and len(liq2h):
                lqv = (liq2h[v].reindex(sub).fillna(False).astype(bool)
                       if v in liq2h.columns else pd.Series(False, index=sub))
            else:
                lqv = pd.Series(True, index=sub)
            ok = (base & lqv).fillna(False)
            sel[v] = ok
            liq_drop[0] += int((base & ~lqv).fillna(False).sum())
            nok = int(ok.sum())
            if nok:
                sel_prob.extend(p[ok].values.tolist())
                sel_years.extend([Y] * nok)
            p30_by[v] = prob[v].reindex(idx30).values
        prob30_by[Y] = p30_by
        entry_ok_by_year[Y] = {v: sel[v].reindex(feats[v].index).fillna(False).astype(bool)
                               for v in feats}
        gate = {v: (prob[v].reindex(feats[v].index) >= thr).fillna(False) for v in feats}
        X, y, names = T._collect_danger_samples(data, feats, {'leaf_ok': gate},
                                                train_end=te0, train_start=tr0,
                                                purge_bars=(T.HORIZON if LABEL_PURGE else 0))
        dm = DecisionTreeClassifier(max_depth=3, min_samples_leaf=max(30, len(X) // 200),
                                    random_state=0).fit(X, y)
        danger_by_year[Y] = {'model': dm, 'feat_names': names}
        info[Y] = {'n_train': n_tr, 'thr': round(thr, 3),
                   'n_sel': int(sel.values.sum()), 'danger_n': len(X)}
        print(f'[AW {Y}] 训练 {n_tr} | thr {thr:.3f} | 入场资格状态 {int(sel.values.sum())} '
              f'| Danger样本 {len(X)}', flush=True)
    diag = {'imp': (pd.DataFrame(imp_rows) if imp_rows else pd.DataFrame()),
            'thr': thr_by_year,
            'sel_prob': pd.Series(sel_prob[:len(sel_years)],
                                  index=pd.Index(sel_years)),
            'liq_drop': int(liq_drop[0])}
    return entry_ok_by_year, danger_by_year, info, diag, prob30_by


# ============================================================
# 主力/次主力 β 系数比 → 仓位比
# ============================================================
def compute_beta_ratio(data, window=BETA_WINDOW, clip=BETA_CLIP):
    """主力/次主力 30min 收益对指数回归, 系数比→主力仓位权重 w1(因果 shift1)。

    Args: data, window(滚动根数), clip(w1 下/上界)
    Returns: DataFrame(index=30min bar, columns=品种) w1∈[clip0,clip1]; NaN→全主力
    算法: 逐品种取主力/次主力合约在**该腿错位30min网格**上的收盘序列(与指数同相位);
          合约切换(换月)处收益置NaN(重置窗); 分别对**错位指数30min收盘**收益
          (data['b30']['close'], 与合约同相位)做 rolling(window) OLS 斜率 β;
          w1=clip(β_m/(β_m+β_s), clip0, clip1); 最后 shift(1) 因果(当日用前一根的估计)
    边界: 次主力缺失/β非有限→w1=clip1(全主力); 品种无主力/次主力映射列(如停牌/未上市/
          流动性长期不达标)→该品种序列全 NaN(不报错, 自然不参与)
    """
    idx = data['b30']['close'].index
    td30 = pd.DatetimeIndex(P.map_trade_date(idx))
    ir = np.log(data['b30']['close'].where(lambda d: d > 0)).diff()
    con = data['con30_by_symbol']
    out = pd.DataFrame(np.nan, index=idx, columns=POOL)
    nan_map = pd.Series(np.nan, index=td30, dtype=object)

    def _series_for(amap, v):
        col = amap[v] if v in amap.columns else nan_map    # 全品种池: 可能整列缺失
        s30 = pd.Series(col.reindex(td30).values, index=idx)
        ser = pd.Series(np.nan, index=idx, dtype=float)
        for sym in pd.unique(s30.dropna()):
            df = con.get(sym)
            if df is None:
                continue
            m = (s30.values == sym)
            ser.values[m] = df['close'].reindex(idx[m]).values
        roll = s30.ne(s30.shift(1))
        return ser, roll

    for v in POOL:
        cm, rm = _series_for(data['main_map'], v)
        cs, rs = _series_for(data['second_map'], v)
        r_m = np.log(cm.where(cm > 0)).diff()
        r_s = np.log(cs.where(cs > 0)).diff()
        r_m[rm.values] = np.nan                       # 换月重置
        r_s[rs.values] = np.nan
        rv = ir[v] if v in ir.columns else ir.mean(axis=1)
        vden = rv.rolling(window, min_periods=window // 2).var()
        bm = r_m.rolling(window, min_periods=window // 2).cov(rv) / vden
        bs = r_s.rolling(window, min_periods=window // 2).cov(rv) / vden
        w1 = (bm.abs() / (bm.abs() + bs.abs()).replace(0, np.nan))
        w1 = w1.clip(clip[0], clip[1])
        w1 = w1.where(np.isfinite(w1), clip[1])
        out[v] = w1
    return out.shift(1)


# ============================================================
# 记账(品种归因恒等式: Σ品种日PnL ≡ 总PnL; 支持主力+次主力两合约)
# ============================================================
class AwLedger:
    """全天候截面版逐日记账器(每品种可挂主力+次主力两手, 归因按品种汇总)。

    语义: 现金净=capital+Σ(已实现pnl-费用-滑点); 日终按各合约收盘盯市;
          品种归因逐日累计使 Σ品种日PnL ≡ 总PnL。
    """

    def __init__(self, capital, varieties, cost_mode='framework'):
        """Args: capital(腿资金), varieties(输出列宇宙=池), cost_mode('framework'|...)"""
        self.capital = float(capital)
        self.cost_mode = cost_mode
        self.varieties = list(varieties)
        self.vi = {v: i for i, v in enumerate(self.varieties)}
        self.cash_net = self.capital
        self.cash_gross = self.capital
        self.positions = {}          # {variety: {'direction','subs':[..],'ep'}}
        self.daily, self.trades, self.weights, self.leverage, self.var_pnl = [], [], [], [], []
        self.intraday = []           # ★新增: 日内(30min)权益/名义/占用保证金/持仓数快照
        self.limit_blocked = 0       # 涨跌停触板被挡次数(入场/出场/止损合计)
        self._day_start = 0

    def _costs(self, price, unit, qty, tick, slip_ticks):
        """单笔单腿成本(佣金万1 + slip_ticks×tick 滑点)。"""
        comm = price * unit * qty * P.C.COMMISSION_RATE
        slip = unit * tick * qty * slip_ticks
        return comm, slip

    def open_position(self, date, variety, direction, subs, ep=None, exec_round='close'):
        """开仓: subs=[{symbol,price,qty,unit,tick,slip_ticks,...}]。"""
        recs = []
        for s in subs:
            comm, slip = self._costs(s['price'], s['unit'], s['qty'], s['tick'],
                                     s.get('slip_ticks', P.C.SLIPPAGE_TICKS))
            self.cash_net -= (comm + slip)
            recs.append({'symbol': s['symbol'], 'qty': int(s['qty']), 'unit': s['unit'],
                         'tick': s['tick'], 'entry_price': float(s['price']),
                         'last_close': float(s['price'])})
            self._record(date, variety, s['symbol'], direction, 'open', s['price'],
                         s['qty'], None, s['price'], comm, slip, exec_round,
                         s.get('order_price'), s.get('day_close'), s.get('base_price'),
                         s.get('fill_kind'), s.get('role'))
        self.positions[variety] = {'direction': direction, 'subs': recs, 'ep': ep}

    def close_position(self, date, variety, prices, action, exec_round='close',
                       meta=None):
        """平仓: prices={symbol: 成交价}; meta={symbol:{order_price,day_close,base_price,fill_kind}}。"""
        pos = self.positions.get(variety)
        if pos is None:
            return None
        d = pos['direction']
        tot = 0.0
        for s in pos['subs']:
            px = prices.get(s['symbol'], np.nan)
            if not np.isfinite(px):
                px = s['last_close']
            pnl = s['qty'] * s['unit'] * (px - s['entry_price']) * d
            mt = (meta or {}).get(s['symbol'], {})
            comm, slip = self._costs(px, s['unit'], s['qty'], s['tick'],
                                     mt.get('slip_ticks', P.C.SLIPPAGE_TICKS))
            self.cash_net += pnl - comm - slip
            self.cash_gross += pnl
            tot += pnl
            self._record(date, variety, s['symbol'], d, action, px, s['qty'], pnl,
                         s['entry_price'], comm, slip, exec_round,
                         mt.get('order_price'), mt.get('day_close'),
                         mt.get('base_price'), mt.get('fill_kind'), None,
                         prev_mark=s.get('last_close'))
        del self.positions[variety]
        return tot

    def close_subs(self, date, variety, symbols, prices, action, exec_round='close',
                   meta=None):
        """部分平仓: 只平掉 symbols 指定的子合约, 其余子合约保留(供"只换淡出腿"的换月)。

        Args:
            date(交易日), variety(品种), symbols(iterable 需平掉的合约代码集合),
            prices({symbol: 成交价}), action(动作名, 如 'close_replace'),
            exec_round, meta({symbol:{order_price,day_close,base_price,fill_kind,slip_ticks}})
        Returns: 平仓子合约的毛盈亏合计(float)
        算法: 逐 sub: 命中 symbols → 计 pnl(entry_price→成交价)与成本, 更新现金并记录 trades
              (与非部分平仓同口径, 含 _prev_mark 供品种归因); 未命中 → 保留;
              剩余为空 → 删除该品种持仓, 否则原位替换 subs
        边界: 无该品种持仓 → 返回 0.0; 成交价缺失 → 退 last_close(与 close_position 一致)
        说明: 品种归因恒等式仍成立 —— 已平腿按 (成交价-昨收) 计入, 保留腿按日终 MTM 计入。
        """
        pos = self.positions.get(variety)
        if pos is None:
            return 0.0
        d = pos['direction']
        sset = set(symbols)
        remaining, tot = [], 0.0
        for s in pos['subs']:
            if s['symbol'] not in sset:
                remaining.append(s)
                continue
            px = prices.get(s['symbol'], np.nan)
            if not np.isfinite(px):
                px = s['last_close']
            pnl = s['qty'] * s['unit'] * (px - s['entry_price']) * d
            mt = (meta or {}).get(s['symbol'], {})
            comm, slip = self._costs(px, s['unit'], s['qty'], s['tick'],
                                     mt.get('slip_ticks', P.C.SLIPPAGE_TICKS))
            self.cash_net += pnl - comm - slip
            self.cash_gross += pnl
            tot += pnl
            self._record(date, variety, s['symbol'], d, action, px, s['qty'], pnl,
                         s['entry_price'], comm, slip, exec_round,
                         mt.get('order_price'), mt.get('day_close'),
                         mt.get('base_price'), mt.get('fill_kind'), None,
                         prev_mark=s.get('last_close'))
        if remaining:
            pos['subs'] = remaining
        else:
            del self.positions[variety]
        return tot

    def add_subs(self, date, variety, subs, direction=None):
        """在既有持仓上追加子合约(供"只换淡出腿"换月的新腿开仓)。

        Args: date(交易日), variety(品种), subs(新腿, 同 open_position 的 subs 结构),
              direction(品种方向; 无既有持仓时用于退化开仓, None→沿用既有持仓方向)
        Returns: 无
        算法: 若该品种无持仓 → 退化为 open_position(direction); 否则把新腿按 open 口径
              入账(计成本、记 trades)并 append 到既有 subs; 不改动既有腿
        边界: subs 为空 → 无操作
        """
        if not subs:
            return
        pos = self.positions.get(variety)
        if pos is None:
            self.open_position(date, variety,
                               int(direction) if direction is not None else 1, subs)
            return
        for s in subs:
            comm, slip = self._costs(s['price'], s['unit'], s['qty'], s['tick'],
                                     s.get('slip_ticks', P.C.SLIPPAGE_TICKS))
            self.cash_net -= (comm + slip)
            pos['subs'].append({'symbol': s['symbol'], 'qty': int(s['qty']),
                                'unit': s['unit'], 'tick': s['tick'],
                                'entry_price': float(s['price']),
                                'last_close': float(s['price'])})
            self._record(date, variety, s['symbol'], pos['direction'], 'open',
                         s['price'], s['qty'], None, s['price'], comm, slip, 'close',
                         s.get('order_price'), s.get('day_close'), s.get('base_price'),
                         s.get('fill_kind'), s.get('role'))

    def _record(self, date, v, sym, direction, action, price, qty, pnl, entry_price,
                comm, slip, exec_round, order_price, day_close, base_price=None,
                fill_kind=None, role=None, prev_mark=None):
        self.trades.append({
            'date': date, 'variety': v, 'symbol': sym, 'role': role,
            'direction': 'long' if direction == 1 else 'short', 'action': action,
            'price': float(price), 'quantity': int(qty),
            'pnl': (float(pnl) if (pnl is not None and action != 'open') else None),
            'entry_price': float(entry_price), 'commission': float(comm),
            'slippage': float(slip), 'exec_round': exec_round, 'order_price': order_price,
            'day_close': day_close, 'base_price': base_price, 'fill_kind': fill_kind,
            'fp_cost': None, '_prev_mark': prev_mark})

    def mark_day(self, date, contract_close):
        """日终盯市 + 记录(权益/权重/杠杆/品种归因)。"""
        eq_net, eq_gross = self.cash_net, self.cash_gross
        for v, pos in self.positions.items():
            for s in pos['subs']:
                c = contract_close.get(s['symbol'], np.nan)
                if not np.isfinite(c):
                    c = s.get('last_close', s['entry_price'])
                pnl = s['qty'] * s['unit'] * (c - s['entry_price']) * pos['direction']
                eq_net += pnl
                eq_gross += pnl
        self.daily.append({'date': date, 'cash_net': self.cash_net,
                           'cash_gross': self.cash_gross, 'equity_net': eq_net,
                           'equity_gross': eq_gross, 'positions': len(self.positions)})
        w = np.zeros(len(self.varieties))
        tot_notional = 0.0
        for v, pos in self.positions.items():
            notional_v = 0.0
            for s in pos['subs']:
                c = contract_close.get(s['symbol'], np.nan)
                if not np.isfinite(c):
                    c = s.get('last_close', s['entry_price'])
                notional_v += s['qty'] * s['unit'] * c
            if v in self.vi:
                w[self.vi[v]] = notional_v * pos['direction'] / self.capital
            tot_notional += notional_v
        self.weights.append(w)
        self.leverage.append(tot_notional / self.capital)
        vpnl = np.zeros(len(self.varieties))
        for tr in self.trades[self._day_start:]:
            vi = self.vi.get(tr['variety'])
            if vi is None:
                continue
            costs = (tr.get('commission') or 0.0) + (tr.get('slippage') or 0.0)
            if tr['action'] == 'open':
                vpnl[vi] -= costs
                continue
            d = 1 if tr['direction'] == 'long' else -1
            pm = tr.get('_prev_mark')
            if pm is not None and np.isfinite(pm):
                vpnl[vi] += (tr['price'] - float(pm)) * tr['quantity'] * \
                    P.TRADE_UNITS.get(tr['variety'], 1.0) * d - costs
            else:
                vpnl[vi] += (tr.get('pnl') or 0.0) - costs
        for v, pos in self.positions.items():
            vi = self.vi.get(v)
            if vi is None:
                continue
            for s in pos['subs']:
                c = contract_close.get(s['symbol'], np.nan)
                if not np.isfinite(c):
                    c = s.get('last_close', s['entry_price'])
                pm = s.get('last_close', s['entry_price'])
                vpnl[vi] += s['qty'] * s['unit'] * (c - pm) * pos['direction']
        self.var_pnl.append(vpnl)
        for v, pos in self.positions.items():
            for s in pos['subs']:
                c = contract_close.get(s['symbol'], np.nan)
                if not np.isfinite(c):
                    c = s.get('last_close', s['entry_price'])
                s['last_close'] = float(c)
        self._day_start = len(self.trades)

    def finalize(self, out_dir, label, extra_meta=None):
        """写结果文件(契约对齐 jesse: daily_account/trades/weights/leverage/... )。"""
        os.makedirs(out_dir, exist_ok=True)
        daily = pd.DataFrame(self.daily)
        trades = pd.DataFrame(self.trades)
        eq = (pd.Series(daily['equity_net'].values, index=pd.DatetimeIndex(daily['date']))
              if len(daily) else pd.Series(dtype=float))
        m = P.compute_metrics(eq, self.capital, trades if len(trades) else None)
        yr = P.yearly_returns(eq, self.capital) if len(eq) else pd.Series(dtype=float)
        oos = (P.oos_metrics(eq, self.capital, '2021-01-01', trades if len(trades) else None)
               if len(eq) else {})
        W = np.array(self.weights) if self.weights else np.zeros((0, len(self.varieties)))
        lev = np.array(self.leverage) if self.leverage else np.zeros(0)
        VP = np.array(self.var_pnl) if self.var_pnl else np.zeros((0, len(self.varieties)))
        att = float(VP.sum()) if VP.size else 0.0
        eq_tot = float(eq.values[-1] - self.capital) if len(eq) else 0.0
        print(f'[审计-腿] {label} 品种归因合计 {att:,.2f} vs 总PnL {eq_tot:,.2f} '
              f'(差 {att-eq_tot:,.2f}, 应≈0) | 成交 {len(trades)}笔', flush=True)
        print(P.metrics_summary_line(label, m), flush=True)
        dt = daily['date'].values if len(daily) else np.array([])
        pd.DataFrame(VP, index=dt, columns=self.varieties).to_csv(
            os.path.join(out_dir, 'variety_daily_pnl.csv'), index_label='date')
        pd.DataFrame(W, index=dt, columns=self.varieties).to_csv(
            os.path.join(out_dir, 'weights.csv'), index_label='date')
        pd.DataFrame({'leverage': lev}, index=dt).to_csv(
            os.path.join(out_dir, 'leverage.csv'), index_label='date')
        daily.to_csv(os.path.join(out_dir, 'daily_account.csv'), index=False)
        if self.intraday:
            pd.DataFrame(self.intraday).to_csv(
                os.path.join(out_dir, 'intraday.csv'), index=False)
        if len(trades):
            trades = trades.drop(columns=['_prev_mark'], errors='ignore')
        trades.to_csv(os.path.join(out_dir, 'trades.csv'), index=False)
        with open(os.path.join(out_dir, 'summary.txt'), 'w', encoding='utf-8') as f:
            f.write(f'{label} | 腿资金{self.capital:,.0f} | 框架口径(费万1+滑点)\n')
            f.write(P.metrics_summary_line('指标', m) + '\n')
            if oos:
                f.write(f'OOS(2021+): 夏普{oos.get("sharpe", np.nan):.3f} '
                        f'区间累计{oos.get("cum", np.nan):+.2%} '
                        f'回撤{oos.get("max_dd", np.nan):.2%}\n')
            f.write('逐年: ' + ', '.join(f'{y}:{v*100:.1f}' for y, v in yr.items()) + '\n')
            f.write('触板被挡: ' + P._limit_blocked_line(self.limit_blocked, len(trades))
                    + '\n')
        meta = {'label': label, 'capital': self.capital,
                'start': str(dt[0]) if len(dt) else None,
                'end': str(dt[-1]) if len(dt) else None,
                'n_trades': int(len(trades)),
                'limit_blocked': int(self.limit_blocked),
                'built': time.strftime('%Y-%m-%d %H:%M:%S')}
        if extra_meta:
            meta.update(extra_meta)
        with open(os.path.join(out_dir, 'meta.json'), 'w', encoding='utf-8') as f:
            json.dump(meta, f, ensure_ascii=False, indent=2, default=str)
        return m


# ============================================================
# 信号准备(共享) + 单腿模拟
# ============================================================
def prepare_signal(data, feats, entry_ok_by_year, danger_by_year, prob30_by=None):
    """预先计算各腿共享的信号侧张量(逐品种), 供 10 个腿复用(只算一次)。

    Args: data, feats, entry_ok_by_year, danger_by_year,
          prob30_by(run_folds_aw 第5个返回值; 供并发打满时按信号强度填格)
    Returns: dict{v: {dirv(2h), ctx(2h), dir30/ok30_by/mv30/p30_by(30min轴), ep_v, t2h}} + idx/tds
    算法: dirv/ctx 取自 feats; 30min 轴 reindex; ok30_by 逐年前推 OOS;
          p30_by 逐年的 prob 在 30min 轴取值(None → {} 表示不做填格排序);
          t2h=该品种自身 2h 索引(纯时序版按品种覆盖, 各品种不同)
    边界: 品种2h缺失→t2h 为空集; prob30_by 缺该品种 → p30_by 为空 dict(排序退化为入队顺序)
    """
    b30, b2h = data['b30'], data['b2h']
    idx = b30['close'].index
    tds = P.map_trade_date(idx)
    ep_all = data['episode']['ep_id']            # ★审计修复: Episode 归属的因果口径见下
    sig = {}
    for v in POOL:
        f = feats[v]
        # ★审计修复: ep_id 由"当日最终收盘"派生的 Root 得到 → 盘中/夜盘直接取当日 ep_id 属前视。
        #   'ep_prev' = 上一已完成交易日的 ep_id(shift1); 'ep_cur' = 当日 ep_id。
        #   决策时按 EP_MODE 取用(见 simulate_leg._ep_key):
        #     legacy → 用 ep_cur(前视, 仅对照); shift1(默认) → 一律 ep_prev(与特征层
        #     "day d 只用 Root_{d-1}"同约定); asof → 15:00 桶用 ep_cur(当日日线已收盘)、其余 ep_prev。
        ep_src = ep_all[v]
        sig[v] = {
            'dirv': f['_dir'],
            'ctx': T.danger_ctx_features(data, feats, v),
            'dir30': f['_dir'].reindex(idx).values,
            'mv30': f['move'].reindex(idx).values,
            'ok30_by': {Y: entry_ok_by_year[Y][v].reindex(idx).values
                        for Y in entry_ok_by_year},
            'p30_by': ({Y: prob30_by[Y][v] for Y in prob30_by}
                       if prob30_by is not None else {}),
            'ep_prev': ep_src.shift(1),
            'ep_cur': ep_src,
            't2h': set(pd.DatetimeIndex(b2h['close'][v].dropna().index)),
        }
    return {'idx': idx, 'tds': tds, 'v': sig}


def simulate_leg(data, sig, feats, danger_by_year, beta_w1=None,
                 exec_mode='passive', main_only=False, use_stop=True):
    """单腿(指定相位/执行模式)全池事件驱动模拟 → AwLedger。

    Args:
        data, sig(prepare_signal), feats, danger_by_year
        beta_w1(DataFrame index=30min, cols=品种): 主力仓位权重(α系数比, 已因果shift1);
                 None 或 main_only→全主力
        exec_mode('mkt'|'passive'); main_only(True=只用主力, 消融对照); use_stop(bool)
    Returns: AwLedger
    算法: 逐30min bar: ①执行上一bar挂起动作(错位成交; **先出场后入场, 入场按触发 bar 的
          Entry 信号强度 prob 降序填格** —— 纯时序版并发上限被结构性打满, 需有序填格)
          ②盘中保守止损 ③2h边界更新/Rev2/Danger动态止损/逐品种独立入场判定(受单腿
          ≤POS_CAP 约束); 各品种只在自己的 2h 桶上决策(**网格按品种覆盖, 含夜盘/凌晨盘**);
          成交价直接取该腿**自身错位合约网格**(data['con30_by_symbol'])的 open/close,
          被动挂单在同相位 bar 内判定触及/末段强制对齐 —— 指数与合约同相位, 无跨相位错配
    边界: 主力缺失/无合约bar→跳过; 该年无模型→不交易; 该 bar 无该品种 bar→无决策
    """
    b30, b2h = data['b30'], data['b2h']
    c30, h30, l30 = b30['close'], b30['high'], b30['low']
    c2, h2, l2, a2 = b2h['close'], b2h['high'], b2h['low'], b2h['atr']
    main_map, second_map = data['main_map'], data['second_map']
    con = data['con30_by_symbol']
    idx, tds = sig['idx'], sig['tds']
    S = sig['v']
    led = AwLedger(CAPITAL, POOL)
    mr = data.get('mr') or {}   # ★新增: {'con': 逐合约精确表, 'var': 品种级中位数表}
    _mr_con, _mr_var = mr.get('con'), mr.get('var')

    # ★研究方向③: 动态风险预算/复利状态(默认 off → cap_ref 恒为 CAPITAL, 与定稿逐分钱等价)
    cap_ref = [float(CAPITAL)]        # 当前风险预算基准(名义 = cap_ref × LEV_PER_POS × w)
    _eq_prev = [float(CAPITAL)]       # 上一交易日末权益(算日收益)
    _peak_eq = [float(CAPITAL)]       # 权益历史峰值(算回撤)
    _ret_hist = []                    # 已实现日收益序列(算已实现波动)

    def _upd_cap_ref(eq):
        """按当日末盯市权益更新风险预算基准(因果: 只用已完成交易日; 仅 COMPOUND!='off' 时调用)。

        Args: eq(当日末盯市权益); Returns: 新的 cap_ref(float)
        算法: 按 COMPOUND 模式算倍率 mult → CAPITAL×mult → 全局 clip[FLOOR×CAPITAL, CAP×CAPITAL]
        边界: voltarget 的历史样本不足 VOLWIN → mult=1(退化回基准); 分母非正 → 1
        """
        if COMPOUND == 'full':
            mult = eq / CAPITAL
        elif COMPOUND == 'gamma':
            mult = (max(eq, 1e-9) / CAPITAL) ** COMPOUND_GAMMA
        elif COMPOUND == 'voltarget':
            if len(_ret_hist) >= COMPOUND_VOLWIN:
                sd = float(np.std(_ret_hist[-COMPOUND_VOLWIN:], ddof=1))
                mult = COMPOUND_TARGET_VOL / sd if sd > 1e-9 else 1.0
            else:
                mult = 1.0
        elif COMPOUND == 'ddstop':
            dd = (1.0 - eq / _peak_eq[0]) if _peak_eq[0] > 0 else 0.0
            mult = max(1.0 - dd / COMPOUND_DDSTOP, 0.0) if COMPOUND_DDSTOP > 1e-9 else 1.0
        else:
            mult = 1.0
        return float(np.clip(CAPITAL * mult, COMPOUND_FLOOR * CAPITAL,
                             COMPOUND_CAP * CAPITAL))

    def _rate(v, sym, td):
        """保证金率查找: 逐合约精确优先, 缺失回退品种级中位数。

        Args: v(品种), sym(合约), td(交易日); Returns: float 或 NaN
        """
        if _mr_con is not None:
            try:
                r = _mr_con.at[td, sym]
                if np.isfinite(r):
                    return float(r)
            except (KeyError, TypeError):
                pass
        if _mr_var is not None:
            try:
                r = _mr_var.at[td, v]
                if np.isfinite(r):
                    return float(r)
            except (KeyError, TypeError):
                pass
        return np.nan

    # ★初稿改动(B) ATR 风险平价(R2)的因果权重上下文(仅 SIZING!='fixed' 时构建):
    #   atr%(v,t) = 30min ATR / 30min close(该品种自身、决策 bar 处已完成值);
    #   ref_Y = 训练窗 [Y-3,Y-1) 内"池内 atr%"中位数(逐年, 严格因果)
    if SIZING != 'fixed':
        atrp_df = (data['b30']['atr'] / data['b30']['close']).astype('float64')
        atrp = {v: atrp_df[v].values.astype('float64') for v in atrp_df.columns}
        _ref_atr = {}
        for Y in T.WF_YEARS:
            _msk = (tds >= pd.Timestamp(f'{Y-3}-01-01')) & (tds < pd.Timestamp(f'{Y-1}-01-01'))
            _vals = atrp_df.values[_msk]
            _ref_atr[Y] = float(np.nanmedian(_vals)) if _vals.size else np.nan
    else:
        atrp, _ref_atr = {}, {}

    def _siz_w(v, bi):
        """R2 相对仓位权重 w = clip(ref_Y/atr%, 0.3, 2.5), 再全局 clip[0.2, 3.0]; 缺失 → 1.0。

        Args: v(品种), bi(决策 2h bar 在 30min 轴 idx 上的下标; None/越界 → 回退 1.0)
        Returns: float(权重, 恒有限)
       算法: atr% 取该品种自身在决策 bar 处的已完成 ATR/close; ref 取该交易年训练窗池内中位数;
             两处因果(决策在 bar 收盘做出); 结果再夹到全局安全区间
        边界: atrp/ref 缺失或 atr%≤1e-9 → 1.0(退化回基准, 不因缺失停机)
        """
        a = atrp.get(v)
        if a is None or bi is None or int(bi) < 0 or int(bi) >= len(a):
            return 1.0
        av = a[int(bi)]
        if not np.isfinite(av) or av <= 1e-9:
            return 1.0
        Y = int(pd.Timestamp(tds[int(bi)]).year)
        ref = _ref_atr.get(Y, np.nan)
        if not np.isfinite(ref):
            return 1.0
        return float(np.clip(np.clip(ref / av, SIZING_CLIP[0], SIZING_CLIP[1]),
                             SIZING_BASE_CLIP[0], SIZING_BASE_CLIP[1]))
    positions = {}
    pending = []          # [(variety, action_dict)] 待下一bar执行
    blk = [0]             # 涨跌停触板被挡次数(入场/出场/止损合计; 收尾写入 led)
    tds_arr = pd.DatetimeIndex(tds)
    is_day_end = np.append(tds_arr[1:] != tds_arr[:-1], True)   # 当日最后一根bar
    st = {v: {'stop': None, 'mfe': 0.0, 'mae': 0.0, 'hold': 0,
              'entry_price': 0.0, 'basis': {}, 'ep_entries': {}, 'ep_stopped': {},
              'ep_reentry': {}}
          for v in POOL}

    def _cbar(sym, t):
        df = con.get(sym)
        if df is None or t not in df.index:
            return None
        r = df.loc[t]
        return (float(r['open']), float(r['high']), float(r['low']), float(r['close']))

    def _stop_exit(pos, s, t, td):
        """逐合约判定止损并给出成交价; 任一合约触价则整仓离场。

        Args: pos(led 持仓), s(st[v] 状态, 含 'stop'/'basis'), t(bar), td(交易日)
        Returns: (prices, meta) 或 None(未触发 / 触板被挡)
        算法: 止损位按各合约相对主力的基差比 basis 投影到该合约价格空间
              → 该合约自身bar判定(开盘穿越→开盘价, 否则止损价); 未触及但整仓已离场
              → 按该合约bar收盘价平(避免把主力价错配到次主力);
              ★涨跌停: 逐个 sub 判"卖出可成交"(can_trade(-d)), 任一被挡 → 整仓本次
              不止损(维持既有"任一合约触价则整仓离场"的整仓语义), 持仓与 stop 位保留,
              下一 bar 复检时自然重试
        边界: 无合约bar→按最后已知价; limits 缺失→fail-open
        """
        d = pos['direction']
        hits, triggered = {}, False
        for x in pos['subs']:
            sym = x['symbol']
            b = s.get('basis', {}).get(sym, 1.0)
            cb = _cbar(sym, t)
            px = T._stop_hit(d, s['stop'] * b, h30.at[t, v], l30.at[t, v], cb)
            if px is not None:
                triggered = True
            hits[sym] = (px, cb)
        if not triggered:
            return None
        prices, meta = {}, {}
        for x in pos['subs']:
            sym = x['symbol']
            px, cb = hits[sym]
            if px is None:
                px = cb[3] if cb is not None else x.get('last_close', x['entry_price'])
            if not limit_ok(data.get('limits'), sym, td, -d, px):
                blk[0] += 1                # 任一合约触板 → 整仓本次离场作废(下一 bar 自然重试)
                return None
            prices[sym] = float(px)
            meta[sym] = {'base_price': float(px), 'fill_kind': 'stop', 'order_price': None,
                         'day_close': data['dclose'].get((sym, td), np.nan),
                         'slip_ticks': P.C.SLIPPAGE_TICKS}
        return prices, meta

    def _fill_price(sym, t, role_dir, base_kind, order_px=None):
        """返回 (成交价, base_price, fill_kind)。role_dir: 'entry'|'exit'; base_kind: 'o'|'c'。

        Args: sym(合约), t(错位30min标签), role_dir/order_px(被动挂单价, mkt时忽略),
              base_kind('o'=挂单基准取该bar开盘, 'c'=取该bar收盘)
        Returns: (成交价, base_price, 'mkt'|'passive'|'forced') 或 (None,None,None)
        算法: 取该腿错位合约bar(与指数同相位); 市价/无挂单→按 base 成交;
              被动: 买入挂单价<base→低点触及则按挂价, 否则窗口末段强制按该bar收盘
        边界: 合约bar缺失/开盘NaN→(None,None,None)
        """
        cb = _cbar(sym, t)
        if cb is None or not np.isfinite(cb[0]):
            return None, None, None
        op, hi, lo, cl = cb
        base = op if base_kind == 'o' else cl
        base_px = base
        if order_px is None or exec_mode == 'mkt':
            return base_px, base_px, 'mkt'
        # 被动挂单: 触及则按挂价成交, 未触及则窗口末段强制按收盘价
        if role_dir == 'entry':
            touched = (lo <= order_px) if order_px < base else (hi >= order_px)
        else:
            touched = (hi >= order_px) if order_px > base else (lo <= order_px)
        if touched:
            return float(order_px), base_px, 'passive'
        return float(cl), base_px, 'forced'

    def _plan_subs(td, t, v, d, sym_m, unit, tick, bi=None):
        """规划某品种在某 bar 的开仓腿(主力+可选次主力, β 手数比)。

        Args:
            td(交易日), t(错位30min标签), v(品种), d(方向 ±1),
            sym_m(当前因果主力合约), unit/tick(合约规格)
        Returns:
            (subs, blocked): subs=[{role,symbol,w,price,base_price,fill_kind,
            order_price,day_close,slip_ticks,qty,unit,tick}] 或 []; blocked=True 表示
            任一腿成交价触涨跌停板(fail-open 之外被挡), 调用方应放弃本次整品种动作
        算法(与定稿逐行同源):
            1. 次主力 = 该品种当日 second_map(与主力不同合约才纳入);
            2. 目标名义 = (腿资金×LEV_PER_POS) × ATR风险平价权重(R2; w=clip(ref_Y/atr%,0.3,2.5));
               主力权重 w_main = β系数比(无→全主力);
            3. 逐腿取该腿错位合约 bar 开盘为基准, 挂价=入场方向偏移 ENTRY_TICKS tick,
               经 _fill_price 成交(市价/被动); 任一腿触板 → blocked;
            4. 单腿→qty=floor(名义/(价格×乘数)); 双腿→总手数按 w 拆分(向下取整),
               n_tot=1 时给权重更大一侧;
        边界:
            - 主力缺失/unit 缺失/无合约 bar → 返回 ([], False)(自然跳过);
            - 高价品种单手续名义超预算(qty=0) → 空计划(不交易, 避免杠杆失控);
            - 换月路径复用本函数时同样守"触板则整品种作废(旧仓保留)"。
        """
        if sym_m is None or not unit:
            return [], False
        sym_s = None
        if not main_only:
            s2 = (second_map.at[td, v]
                  if (td in second_map.index and v in second_map.columns) else None)
            if isinstance(s2, str) and s2 != sym_m:
                sym_s = s2
        # ★初稿改动(B): 目标名义额 = 基准(风险预算×LEV_PER_POS) × ATR风险平价权重(R2)
        #   ★研究方向③: 基准由 CAPITAL 换成 cap_ref(默认 off 时 cap_ref≡CAPITAL, 逐分钱等价)
        w_sz = 1.0 if SIZING == 'fixed' else _siz_w(v, bi)
        notional = cap_ref[0] * LEV_PER_POS * w_sz
        w_main = 1.0 if (main_only or beta_w1 is None) else act_w1(beta_w1, t, v)
        cand = []
        blocked = False
        for role, sym, w in (('main', sym_m, w_main), ('second', sym_s, 1.0 - w_main)):
            if sym is None or w <= 0:
                continue
            cb = _cbar(sym, t)
            if cb is None:
                continue
            base = cb[0]
            limit = (base - ENTRY_TICKS * tick) if d == 1 else (base + ENTRY_TICKS * tick)
            px, bpx, fk = _fill_price(sym, t, 'entry', 'o', limit)
            if px is None:
                continue
            if not limit_ok(data.get('limits'), sym, td, d, px):
                # 任一腿触板 → 整品种放弃本次开仓(主/次须同开以守 β 手数比, 部分成交会
                # 长期欠配且无补足逻辑); 待后续边界自然重试
                blocked = True
                break
            cand.append({'role': role, 'symbol': sym, 'w': float(w),
                         'price': px, 'base_price': bpx, 'fill_kind': fk,
                         'order_price': limit,
                         'day_close': data['dclose'].get((sym, td), np.nan),
                         'slip_ticks': 0 if fk == 'passive' else P.C.SLIPPAGE_TICKS})
        if blocked or not cand:
            return [], blocked
        # 目标名义 N 按 β 系数比 → 手数比; 总手数向下取整以守住风险预算
        # (高价品种如 j/jm 单手续名义即超预算 → 自然跳过, 避免杠杆失控)
        if len(cand) == 1:
            c = cand[0]
            q = int(notional / (c['price'] * unit))
            plan = [(c, q)] if q > 0 else []
        else:
            ca, cbb = cand
            v_avg = ca['w'] * ca['price'] * unit + cbb['w'] * cbb['price'] * unit
            n_tot = int(notional / max(v_avg, 1e-9))
            if n_tot <= 0:
                plan = []
            elif n_tot == 1:
                plan = [(ca, 1)] if ca['w'] >= cbb['w'] else [(cbb, 1)]
            else:
                n1 = min(max(int(round(n_tot * ca['w'])), 1), n_tot - 1)
                plan = [(ca, n1), (cbb, n_tot - n1)]
        subs = []
        for c, q in plan:
            if q <= 0:
                continue
            s_ = dict(c)
            s_.update({'qty': int(q), 'unit': unit, 'tick': tick})
            subs.append(s_)
        return subs, False

    def _reset_pos_state(v, subs, ref_sym):
        """新开/换月后重置该品种持仓态(MFE/MAE/持有数/止损路径 + 基差)。

        Args: v(品种), subs(当前全部持仓腿, 含 symbol/price/qty),
              ref_sym(基差参考合约 = 当前主力; 缺失则退回首个腿)
        Returns: 无(原位改 st[v])
        算法: stop=None(无初始硬止损), mfe=mae=0, hold=0;
              entry_price=各腿价格按手数加权; basis=各腿价/参考合约价(投影止损用)
        边界: subs 空 → 调用方保证不会传入空(仅在持仓存在时调用);
              换月后 subs 为"保留腿+新腿"的合并集合, 基差按当前主力统一重算。
        """
        s = st[v]
        s['stop'] = None
        s['mfe'] = s['mae'] = 0.0
        s['hold'] = 0
        s['entry_price'] = float(np.average([x['price'] for x in subs],
                                            weights=[x['qty'] for x in subs]))
        ref = next((x['price'] for x in subs if x['symbol'] == ref_sym), subs[0]['price'])
        s['basis'] = {x['symbol']: x['price'] / ref for x in subs}

    def _need_roll(data, v, td, pos):
        """持仓换月守卫判定: 持有合约是否"已淡出当前因果主/次 pair"或"临到期"。

        Args:
            data(含 _ttm_by_sym), v(品种), td(交易日), pos(AwLedger 持仓 dict)
        Returns: bool(True=应换月)
        算法(口径 = "持仓合约须始终属于当前主/次 pair"):
            1. 目标 pair = 当日因果 main_map/second_map 的非空合约集合;
            2. 目标为空 或 目标==持仓集合(无从换起) → False;
            3. 任一持仓合约 ∉ 目标 pair(已淡出主/次 → 流动性/到期风险) → True;
            4. 否则(持仓含于目标)再看到期: 任一持仓合约 ttm < ROLL_TTM_DAYS → True;
               无到期信息(NaN/缺列) → 不触发到期类换月。
        边界:
            - 目标==持仓 → False(避免"换到自己"的空操作与无谓成本);
            - ttm 缺失 → 只有"淡出 pair"条件可触发; 二者皆不满足 → False。
        备注: leg0 实测表明"跟踪主/次 pair"(本口径)优于"仅主力换月/临到期"的最小口径
              —— 前者回撤/Calmar 改善更大(见 ts_xsec_audit 对比)。
        """
        mm = (main_map.at[td, v] if (td in main_map.index and v in main_map.columns
              and isinstance(main_map.at[td, v], str)) else None)
        ss = (second_map.at[td, v] if (td in second_map.index and v in second_map.columns
              and isinstance(second_map.at[td, v], str)) else None)
        target = {x for x in (mm, ss) if x}
        held_syms = {x['symbol'] for x in pos['subs']}
        if not target or target == held_syms:
            return False
        if held_syms - target:                     # 有持仓合约已淡出当前主/次 pair
            return True
        tm = data.get('_ttm_by_sym') or {}
        for sym in held_syms:
            ser = tm.get(str(sym))
            if ser is not None and td in ser.index:
                t = float(ser.loc[td])
                if np.isfinite(t) and t < ROLL_TTM_DAYS:
                    return True
        return False

    for i, t in enumerate(idx):
        td = tds[i]
        if td is pd.NaT or td is None:
            continue
        if t < pd.Timestamp(BACKTEST_START):
            continue
        # ---- 1) 执行挂起动作 ----
        if pending:
            # ★纯时序版: 并发格子被结构性打满 → 先执行出场动作(腾格), 再按 Entry 信号强度
            #   (触发 bar 的 prob, 入队时记录) 降序填入, 避免"遍历顺序靠前的品种"系统性占位
            order = sorted(pending, key=lambda pa: (0 if pa[1]['kind'] != 'enter' else 1,
                                                    -(pa[1].get('p') if np.isfinite(
                                                        pa[1].get('p', np.nan)) else 0.0)))
            for v, act in order:
                sym_m = main_map.at[td, v] if (td in main_map.index and v in main_map.columns
                                               and isinstance(main_map.at[td, v], str)) else None
                if sym_m is None:
                    continue
                unit, tick = P.contract_spec(sym_m, data['cache'])
                if not unit:
                    continue
                if act['kind'] == 'enter' and v not in positions:
                    if len(positions) >= POS_CAP:
                        continue
                    subs, blocked = _plan_subs(td, t, v, act['dir'], sym_m, unit, tick,
                                               bi=act.get('bi'))
                    if blocked:
                        blk[0] += 1
                        continue
                    if not subs:
                        continue
                    positions[v] = True
                    led.open_position(td, v, act['dir'], subs, ep=act['ep'])
                    _reset_pos_state(v, subs, sym_m)
                    st[v]['ep_entries'][act['ep']] = \
                        st[v]['ep_entries'].get(act['ep'], 0) + 1
                elif act['kind'] == 'roll' and v in positions:
                    pos = led.positions.get(v)
                    if pos is None:
                        continue
                    d = pos['direction']
                    old_ep = pos.get('ep')
                    # 当前因果主/次 pair(执行 bar 的交易日)
                    any_str = lambda x: isinstance(x, str)                    # noqa: E731
                    mm_t = (main_map.at[td, v] if (td in main_map.index
                            and v in main_map.columns and any_str(main_map.at[td, v]))
                            else None)
                    ss_t = (second_map.at[td, v] if (td in second_map.index
                            and v in second_map.columns and any_str(second_map.at[td, v]))
                            else None)
                    target = {x for x in (mm_t, ss_t) if x}
                    if not target:
                        continue
                    held_syms = {x['symbol'] for x in pos['subs']}
                    # ★只换"真正淡出"的腿: 平掉不再属于主/次 pair 的腿; 保留未变腿(无往返成本)
                    to_close = [x['symbol'] for x in pos['subs']
                                if x['symbol'] not in target]
                    plan_subs, blocked = _plan_subs(td, t, v, d, sym_m, unit, tick,
                                                    bi=act.get('bi'))
                    if blocked:
                        blk[0] += 1        # 换月与新开同规则: 触板则本次作废, 旧仓保留
                        continue
                    plan_by_sym = {p['symbol']: p for p in plan_subs}
                    # 目标中"当前未持有"的角色 → 用 _plan_subs 的 β/名义计划补开该腿
                    to_open = []
                    for sy in (mm_t, ss_t):
                        if sy and sy not in held_syms and sy in plan_by_sym:
                            to_open.append(plan_by_sym[sy])
                    if not to_close and not to_open:
                        continue
                    # 双边同步: 同一 bar 先平淡出腿(按各腿自身价格空间), 再补开缺失腿
                    prices, meta = {}, {}
                    for sym in to_close:
                        cb = _cbar(sym, t)
                        px = float(cb[0]) if (cb is not None and np.isfinite(cb[0])) \
                            else float(next((x.get('last_close', x['entry_price'])
                                             for x in pos['subs'] if x['symbol'] == sym),
                                            0.0))
                        prices[sym] = px
                        meta[sym] = {'base_price': px, 'fill_kind': 'roll',
                                     'order_price': None,
                                     'day_close': data['dclose'].get((sym, td), np.nan),
                                     'slip_ticks': P.C.SLIPPAGE_TICKS}
                    if to_close:
                        led.close_subs(td, v, to_close, prices, 'close_replace', meta=meta)
                    if to_open:
                        led.add_subs(td, v, to_open, direction=d)
                    # 重算持仓态(保留腿 + 新腿), 基差以当前主力为参考
                    pos2 = led.positions.get(v)
                    if pos2 is None:
                        positions.pop(v, None)
                        st[v]['stop'] = None
                        continue
                    pos2['ep'] = old_ep
                    all_subs = [{'symbol': s['symbol'], 'price': s['entry_price'],
                                 'qty': s['qty']} for s in pos2['subs']]
                    _reset_pos_state(v, all_subs,
                                     mm_t if mm_t else all_subs[0]['symbol'])
                elif act['kind'] == 'exit' and v in positions:
                    pos = led.positions.get(v)
                    if pos is not None:
                        prices, meta = {}, {}
                        d = pos['direction']
                        blocked = False
                        for x in pos['subs']:
                            sym = x['symbol']
                            cb = _cbar(sym, t)
                            if cb is None or not np.isfinite(cb[0]):
                                prices[sym] = np.nan
                                meta[sym] = {}
                                continue
                            base = cb[0] if act.get('fill_bar', 'o') == 'o' else cb[3]
                            limit = (base + EXIT_TICKS * tick) if d == 1 \
                                else (base - EXIT_TICKS * tick)
                            px, bpx, fk = _fill_price(sym, t, 'exit',
                                                      act.get('fill_bar', 'o'), limit)
                            prices[sym] = px
                            meta[sym] = {'base_price': bpx, 'fill_kind': fk,
                                         'order_price': limit,
                                         'day_close': data['dclose'].get((sym, td), np.nan),
                                         'slip_ticks': 0 if fk == 'passive'
                                         else P.C.SLIPPAGE_TICKS}
                            if px is not None and not limit_ok(data.get('limits'), sym, td,
                                                               -d, px):
                                blocked = True      # 任一腿触板 → 整仓本次平仓作废
                        if blocked:
                            blk[0] += 1     # 触板: 持仓滞留(占用 POS_CAP), 后续自然重试
                        else:
                            led.close_position(td, v, prices, act['action'], meta=meta)
                            positions.pop(v, None)
                            st[v]['stop'] = None
            pending = []
        # ---- 2) 盘中保守止损(逐合约按其自身价格空间判定, 消除主力/次主力基差错配) ----
        if use_stop:
            for v in list(positions.keys()):
                s = st[v]
                if s['stop'] is None or v not in led.positions:
                    continue
                pos = led.positions[v]
                res = _stop_exit(pos, s, t, td)
                if res is not None:
                    prices, meta = res
                    led.close_position(td, v, prices, 'stop_loss', meta=meta)
                    s['ep_stopped'][pos['ep']] = True
                    positions.pop(v, None)
                    s['stop'] = None
        # ---- 3) 2h 边界 ----
        for v in POOL:
            if t not in S[v]['t2h']:
                continue
            f = S[v]
            s = st[v]
            # ★持仓换月守卫: 持有合约临到期(ttm<ROLL_TTM_DAYS)或已淡出当前因果主/次
            #   pair → 记入下一bar双边同步换月(continue 跳过本bar止损/Rev2/入场判定)
            if (ROLL_GUARD and v in positions and v in led.positions
                    and not any(p[0] == v for p in pending)
                    and _need_roll(data, v, td, led.positions[v])):
                pending.append((v, {'kind': 'roll',
                                    'dir': led.positions[v]['direction'], 'bi': i}))
                continue
            if v in positions and v in led.positions:
                pos = led.positions[v]
                d = pos['direction']
                cur = d * (float(c2.at[t, v]) - s['entry_price'])
                s['mfe'] = max(s['mfe'], d * (float(h2.at[t, v]) - s['entry_price']))
                s['mae'] = min(s['mae'], d * (float(l2.at[t, v]) - s['entry_price']))
                s['hold'] += 1
                atr = float(a2.at[t, v])
                if _rev2_check(data, v, td, t, d):
                    pending.append((v, {'kind': 'exit', 'action': 'close_no_signal',
                                        'fill_bar': 'o'}))
                elif use_stop and np.isfinite(atr):
                    dy = danger_by_year.get(td.year)
                    vals = T.danger_row(d, cur, s['mfe'], s['mae'], s['hold'], atr,
                                        f['ctx'].loc[t]) if dy is not None else None
                    if vals is not None:
                        prob = float(dy['model'].predict_proba([vals])[0][1])
                        lvl = T.danger_level(prob)
                        if lvl >= 1:
                            anchor = s['entry_price'] + d * s['mfe']
                            desired = anchor - d * T.STOP_BUF[lvl] * atr
                            if s['stop'] is None:
                                s['stop'] = desired
                            else:
                                adv = max(0.0, min((desired - s['stop']) * d,
                                                   T.STOP_ADV[lvl] * atr))
                                s['stop'] = s['stop'] + d * adv
                            res = _stop_exit(pos, s, t, td)
                            if res is not None:
                                prices, meta = res
                                led.close_position(td, v, prices, 'stop_loss', meta=meta)
                                s['ep_stopped'][pos['ep']] = True
                                positions.pop(v, None)
                                s['stop'] = None
            # 开仓(截面已选 + Root有效 + 无持仓): 每Episode 1主开 + 1次Stop后重入
            if v not in positions and not any(p[0] == v for p in pending):
                d = S[v]['dir30'][i]
                oky = S[v]['ok30_by'].get(td.year)
                if np.isfinite(d) and d != 0 and oky is not None and bool(oky[i]):
                    e = _ep_key(S[v], td, t)
                    if e is not None and np.isfinite(e) and int(e) >= 0:
                        e = int(e)
                        am = S[v]['mv30'][i]
                        # 触发 bar 上的 Entry 信号强度(供并发打满时填格排序; 缺失→NaN)
                        arr_p = S[v].get('p30_by', {}).get(td.year)
                        pv = float(arr_p[i]) if arr_p is not None else np.nan
                        if s['ep_entries'].get(e, 0) == 0:
                            pending.append((v, {'kind': 'enter', 'dir': int(d), 'ep': e,
                                                'p': pv, 'bi': i}))
                        elif (s['ep_stopped'].get(e, False)
                              and not s['ep_reentry'].get(e, False)
                              and np.isfinite(am) and am > 0):
                            s['ep_reentry'][e] = True
                            pending.append((v, {'kind': 'enter', 'dir': int(d), 'ep': e,
                                                'p': pv, 'bi': i}))
        # ---- 日终记账(每交易日仅一次: 当日最后一根bar) ----
        if is_day_end[i]:
            cc = {}
            for v, _ in positions.items():
                pos = led.positions.get(v)
                if pos is None:
                    continue
                for x in pos['subs']:
                    c = data['dclose'].get((x['symbol'], td), np.nan)
                    if np.isfinite(c):
                        cc[x['symbol']] = c
            led.mark_day(td, cc)
        # ---- ★新增: 日内(每根30min bar)快照: 权益/名义/占用保证金/持仓数 ----
        _eq = led.cash_net
        _not = 0.0
        _mg = 0.0
        for _v, _pos in led.positions.items():
            for _s in _pos['subs']:
                _cb = _cbar(_s['symbol'], t)
                _c = _cb[3] if _cb is not None else _s.get('last_close', _s['entry_price'])
                _n = _s['qty'] * _s['unit'] * _c
                _eq += _s['qty'] * _s['unit'] * (_c - _s['entry_price']) * _pos['direction']
                _not += abs(_n)
                _r = _rate(_v, _s['symbol'], td)
                if np.isfinite(_r):
                    _mg += abs(_n) * _r
        led.intraday.append({'ts': t, 'date': td, 'equity': float(_eq),
                             'notional': float(_not), 'margin': float(_mg),
                             'n_pos': len(led.positions)})
        # ★研究方向③: 每交易日末按当日盯市权益更新风险预算基准(默认 off → 不更新, 逐分钱等价)
        if is_day_end[i] and COMPOUND != 'off':
            _ret_hist.append((_eq / _eq_prev[0] - 1.0) if _eq_prev[0] > 0 else 0.0)
            _eq_prev[0] = _eq
            _peak_eq[0] = max(_peak_eq[0], _eq)
            cap_ref[0] = _upd_cap_ref(_eq)
    led.limit_blocked = int(blk[0])       # 涨跌停触板被挡次数(写入 summary/meta)
    return led


def act_w1(w1_df, t, v):
    """取该 bar 的主力仓位权重(无→1.0 全主力)。Args: w1_df(可None), t, v"""
    if w1_df is None:
        return 1.0
    try:
        x = w1_df.at[t, v]
    except (KeyError, TypeError):
        return 1.0
    return float(x) if np.isfinite(x) else 1.0


# ============================================================
# 组合聚合(等权 10 腿, 归一到 1×腿资金)
# ============================================================
def aggregate(leg_dirs, out_dir, label):
    """10 腿等权聚合为组合(归一到 1 倍腿资金; 品种列=池内)。

    Args: leg_dirs([(name, dir, capital)]), out_dir, label
    Returns: metrics dict
    算法: 组合权益=Σ(腿权益-资金)/N + 资金; 权重/杠杆/品种PnL 取等权平均;
          trades 拼接; 指标 + 审计恒等式(Σ品种PnL≡Δ权益)
    边界: 腿日历取并集
    """
    os.makedirs(out_dir, exist_ok=True)
    N = len(leg_dirs)
    cap = leg_dirs[0][2]
    cal = set()
    eqs, eqgs, poss, levs, vps, ws, trs = [], [], [], [], [], [], []
    its = []                              # ★新增: 各腿日内快照(供组合级日内保证金图)
    blocked_all = 0                       # 各腿涨跌停触板被挡次数合计(读腿 meta.json)
    for name, d, c in leg_dirs:
        mp = os.path.join(d, 'meta.json')
        if os.path.exists(mp):
            try:
                with open(mp, 'r', encoding='utf-8') as f:
                    blocked_all += int(json.load(f).get('limit_blocked', 0) or 0)
            except (ValueError, OSError, TypeError):
                pass
        da = pd.read_csv(os.path.join(d, 'daily_account.csv'), parse_dates=['date'])
        da['date'] = pd.DatetimeIndex(da['date']).normalize()
        g = da.groupby('date')
        eqs.append(g['equity_net'].last())
        eqgs.append(g['equity_gross'].last())
        poss.append(g['positions'].last())
        cal |= set(eqs[-1].index)
        lv = pd.read_csv(os.path.join(d, 'leverage.csv'), index_col=0, parse_dates=True)
        lv.index = pd.DatetimeIndex(lv.index).normalize()
        levs.append(lv.groupby(level=0)['leverage'].last())
        vp = pd.read_csv(os.path.join(d, 'variety_daily_pnl.csv'), index_col=0,
                         parse_dates=True)
        vp.index = pd.DatetimeIndex(vp.index).normalize()
        vps.append(vp.groupby(level=0).sum())
        w = pd.read_csv(os.path.join(d, 'weights.csv'), index_col=0, parse_dates=True)
        w.index = pd.DatetimeIndex(w.index).normalize()
        ws.append(w.groupby(level=0).last())
        t = pd.read_csv(os.path.join(d, 'trades.csv'))
        if len(t):
            t['date'] = pd.to_datetime(t['date'], format='mixed')
            t['leg'] = name
            trs.append(t)
        ip = os.path.join(d, 'intraday.csv')
        if os.path.exists(ip):
            ii = pd.read_csv(ip, parse_dates=['ts'])
            if len(ii):
                ii = ii.set_index('ts')
                _kc = [c for c in ('equity', 'notional', 'margin', 'n_pos')
                       if c in ii.columns]
                its.append(ii[_kc])
    cal = pd.DatetimeIndex(sorted(cal))
    port_eq = sum(e.reindex(cal).ffill().fillna(cap) for e in eqs) / N
    port_eqg = sum(e.reindex(cal).ffill().fillna(cap) for e in eqgs) / N
    port_pos = sum(p.reindex(cal).ffill().fillna(0) for p in poss) / N
    port_lev = sum(l.reindex(cal).ffill().fillna(0) for l in levs) / N
    port_vp = sum(v.reindex(cal).fillna(0) for v in vps) / N
    port_w = sum(w.reindex(cal).ffill().fillna(0) for w in ws) / N
    if its:                               # ★组合级日内快照 = 各腿按 ts 对齐后等权平均
        tscal = pd.DatetimeIndex(sorted(set().union(*[set(i.index) for i in its])))
        port_it = sum(i.reindex(tscal).ffill().fillna(0.0) for i in its) / len(its)
    else:
        port_it = None
    trades_all = pd.concat(trs, ignore_index=True) if trs else pd.DataFrame()
    m = P.compute_metrics(port_eq, cap, trades_all if len(trades_all) else None)
    yr = P.yearly_returns(port_eq, cap)
    oos = P.oos_metrics(port_eq, cap, '2021-01-01',
                        trades_all if len(trades_all) else None)
    att = float(port_vp.values.sum())
    tot = float(port_eq.values[-1] - cap)
    print(f'[审计-组合] 品种归因 {att:,.2f} vs 总PnL {tot:,.2f} (差 {att-tot:,.2f}, 应≈0) '
          f'| {N}腿 | {len(trades_all)}笔', flush=True)
    print(P.metrics_summary_line(label, m), flush=True)
    pd.DataFrame({'cash_net': port_eq, 'cash_gross': port_eqg, 'equity_net': port_eq,
                  'equity_gross': port_eqg, 'positions': port_pos}).to_csv(
        os.path.join(out_dir, 'daily_account.csv'), index_label='date')
    port_vp.to_csv(os.path.join(out_dir, 'variety_daily_pnl.csv'), index_label='date')
    if port_it is not None:
        port_it.to_csv(os.path.join(out_dir, 'intraday.csv'), index_label='ts')
    port_w.to_csv(os.path.join(out_dir, 'weights.csv'), index_label='date')
    pd.DataFrame({'leverage': port_lev}).to_csv(os.path.join(out_dir, 'leverage.csv'),
                                                index_label='date')
    trades_all.to_csv(os.path.join(out_dir, 'trades.csv'), index=False)
    L = [f'{label} | 10腿等权(各腿资金{cap/1e4:.0f}万, 组合归一1倍)',
         f'窗口: {cal[0].date()} ~ {cal[-1].date()} | {len(cal)}日',
         P.metrics_summary_line('组合指标', m),
         f'OOS(2021+): 夏普{oos.get("sharpe", np.nan):.3f} '
         f'区间累计{oos.get("cum", np.nan):+.2%} 回撤{oos.get("max_dd", np.nan):.2%}',
         '逐年: ' + ', '.join(f'{y}:{v*100:.1f}' for y, v in yr.items()), '',
         f'平均杠杆 {float(port_lev.mean()):.3f} | 平均持仓 {float(port_pos.mean()):.2f}',
         f'触板被挡({N}腿合计): '
         + P._limit_blocked_line(blocked_all, len(trades_all)),
         f'审计: 归因 {att:,.2f} vs 总PnL {tot:,.2f} (差 {att-tot:,.2f})']
    report = '\n'.join(L)
    with open(os.path.join(out_dir, 'summary.txt'), 'w', encoding='utf-8') as f:
        f.write(report + '\n')
    with open(os.path.join(out_dir, 'meta.json'), 'w', encoding='utf-8') as f:
        json.dump({'label': label, 'legs': [n for n, _, _ in leg_dirs],
                   'capital_per_leg': cap, 'limit_blocked': int(blocked_all),
                   'built': time.strftime('%Y-%m-%d %H:%M:%S')},
                  f, ensure_ascii=False, indent=2)
    return m


# ============================================================
# 流程
# ============================================================
def _leg_dir(k):
    return os.path.join(XROOT, f'leg_{k}')


def _write_liq_diag(liq):
    """落盘流动性门诊断(本版特色): 逐日通过掩码的品种数 + 逐年通过率。

    Args: liq(日频 bool DataFrame, index=交易日, columns=ALL_POOL)
    Returns: 无(写 ts_xsec/liquidity_diag.csv)
    算法: 逐日 n_pass=行和; 逐年 各品种通过率(bar mean)+ 日均通过数; 只保留 2015+
    边界: liq 为空 → 不写文件
    """
    if liq is None or len(liq) == 0:
        return
    L = liq[liq.index >= pd.Timestamp(BACKTEST_START)]
    if not len(L):
        return
    out = pd.DataFrame({'n_pass': L.sum(axis=1).astype(int)}, index=L.index)
    yr_frac = L.groupby(L.index.year).mean().round(4)
    yr_frac.index.name = 'year'
    yr_frac.to_csv(os.path.join(XROOT, 'liquidity_by_year.csv'))
    out.index.name = 'date'
    out.to_csv(os.path.join(XROOT, 'liquidity_diag.csv'))
    print(f'[liq] 诊断已写 | 2015+ 日均通过品种 {float(L.sum(axis=1).mean()):.1f}/'
          f'{L.shape[1]}', flush=True)


def _run_one_leg(k, contract, p1m, exec_mode='mkt', main_only=False, free_heavy=False):
    """跑**单腿** k 的完整前推OOS流程(契约层由调用方提供并复用)。

    Args:
        k(腿序号 0..9), contract(契约层 dict, 含 con1m/main_map/...), p1m(1min 指数面板),
        exec_mode('mkt'|'passive'), main_only(bool, 消融),
        free_heavy(True=构建完该腿数据后释放契约层重对象 con1m/p1m, 供 10 腿并行降低峰值内存)
    Returns:
        (done:bool, diag:dict|None, info:dict|None)
        done=False 表示该腿 meta.json 已存在被跳过; diag 仅 k==0 时非 None
    算法: 与顺序版逐腿循环体完全一致 —— load_data_aw(相位 +3k) → 保证金率重采样 →
          流动性门(该腿 2h 网格) → 纯时序特征 → Entry 标签 → 前推 2/1/1 训练(逐品种独立入场)
          → β 系数比 → 事件驱动模拟 → finalize 落盘(附审计/改动 provenance)
    边界: meta.json 存在 → 跳过; free_heavy 只在单腿进程使用(顺序版必须保留 con1m 供后续腿)
    说明: 释放时机在"该腿数据构建完成之后、训练/模拟之前" —— 之后阶段不再使用 con1m/p1m,
          故不改变任何数值。
    """
    out = _leg_dir(k)
    if os.path.exists(os.path.join(out, 'meta.json')):
        print(f'[leg {k}] 已完成, 跳过', flush=True)
        return False, None, None
    tl = time.time()
    data = load_data_aw(k * PHASE_STEP, contract=contract, p1m=p1m)
    data['mr'] = _reindex_mr(data)
    if free_heavy:
        # ★10 腿并行: 释放契约层重对象(con1m≈5.3GB / p1m≈2.9GB), 训练/模拟阶段不再需要
        data.pop('con1m', None)
        contract.pop('con1m', None)
        contract.pop('p1m', None)
        p1m = None
        import gc
        gc.collect()
    liq2h = build_liq_2h(contract.get('liq'), data['b2h']['close'].index)
    feats = build_features_aw(data)
    labels = T.build_entry_labels(data, feats)
    print(f'[leg {k}] 前推 2/1/1 rolling {T.WF_YEARS[0]}~{T.WF_YEARS[-1]} ...', flush=True)
    eok, dbad, info, diag, prob30_by = run_folds_aw(data, feats, labels, liq2h=liq2h)
    sig = prepare_signal(data, feats, eok, dbad, prob30_by)
    w1 = compute_beta_ratio(data)
    led = simulate_leg(data, sig, feats, dbad, beta_w1=w1,
                       exec_mode=exec_mode, main_only=main_only)
    led.finalize(out, f'纯时序全品种·leg{k}(独立+{k*PHASE_STEP}min, {exec_mode})',
                 extra_meta={'offset_min': k * PHASE_STEP, 'exec_mode': exec_mode,
                             'main_only': main_only, 'pool': POOL, 'pos_cap': POS_CAP,
                             'lev_per_pos': LEV_PER_POS, 'xfeatures': XFEATS,
                             'no_cross_section': True,
                             'grid': 'per-variety sessions (incl. night/early-morning)',
                             'entry_rule': 'per-variety prob>=thr & dir valid & liquid; '
                                           'slots filled by prob desc',
                             'liq_fund_min': D.LIQ_FUND_MIN,
                             'liq_fund_days': D.LIQ_FUND_DAYS,
                             'liq_drop': int(diag.get('liq_drop', 0)),
                             'scheme': 'per-leg shifted grid (independent features/labels/models)',
                             'wf_info': {str(a): b for a, b in info.items()},
                             'window': [BACKTEST_START, str(END)],
                             # ★审计修复 provenance(供结果可追溯)
                             'entry_bag': ENTRY_BAG, 'sizing': SIZING,
                             'session_filter': D.SESSION_FILTER,
                             'rev2_mode': REV2_MODE, 'ep_mode': EP_MODE,
                             'label_purge': LABEL_PURGE, 'compound': COMPOUND})
    print(f'[leg {k}] 完成 ({time.time()-tl:.0f}s)', flush=True)
    return True, ({'info': info, 'diag': diag} if k == 0 else None), info


def run_legs(exec_mode='mkt', main_only=False):
    """顺序全流程: 逐腿独立错位网格 + 错位执行 + Y02流动性门 + 输出。

    Args: exec_mode('mkt'=市价成交[定稿默认, 执行层已关闭] | 'passive'=被动挂单+末段强制对齐),
          main_only(bool, 消融)
    Returns: None
    算法: 合约层构建一次(相位无关, 含流动性掩码); 逐腿调 _run_one_leg(相位 3k, 复用契约层);
          另落盘流动性门诊断(ts_xsec/liquidity_diag.csv + liquidity_by_year.csv)
    边界: 各腿 meta.json 存在则跳过(断点续跑); 诊断仅存 leg0(供可视化)
    注: 10 腿并行请用 `--leg k`(单进程单腿) 配套 `_run_legs_parallel.py`, 峰值内存可控。
    """
    t0 = time.time()
    contract = load_contract_layer()
    p1m = contract['p1m']
    import pickle
    _write_liq_diag(contract.get('liq'))
    diag_all = {}
    for k in range(N_LEGS):
        done, dg, _info = _run_one_leg(k, contract, p1m, exec_mode, main_only)
        if done and k == 0 and dg is not None:
            diag_all = dg
    if diag_all:
        with open(os.path.join(XROOT, 'diag.pkl'), 'wb') as f:
            pickle.dump(diag_all, f, protocol=4)
    if not main_only and exec_mode == 'passive':
        # β 权重仅作展示参考(leg0 的网格)
        d0 = load_data_aw(0, contract=contract, p1m=p1m)
        compute_beta_ratio(d0).to_csv(os.path.join(XROOT, 'beta_w1.csv'))
    print(f'[AW] 10腿完成 累计{time.time()-t0:.0f}s', flush=True)


def run_ablation(data=None):
    """消融对照(相位0腿, 独立网格): 量化"被关闭的执行层"与"主力/次主力双合约"的贡献。

    变体: abl_passive(被动挂单执行, 保留β双合约) / abl_main(市价执行, 仅主力);
    基准为 leg0(定稿默认: 市价执行 + β双合约)。流动性门与定稿一致(不消融该项)。
    """
    os.makedirs(ABL_ROOT, exist_ok=True)
    variants = [('abl_passive', 'passive', False), ('abl_main', 'mkt', True)]
    todo = [v for v in variants
            if not os.path.exists(os.path.join(ABL_ROOT, v[0], 'meta.json'))]
    if not todo:
        print('[ablation] 已完成, 跳过', flush=True)
        return
    contract = load_contract_layer()
    data = load_data_aw(0, contract=contract, p1m=contract['p1m'])
    liq2h = build_liq_2h(contract.get('liq'), data['b2h']['close'].index)
    feats = build_features_aw(data)
    labels = T.build_entry_labels(data, feats)
    eok, dbad, _info, _, prob30_by = run_folds_aw(data, feats, labels, liq2h=liq2h)
    sig = prepare_signal(data, feats, eok, dbad, prob30_by)
    w1 = compute_beta_ratio(data)
    for name, mode, main_only in todo:
        led = simulate_leg(data, sig, feats, dbad, beta_w1=w1,
                           exec_mode=mode, main_only=main_only)
        led.finalize(os.path.join(ABL_ROOT, name),
                     f'消融·leg0({mode}{"+仅主力" if main_only else "+β双合约"})',
                     extra_meta={'exec_mode': mode, 'main_only': main_only})


def run_portfolio():
    """10腿等权聚合为组合。"""
    legs = [(f'leg{k}', _leg_dir(k), CAPITAL) for k in range(N_LEGS)]
    aggregate(legs, PORT_ROOT,
              '树模型趋势策略·纯时序全品种版(77池, 按品种覆盖网格含夜盘, 10腿独立错位, 持仓上限4)')


def main():
    """CLI: 默认全流程; --legs-only/--portfolio-only/--viz-only/--ablation/--leg k。"""
    ap = argparse.ArgumentParser(
        description='树模型趋势策略·纯时序全品种版(77池, 去截面特征, 按品种覆盖网格含夜盘/凌晨盘)')
    ap.add_argument('--legs-only', action='store_true')
    ap.add_argument('--portfolio-only', action='store_true')
    ap.add_argument('--viz-only', action='store_true')
    ap.add_argument('--ablation', action='store_true')
    ap.add_argument('--exec-mode', default='mkt', choices=['mkt', 'passive'],
                    help='成交方式: mkt=市价(定稿默认) / passive=被动挂单+末段对齐')
    ap.add_argument('--leg', type=int, default=None,
                    help='只跑单腿 k(0..9) 的进程模式(供 10 腿并行驱动 _run_legs_parallel.py); '
                         '建完该腿数据后释放 con1m/p1m 以压低峰值内存')
    a = ap.parse_args()
    if a.ablation:
        run_ablation()
        return
    if a.leg is not None:
        # ★单腿进程模式: 每进程独立加载契约层 → 建该腿数据 → 释放重对象 → 训练/模拟/落盘
        t0 = time.time()
        contract = load_contract_layer()
        if a.leg == 0:
            _write_liq_diag(contract.get('liq'))     # 仅 leg0 写流动性诊断(避免并行写冲突)
        _run_one_leg(a.leg, contract, contract.get('p1m'), a.exec_mode,
                     main_only=False, free_heavy=FREE_HEAVY)
        print(f'[leg {a.leg}] 单腿进程完成 ({time.time()-t0:.0f}s)', flush=True)
        return
    if not a.portfolio_only and not a.viz_only:
        run_legs(exec_mode=a.exec_mode)
    if not a.legs_only and not a.viz_only:
        run_portfolio()
    if not a.legs_only and not a.portfolio_only:
        import viz_ts
        viz_ts.render_all()
    print(f'\n[TS] 全部完成 → {XROOT}', flush=True)


if __name__ == '__main__':
    main()