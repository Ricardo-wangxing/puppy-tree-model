# -*- coding: utf-8 -*-
"""统一指标模块（唯一指标实现，全部实验禁止自带公式）

口径声明（M0审计F2修复后）:
  - 收益率: 加法口径 r[t] = (eq[t]-eq[t-1])/capital, t>=1, 无前导零
  - 累计: cum = eq[-1]/capital - 1 (首日PnL计入, 与定稿summary.txt一致;
    定稿绘图标题的(equity_net[-1]-equity_net[0])/cap口径差≤0.06pp, 已废弃)
  - 回撤: 主口径=加法 dd_add = min(eq - cummax(eq))/capital (v3惯例, 相对初始资金);
          参考口径=乘法 dd_mult = min(eq/cummax(eq) - 1) (峰谷比例)
  - 年化因子: 250 (定稿惯例)
  - 胜率: 交易口径=EXIT_ACTIONS真实出场腿的毛pnl(未扣佣金滑点, 与历史数字一致);
          日胜率=剔除Δeq==0日
  - 水下天数: 最长连续 eq < cummax(eq) 的交易日数
"""
import numpy as np
import pandas as pd

from config import EXIT_ACTIONS, ANNUAL_FACTOR


def _to_series(eq):
    """Args: eq(pd.Series带DatetimeIndex或array-like); Returns: pd.Series;
    算法: array-like→无索引Series; 边界: None/空→空Series"""
    if isinstance(eq, pd.Series):
        return eq
    return pd.Series(np.asarray(eq, dtype=float))


def compute_metrics(eq, capital, trades_df=None):
    """全套指标计算（加法口径主口径）。

    Args:
        eq: 逐日净权益序列(pd.Series带日期索引或array-like, 升序)
        capital: 初始资金(正数)
        trades_df: 可选交易明细, 需含列 action/pnl (pnl为毛口径, open腿为NaN)

    Returns:
        dict: {cum, annual_return, vol, sharpe, max_dd, max_dd_mult, calmar,
               underwater_days, day_win_rate, n_days, win_rate, profit_loss_ratio,
               n_closed_trades}

    算法:
        1. r[t] = (eq[t]-eq[t-1])/capital (t>=1, 无前导零)
        2. cum = eq[-1]/capital - 1; annual = mean(r)*250; vol = std(r,ddof=1)*sqrt(250)
        3. sharpe = annual/vol; calmar = annual/|max_dd|
        4. dd_add = min(eq - cummax(eq))/capital; dd_mult = min(eq/cummax(eq)-1)
        5. 水下 = 最长连续 eq<cummax(eq); 日胜率 = mean(Δeq>0 | Δeq≠0)
        6. 交易口径(若给trades): EXIT_ACTIONS且pnl非NaN的腿 → win_rate/plr

    边界:
        - len(eq)<2 → 数值字段全NaN, n_days=len(eq)
        - vol==0 → sharpe/calmar=NaN
        - max_dd==0 → calmar=NaN
        - trades无有效出场腿 → win_rate/plr/n_closed=NaN/0
        - capital<=0 → raise ValueError
    """
    if capital <= 0:
        raise ValueError('capital必须为正')
    s = _to_series(eq)
    n = len(s)
    out = {'n_days': n}
    keys_num = ['cum', 'annual_return', 'vol', 'sharpe', 'max_dd', 'max_dd_mult',
                'calmar', 'underwater_days', 'day_win_rate']
    if n < 2:
        out.update({k: np.nan for k in keys_num})
        out.update(_trade_metrics(trades_df))
        return out
    v = s.values
    r = np.diff(v) / capital                       # 无前导零(M0-F2修复)
    cum = float(v[-1] / capital - 1)
    ann = float(np.mean(r) * ANNUAL_FACTOR)
    vol = float(np.std(r, ddof=1) * np.sqrt(ANNUAL_FACTOR))
    sharpe = float(ann / vol) if vol > 0 else np.nan
    peak = np.maximum.accumulate(v)
    dd_add = float(np.min(v - peak) / capital)     # 加法口径(主)
    dd_mult = float(np.min(v / peak - 1))          # 乘法口径(参考)
    calmar = float(ann / abs(dd_add)) if dd_add != 0 else np.nan
    uw = v < peak
    cur = mx = 0
    for u in uw:
        cur = cur + 1 if u else 0
        mx = max(mx, cur)
    nz = r[r != 0]
    day_win = float((nz > 0).mean()) if len(nz) else np.nan
    out.update({'cum': cum, 'annual_return': ann, 'vol': vol, 'sharpe': sharpe,
                'max_dd': dd_add, 'max_dd_mult': dd_mult, 'calmar': calmar,
                'underwater_days': int(mx), 'day_win_rate': day_win})
    out.update(_trade_metrics(trades_df))
    return out


def _trade_metrics(trades_df):
    """交易口径子指标。

    Args: trades_df(DataFrame含action/pnl, 或None)
    Returns: {win_rate, profit_loss_ratio, n_closed_trades}
    算法: 过滤action∈EXIT_ACTIONS且pnl非NaN → 胜率=mean(pnl>0);
          盈亏比=mean(盈利腿pnl)/|mean(亏损腿pnl)|
    边界: 空表/无有效腿 → NaN; 无亏损腿或均值0 → plr=NaN
    """
    empty = {'win_rate': np.nan, 'profit_loss_ratio': np.nan, 'n_closed_trades': 0}
    if trades_df is None or len(trades_df) == 0:
        return empty
    df = trades_df
    if 'action' not in df.columns or 'pnl' not in df.columns:
        return empty
    closed = df[df['action'].isin(EXIT_ACTIONS)]
    closed = closed[closed['pnl'].notna()]
    if len(closed) == 0:
        return empty
    pnl = pd.to_numeric(closed['pnl'], errors='coerce').dropna()
    gains, losses = pnl[pnl > 0], pnl[pnl < 0]
    plr = float(gains.mean() / abs(losses.mean())) if len(gains) and len(losses) \
        and losses.mean() != 0 else np.nan
    return {'win_rate': float((pnl > 0).mean()),
            'profit_loss_ratio': plr, 'n_closed_trades': int(len(pnl))}


def yearly_returns(eq, capital):
    """逐年收益（加法口径: 当年权益增量/初始资金, 首年含首日PnL）。

    Args: eq(逐日净权益pd.Series带日期索引或array-like, 升序); capital(初始资金)
    Returns: pd.Series(index=年份int, values=当年收益率)
    算法: 日期归一日化→resample('YE').last()取年末权益→(当年末-上年末)/capital,
          首年=(当年末-capital)/capital
    边界: 空序列→空Series; 逐年求和≡累计收益(eq[-1]/capital-1), 与策略图
          单利口径(r_cum.resample('YE').sum())数学等价(望远镜求和)
    """
    s = _to_series(eq)
    if len(s) < 1:
        return pd.Series(dtype=float)
    if not isinstance(s.index, pd.DatetimeIndex):
        raise ValueError('yearly_returns需要带DatetimeIndex的eq')
    daily = s.copy()
    daily.index = pd.DatetimeIndex(daily.index).normalize()
    daily = daily[~daily.index.duplicated(keep='last')].sort_index()
    yr = daily.resample('YE').last()
    prev = capital
    out = {}
    for ts, e in yr.items():
        out[ts.year] = (e - prev) / capital
        prev = e
    return pd.Series(out)


def oos_metrics(eq, capital, split_date, trades_df=None):
    """OOS子窗指标（split_date起, 收益按capital归一——加法口径下与全窗一致）。

    Args: eq(逐日净权益); capital; split_date(str/pd.Timestamp, 含当日);
          trades_df(可选, 需已按日期过滤或含date列)
    Returns: dict(同compute_metrics, cum为子窗区间累计)
    算法: eq切片>=split_date → compute_metrics(注意cum=(eq_sub[-1]-eq_sub[0])/cap
          为区间累计而非绝对累计; sharpe/dd与全窗同口径)
    边界: 子窗<2日→NaN; split_date越界→空切片→NaN
    """
    s = _to_series(eq)
    if isinstance(s.index, pd.DatetimeIndex):
        sub = s[s.index >= pd.Timestamp(split_date)]
    else:
        sub = s
    if trades_df is not None and 'date' in getattr(trades_df, 'columns', []):
        tdf = trades_df[pd.to_datetime(trades_df['date']) >= pd.Timestamp(split_date)]
    else:
        tdf = trades_df
    m = compute_metrics(sub, capital, tdf)
    if len(sub) >= 2:
        m['cum'] = float((sub.values[-1] - sub.values[0]) / capital)  # 区间累计
    return m


def metrics_summary_line(name, m):
    """单行指标文本（表格/日志用）。

    Args: name(str配置名); m(dict来自compute_metrics)
    Returns: str
    算法: 格式化核心七指标+交易口径
    边界: NaN字段以'--'显示
    """
    def _f(x, fmt='{:.4f}'):
        return fmt.format(x) if x is not None and np.isfinite(x) else '--'
    wr = _f(m.get('win_rate'), '{:.4f}')
    plr = _f(m.get('profit_loss_ratio'), '{:.2f}')
    return (f'{name:<26}累计{_f(m.get("cum"), "{:+.2%}")[:9]:>9} '
            f'年化{_f(m.get("annual_return"), "{:+.2%}")[:8]:>8} '
            f'夏普{_f(m.get("sharpe"), "{:.3f}"):>7} '
            f'回撤{_f(m.get("max_dd"), "{:.2%}"):>7} '
            f'卡玛{_f(m.get("calmar"), "{:.2f}"):>6} '
            f'水下{int(m["underwater_days"]):>4}天 '
            f'胜率{wr:>7} 盈亏比{plr:>5} '
            f'({int(m.get("n_closed_trades", 0))}笔)')
