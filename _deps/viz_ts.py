# -*- coding: utf-8 -*-
"""树模型趋势策略 · 纯时序全品种版 · 可视化(与夜盘版 viz_aw.py 同布局)。

相对 puppy_core.plot_performance 的改动(与夜盘/日盘/全品种版一致):
  - 子图"Position Weights Over Time": 仅显示池内品种 + 横轴按年刻度
  - 依据项 7: 用两张对本策略真正有意义的特色图替换原 regime attribution / market sync:
      ① Entry 特征重要性时序(逐年, 来源 diag.pkl)
      ② 选种命中率热图(年×品种; 命中=该笔真实平仓 PnL>0)
  - 另出 diagnostics.png: β 主力权重时序 / Top2 轮换与持仓广度 / Entry 特征重要性条形

纯时序版差异: 输出目录=ts_xsec; 数据模块=ts_data; 权重图过滤池=ALL_POOL(77);
  持仓上限参考线 = 4(须与 trend_ts_all.POS_CAP 一致); 板块归因补齐"其他品种"桶;
  Entry 特征重要性图自动按实际特征数(XFEATS=7)展示(不再含 7 个截面因子)。

依赖: puppy_core 的 _leg_data/_underwater_spans/_rolling_* 等复用函数(只读)。
"""
import os
import sys

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
# ★初稿就近复制版: ts_data / puppy_core 已就近复制 → 仅指向本目录
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import ts_data as D                                                      # noqa: E402
import puppy_core as P                                                    # noqa: E402
import matplotlib                                                         # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                           # noqa: E402
import matplotlib.ticker as mtick                                         # noqa: E402
import seaborn as sns                                                     # noqa: E402
from matplotlib.lines import Line2D                                     # noqa: E402

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False


def _inset_cbar(ax, mappable, w=0.028):
    """把热图色条放到 axes **外部右侧**(不遮挡内容, 且不压缩热图宽度 → 时间横轴与上方对齐)。

    Args: ax(热图 axes), mappable(sns.heatmap 后的 ax.collections[0]), w(色条宽度, axes 分数)
    Returns: 无
    说明: 色条高度 = 子图高度(与子图等高); 位置在 axes 右外侧(x=1.02 起)。
    边界: mappable 缺失/异常 → 静默跳过(不影响主图)
    """
    try:
        cax = ax.inset_axes([1.02, 0.0, w, 1.0])
        cb = ax.figure.colorbar(mappable, cax=cax)
        cb.ax.tick_params(labelsize=6)
        cb.outline.set_linewidth(0.3)
    except Exception:                                                     # noqa: BLE001
        pass

# 与 trend_ts_all 同源的对照开关: 环境变量 TS_POS_CAP(定稿=4)决定输出根目录与参考线
# TS_XROOT: 覆盖输出根目录(与 trend_ts_all 一致, 用于换月守卫版/审计版独立出图)
POS_CAP = int(os.environ.get('TS_POS_CAP', '4'))
_ROOT = os.path.dirname(_HERE)        # ★初稿: 输出根目录 = 初稿/(_deps 上一级)
XROOT = os.environ.get('TS_XROOT') or os.path.join(
    _ROOT, 'ts_xsec' if POS_CAP == 4 else f'ts_xsec_pc{POS_CAP}')
PORT_ROOT = os.path.join(XROOT, 'portfolio')


def _sector_groups_all():
    """板块分组(框架 sector_groups + 补齐"其他品种"桶)。

    Args: 无
    Returns: dict{板块名: [品种...]}
    算法: 复制 P.C.sector_groups → 计算已归属品种集 → 把 ALL_POOL 中未归属者放进
          '其他品种' 桶(全品种池含 sp/ss/bc/ao/lc/si/ps/ec/lg/ap/cj/jd/lh 等未入板块者)
    边界: 无未归属品种 → 不新增桶
    注: 框架 sector_groups 内本身存在重叠成员(如同一品种属多个产业链), 故板块曲线
        之和与总 PnL 不严格相等(与夜盘/日盘版同口径, 属暴露归因图, 非恒等式)。
    """
    g = {k: list(v) for k, v in P.C.sector_groups.items()}
    covered = {v for vs in g.values() for v in vs}
    left = [v for v in D.ALL_POOL if v not in covered]
    if left:
        g['其他品种'] = left
    return g


def _year_ticks(idx):
    """日频索引 → (年刻度位置, 年标签)。Args: idx(DatetimeIndex); 边界: 空→([],[])"""
    idx = pd.DatetimeIndex(idx)
    if len(idx) == 0:
        return [], []
    yr = idx.year.values
    pos = [0] + list(np.where(yr[1:] != yr[:-1])[0] + 1)
    labs = [str(yr[p]) for p in pos]
    return pos, labs


def _closed_trades(tr):
    """提取真实平仓腿(EXIT_ACTS 且有pnl)。Args: tr; Returns: DataFrame; 边界: 空→空表"""
    if tr is None or not len(tr):
        return pd.DataFrame(columns=['year', 'variety', 'pnl'])
    t = tr[tr['action'].isin(P.EXIT_ACTS) & tr['pnl'].notna()].copy()
    t['year'] = pd.DatetimeIndex(t['date']).year
    return t


def plot_performance_aw(data_dir, cap, title, save_path, diag=None):
    """16子图绩效总览(特色版): 权重图仅池内+年刻度; 替换 regime/sync 两图。

    Args: data_dir(腿/组合结果目录), cap(资金), title, save_path, diag(diag.pkl 内容)
    Returns: 无
    算法: 逐子图口径同 puppy_core.plot_performance; 子图7 仅池内+年刻度;
          子图13=Entry特征重要性时序(逐年); 子图14=选种命中率热图(年×品种)
    边界: W/tr/imp 缺失→对应子图占位
    """
    d = P._leg_data(data_dir)
    eq = d['eq']
    r_cum = eq.diff() / cap
    if len(r_cum):
        r_cum.iloc[0] = (eq.iloc[0] - cap) / cap
    net_worth = eq / cap
    cum_net = net_worth - 1.0
    cum_gross = d['eqg'] / cap - 1.0
    peak = net_worth.cummax()
    drawdown = net_worth - peak
    uw_spans, longest = P._underwater_spans(net_worth)
    r_add = (eq.diff() / cap).dropna()
    net_sharpe = float(r_add.mean() * 250 / (r_add.std() * np.sqrt(250))) \
        if (len(r_add) and r_add.std() > 0) else np.nan
    rg_add = (d['eqg'].diff() / cap).dropna()
    gross_sharpe = float(rg_add.mean() * 250 / (rg_add.std() * np.sqrt(250))) \
        if (len(rg_add) and rg_add.std() > 0) else np.nan
    cum_return = float(cum_net.iloc[-1]) if len(cum_net) else np.nan
    annual_return = float((eq.diff() / cap).dropna().mean() * 250) if len(eq) else np.nan
    max_dd = float(drawdown.min()) if len(drawdown) else np.nan
    calmar = annual_return / abs(max_dd) if max_dd < 0 else np.nan
    tr = d['tr']
    ex_t = _closed_trades(tr)
    n_closed = len(ex_t)
    win_rate = float((ex_t['pnl'] > 0).mean()) if n_closed else np.nan
    avg_w = float(ex_t.loc[ex_t['pnl'] > 0, 'pnl'].mean()) if n_closed else np.nan
    avg_l = float(abs(ex_t.loc[ex_t['pnl'] <= 0, 'pnl'].mean())) if n_closed else np.nan
    pl_ratio = avg_w / avg_l if (avg_l and np.isfinite(avg_l)) else np.nan
    nz = r_cum[r_cum != 0]
    day_win_rate = float((nz > 0).mean()) if len(nz) else np.nan
    avg_lev = float(d['lev'].mean()) if d['lev'] is not None else np.nan

    fig, axes = plt.subplots(4, 4, figsize=(34.6, 20.8))
    axes = axes.flatten()
    fig.suptitle(
        f"{title} | 累计净收益 {cum_return:.2%} | 年化 {annual_return:.2%} | "
        f"夏普 {net_sharpe:.2f} | 最大回撤 {max_dd:.2%} | Calmar {calmar:.2f} | "
        f"交易胜率 {win_rate:.2%}({n_closed}笔) | 日胜率 {day_win_rate:.2%} | "
        f"盈亏比 {pl_ratio:.2f} | 平均杠杆 {avg_lev:.2f}", fontsize=14)

    ax = axes[0]
    ax.plot(cum_net.index, cum_net.values, color='blue',
            label=f'Net (Final: {cum_net.iloc[-1]:.2f}, Sharpe: {net_sharpe:.2f})')
    ax.plot(cum_gross.index, cum_gross.values, color='green', alpha=0.7,
            label=f'Gross (Final: {cum_gross.iloc[-1]:.2f}, Sharpe: {gross_sharpe:.2f})')
    ax.plot(peak.index, peak.values - 1.0, color='gray', linewidth=0.7, linestyle='--',
            alpha=0.8, label='Running Peak')
    ax.fill_between(cum_net.index, cum_net.values, peak.values - 1.0,
                    where=net_worth.values < peak.values, color='red', alpha=0.12,
                    label=f'水下区间({len(uw_spans)}段)')
    if longest is not None:
        s0, s1 = longest
        ax.axvspan(s0, s1, color='orange', alpha=0.30)
        ax.annotate(f'最长水下期 {(s1 - s0).days}天\n{s0.date()} → {s1.date()}',
                    xy=(s0 + (s1 - s0) / 2, float(cum_net.loc[s0:s1].min())),
                    xytext=(0, 42), textcoords='offset points', ha='center', fontsize=9,
                    color='darkred', arrowprops=dict(arrowstyle='->', color='darkred'))
    ax.set_title('Cumulative Return（含水下期标注）')
    ax.legend(fontsize='small')
    ax.grid(True)

    ax = axes[1]
    ax.fill_between(drawdown.index, 0, drawdown.values * 100, color='red', alpha=0.3)
    if longest is not None:
        s0, s1 = longest
        ax.axvspan(s0, s1, color='orange', alpha=0.35,
                   label=f'最长水下期 {(s1 - s0).days}天')
        ax.legend(fontsize='small')
    ax.set_title('Drawdown (%)（水下期高亮）')
    ax.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax.grid(True)

    # ---- 子图2: 持仓品种数 & 杠杆(替换原"Leverage Ratio") ----
    ax = axes[2]
    ax.plot(d['pos'].index, d['pos'].values, color='skyblue', label='持仓品种数')
    ax.set_ylabel('Position Count', color='skyblue')
    if d['lev'] is not None:
        ax2 = ax.twinx()
        ax2.plot(d['lev'].index, d['lev'].values, color='purple', alpha=0.7)
        ax2.set_ylabel('Leverage (Notional/Capital)', color='purple')
    ax.axhline(POS_CAP, color='red', linestyle=':', linewidth=1)
    ax.set_title('Position Count & Leverage')
    ax.grid(True)

    # ---- 子图3: 日内(30min)占用保证金率(占本金 & 占权益) ----
    ax = axes[3]
    _itp = os.path.join(data_dir, 'intraday.csv')
    if os.path.exists(_itp):
        _it = pd.read_csv(_itp, parse_dates=['ts'])
        _mgv = _it['margin'].values
        _eqv = _it['equity'].values
        _rc = (_mgv / cap * 100.0) if cap > 0 else np.full(len(_mgv), np.nan)
        _re = np.where(_eqv > 0, _mgv / _eqv * 100.0, np.nan)
        _q = np.nanpercentile(_rc, [1, 5, 50, 95, 99])
        ax.plot(_it['ts'].values, _rc, color='crimson', lw=0.6,
                label=(f'占本金 均值{np.nanmean(_rc):.1f}% 中位{_q[2]:.1f}% '
                       f'峰值{np.nanmax(_rc):.1f}%\n'
                       f'      5%~95%: {_q[1]:.1f}%~{_q[3]:.1f}% | '
                       f'1%~99%: {_q[0]:.1f}%~{_q[4]:.1f}%'))
        ax.plot(_it['ts'].values, _re, color='gray', lw=0.5, alpha=0.75, ls='--',
                label=f'占权益 (峰值 {np.nanmax(_re):.1f}%)')
        ax.axhline(50, color='orange', ls='--', lw=1, label='50%')
        ax.axhline(80, color='red', ls='--', lw=1, label='80%')
        ax.axhline(100, color='darkred', ls='-', lw=1, label='100%(爆仓线)')
        ax.set_title('Intraday Margin Ratio（30min, 占用保证金/本金 & /权益, 交易所最低口径）')
        ax.set_ylabel('Margin Ratio (%)')
        ax.yaxis.set_major_formatter(mtick.PercentFormatter())
        ax.legend(loc='upper left', fontsize=6.5)
        ax.grid(True)
    else:
        ax.text(0.5, 0.5, 'No intraday margin data', ha='center', va='center')
        ax.set_title('Intraday Margin Ratio')

    ax = axes[4]
    window = 250
    rs = r_add.rolling(window, min_periods=min(60, window)).apply(
        lambda x: (np.mean(x) * 250) / (np.std(x) * np.sqrt(250)) if np.std(x) != 0 else np.nan,
        raw=True)
    ax.plot(rs.index, rs.values, color='orange')
    ax.axhline(net_sharpe, color='red', linestyle='--', linewidth=1)
    ax.set_title(f'Rolling {window}-Day Sharpe Ratio (Annualized)')
    ax.grid(True)

    ax = axes[5]
    wr60 = P._rolling_win_rate_active(r_cum, 60)
    wr250 = P._rolling_win_rate_active(r_cum, 250)
    ax.plot(wr60.index, wr60.values, label='日胜率60日(剔空仓)', color='steelblue')
    ax.plot(wr250.index, wr250.values, label='日胜率250日(剔空仓)', color='darkorange')
    if n_closed:
        wtr = ex_t.sort_values('date')['pnl'].rolling(250, min_periods=60).apply(
            lambda x: float(np.mean(np.asarray(x) > 0)), raw=True)
        ax.plot(ex_t.sort_values('date')['date'].values, wtr.values,
                label='交易胜率(滚动250笔)', color='seagreen', linestyle='--', linewidth=1.2)
    ax.axhline(0.5, color='gray', linestyle='--', linewidth=1)
    ax.set_title('Rolling Win Rate（日收益剔除空仓日 / 交易口径）')
    ax.legend(fontsize='small')
    ax.grid(True)

    ax = axes[6]
    plr = P._rolling_pl_ratio(r_cum, 250)
    ax.plot(plr.index, plr.values, color='teal')
    ax.axhline(1.0, color='gray', linestyle='--', linewidth=1)
    ax.set_title('Rolling Profit/Loss Ratio (250日)')
    ax.grid(True)

    ax = axes[7]
    monthly_ret = r_cum.resample('ME').sum()
    if len(monthly_ret):
        mdf = monthly_ret.to_frame('return')
        mdf['year'] = mdf.index.year
        mdf['month'] = mdf.index.month
        pivot = mdf.pivot_table(values='return', index='month', columns='year', aggfunc='first')
        sns.heatmap(pivot, annot=True, fmt='.2%', cmap='RdYlGn', center=0, ax=ax,
                    annot_kws={'fontsize': 7}, cbar=False)
        _inset_cbar(ax, ax.collections[0])
        ax.set_title('Monthly Returns Heatmap (加法口径, 占初始资金)')
    else:
        ax.text(0.5, 0.5, 'No monthly data', ha='center', va='center')

    # ---- 子图7: 权重热图(仅池内 + 年刻度) ----
    ax = axes[8]
    if d['W'] is not None and d['W'].shape[1] > 0 and d['vp'] is not None:
        cols = sorted([c for c in d['W'].columns if c in D.ALL_POOL],
                      key=lambda s: (0 if str(s)[:1].islower() else 1, str(s).lower()))
        ws = d['W'][cols].T
        sns.heatmap(ws, xticklabels=False, yticklabels=True, cmap='coolwarm', center=0,
                    ax=ax, cbar=False)
        _inset_cbar(ax, ax.collections[0])
        pos, labs = _year_ticks(d['W'].index)
        ax.set_xticks(pos)
        ax.set_xticklabels(labs, rotation=0, fontsize=8)
        ax.set_title(f'Position Weights Over Time（池内{len(cols)}品种, 按 a-z-A-Z 排序）')
        ax.set_xlabel('Year')
        ax.tick_params(axis='y', labelsize=4)
    else:
        ax.text(0.5, 0.5, 'No variety weight data', ha='center', va='center')

    ax = axes[9]
    if d['vp'] is not None and d['vp'].shape[1]:
        items = []
        for sector, vs in _sector_groups_all().items():
            cs = [v for v in vs if v in d['vp'].columns]
            if not cs:
                continue
            items.append((sector, d['vp'][cs].sum(axis=1) / cap))
        items.sort(key=lambda x: x[1].sum(), reverse=True)
        cmap = plt.cm.tab10(np.linspace(0, 1, max(len(items), 1)))
        for (sec, sp), color in zip(items, cmap):
            cu = sp.cumsum()
            shp = (np.mean(sp) * 250) / (np.std(sp) * np.sqrt(250)) if np.std(sp) != 0 else np.nan
            ax.plot(cu.index, cu.values, label=f'{sec} (F {cu.iloc[-1]:.2f}, S {shp:.2f})',
                    color=color, linewidth=1.5)
        ax.set_title('Sector Strategy Net PnL (暴露归因)')
        ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1), fontsize='x-small', frameon=False)
        ax.grid(True)
    else:
        ax.text(0.5, 0.5, 'No sector PnL data', ha='center', va='center')

    ax = axes[10]
    if d['vp'] is not None and d['vp'].shape[1]:
        order = sorted(d['vp'].columns, key=lambda v: d['vp'][v].sum(), reverse=True)
        cmap = plt.cm.tab20
        for i, var in enumerate(order):
            cu = (d['vp'][var] / cap).cumsum()
            ax.plot(cu.index, cu.values, linewidth=1, color=cmap(i % 20),
                    label=f'{var} (F {cu.iloc[-1]:.2f})')
        ax.set_title('All Variety Strategy Net PnL (暴露归因)')
        ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1), fontsize='xx-small', ncol=3,
                  frameon=False)
        ax.grid(True)
    else:
        ax.text(0.5, 0.5, 'No variety PnL data', ha='center', va='center')

    ax = axes[11]
    cat_df = P._action_categories(tr)
    if not cat_df.empty:
        ct = pd.crosstab(cat_df['variety'], cat_df['action_cat'])
        ct = ct.loc[ct.sum(axis=1).sort_values(ascending=False).index]
        ct.index = [f'{v}(n={int(s)})' for v, s in zip(ct.index, ct.sum(axis=1))]
        prop = ct.div(ct.sum(axis=1), axis=0)
        oc = ['开多', '开空', '止损平仓', '无信号平仓', '换仓平仓', '无候选平仓', '止盈平仓', '到期结算']
        prop = prop[[c for c in oc if c in prop.columns]]
        prop.plot.bar(stacked=True, ax=ax, colormap='tab10', width=0.9)
        ax.set_title('Action Distribution per Variety (比例)')
        ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1), fontsize='x-small', ncol=1)
        ax.tick_params(axis='x', labelsize=6, rotation=90)
    else:
        ax.text(0.5, 0.5, 'No trades data', ha='center', va='center')

    ax = axes[12]
    sns.histplot(r_cum.values, bins=80, kde=True, ax=ax, color='steelblue', edgecolor='white')
    ax.axvline(0, color='red', linestyle='--', linewidth=1)
    _rv = r_cum.values[np.isfinite(r_cum.values)]
    if len(_rv):
        from scipy import stats as _st
        _mean = float(np.mean(_rv))
        _var = float(np.var(_rv, ddof=1))
        _std = float(np.std(_rv, ddof=1))
        _sk = float(_st.skew(_rv))
        _ku = float(_st.kurtosis(_rv))
        _mn, _mx = float(np.min(_rv)), float(np.max(_rv))
        _q01, _q99 = np.percentile(_rv, [1, 99])
        _q05, _q95 = np.percentile(_rv, [5, 95])
        _labs = [f'均值 {_mean:.4f}', f'方差 {_var:.6f}  (σ {_std:.4f})',
                 f'偏度 {_sk:.3f}', f'峰度 {_ku:.3f}',
                 f'极小 {_mn:.4f} / 极大 {_mx:.4f}',
                 f'1% {_q01:.4f} / 99% {_q99:.4f}',
                 f'5% {_q05:.4f} / 95% {_q95:.4f}']
        _h = [Line2D([], [], color='none', label=s) for s in _labs]
        ax.legend(handles=_h, loc='upper left', fontsize=6.5,
                  handlelength=0, handletextpad=0.2)
    ax.set_title(f'Daily Return Distribution (σ={r_cum.std():.4f})')
    ax.grid(True)

    # ---- 子图13: Entry 特征重要性时序 ----
    ax = axes[13]
    imp = (diag or {}).get('imp')
    if imp is not None and len(imp):
        ax.stackplot(imp.index.astype(int).astype(str), *[imp[c].values for c in imp.columns],
                     labels=list(imp.columns), alpha=0.9)
        ax.set_title('Entry 特征重要性时序（逐年, 前推OOS模型）')
        ax.set_ylabel('Importance')
        ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1), fontsize='x-small', ncol=1,
                  frameon=False)
        ax.tick_params(axis='x', labelsize=8)
    else:
        ax.text(0.5, 0.5, 'No feature importance diag', ha='center', va='center')
        ax.set_title('Entry Feature Importance (unavailable)')

    # ---- 子图14: 选种命中率热图(年×品种) 替换 market_sync ----
    ax = axes[14]
    if n_closed >= 10:
        t = ex_t.copy()
        t['hit'] = (t['pnl'] > 0).astype(float)
        piv_h = t.pivot_table(index='variety', columns='year', values='hit', aggfunc='mean')
        cnt = t.pivot_table(index='variety', columns='year', values='hit', aggfunc='size')
        piv_h = piv_h.where(cnt >= 3)                     # 样本<3 的格子留白
        piv_h = piv_h.reindex(piv_h.mean(axis=1).sort_values(ascending=False).index)
        sns.heatmap(piv_h, cmap='RdYlGn', center=0.5, vmin=0, vmax=1, ax=ax,
                    cbar=False, annot=False)
        _inset_cbar(ax, ax.collections[0])
        ax.set_title('选种命中率热图（年×品种, 命中=平仓PnL>0, n≥3）')
        ax.set_xlabel('Year')
        ax.tick_params(axis='y', labelsize=7)
    else:
        ax.text(0.5, 0.5, 'No closed trades', ha='center', va='center')

    ax = axes[15]
    yearly = r_cum.resample('YE').sum()
    colors = ['seagreen' if v >= 0 else 'crimson' for v in yearly.values]
    ax.bar(yearly.index.year.astype(str), yearly.values, color=colors)
    ax.set_title('Annual Net Return (加法口径)')
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1.0))
    ax.tick_params(axis='x', labelsize=8, rotation=45)
    ax.grid(axis='y')

    fig.tight_layout(rect=[0, 0, 1, 0.955], h_pad=1.8, w_pad=1.2)
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'[viz-aw] 绩效总览已保存: {save_path}', flush=True)


def plot_diagnostics_aw(save_path, diag=None):
    """策略特色诊断(2×2): β主力权重时序 / Top2轮换与广度 / Entry特征重要性条形 /
    选种命中率(按年)。

    Args: save_path, diag(diag.pkl 内容)
    Returns: 无; 边界: 文件缺失→占位
    """
    fig, axes = plt.subplots(2, 2, figsize=(22, 13))
    fig.suptitle('纯时序全品种版(77池, 按品种覆盖网格含夜盘, 持仓上限4) · 策略特色诊断', fontsize=16)

    ax = axes[0, 0]
    bp = os.path.join(XROOT, 'beta_w1.csv')
    if os.path.exists(bp):
        w1 = pd.read_csv(bp, index_col=0, parse_dates=True)
        mean_w1 = w1.mean(axis=1)
        ax.plot(mean_w1.index, mean_w1.values, color='navy', lw=0.6, alpha=0.5,
                label='池均主力权重')
        ax.plot(mean_w1.index, mean_w1.rolling(250, min_periods=60).mean(),
                color='crimson', lw=1.5, label='250日滚动均值')
        ax.axhline(0.5, color='gray', ls='--', lw=1)
        pos, labs = _year_ticks(mean_w1.index)
        ax.set_xticks([mean_w1.index[p] for p in pos])
        ax.set_xticklabels(labs, rotation=0, fontsize=8)
        ax.set_title('主力/次主力 收益回归 β 系数比 → 主力仓位权重 w1 (clip[0.2,0.8])')
        ax.set_ylabel('w1 (主力占比)')
        ax.legend(fontsize=9)
        ax.grid(True)
    else:
        ax.text(0.5, 0.5, 'No beta_w1.csv', ha='center', va='center')

    ax = axes[0, 1]
    wpath = os.path.join(PORT_ROOT, 'weights.csv')
    if os.path.exists(wpath):
        W = pd.read_csv(wpath, index_col=0, parse_dates=True)
        W.index = pd.DatetimeIndex(W.index).normalize()
        held = (W.abs() > 1e-9)
        breadth = held.sum(axis=1)
        # Top2 轮换: 每5日持仓集合变化数
        sets = held.apply(lambda r: frozenset(W.columns[r.values]), axis=1)
        chg = sets.ne(sets.shift(1)).rolling(60).sum()
        ax.plot(W.index, breadth.rolling(20, min_periods=5).mean(), color='teal',
                label='持仓广度(20日均值)')
        ax.set_ylabel('Held Varieties', color='teal')
        ax2 = ax.twinx()
        ax2.plot(W.index, chg.values, color='darkorange', lw=1,
                 label='60日选种变更次数')
        ax2.set_ylabel('Top-selection changes (60d)', color='darkorange')
        pos, labs = _year_ticks(W.index)
        ax.set_xticks([W.index[p] for p in pos])
        ax.set_xticklabels(labs, rotation=0, fontsize=8)
        ax.set_title('入场资格轮换与持仓广度')
        ax.grid(True)
    else:
        ax.text(0.5, 0.5, 'No weights.csv', ha='center', va='center')

    ax = axes[1, 0]
    imp = (diag or {}).get('imp')
    if imp is not None and len(imp):
        mean_imp = imp.mean(axis=0).sort_values(ascending=True)
        ax.barh(mean_imp.index, mean_imp.values, color='steelblue')
        ax.set_title(f'Entry 特征重要性（{len(imp)}测试年均值）')
        ax.set_xlabel('Importance')
        ax.grid(axis='x', alpha=0.3)
    else:
        ax.text(0.5, 0.5, 'No diag', ha='center', va='center')

    ax = axes[1, 1]
    trp = os.path.join(PORT_ROOT, 'trades.csv')
    if os.path.exists(trp):
        t = pd.read_csv(trp)
        t['date'] = pd.to_datetime(t['date'], format='mixed')
        t = _closed_trades(t)
        if len(t):
            hy = t.groupby('year')['pnl'].apply(lambda s: float((s > 0).mean()))
            cnt = t.groupby('year').size()
            ax.bar(hy.index.astype(str), hy.values,
                   color=['seagreen' if v >= 0.5 else 'crimson' for v in hy.values])
            for i, (y, v) in enumerate(hy.items()):
                ax.text(i, v, f'{v:.0%}\nn={int(cnt[y])}', ha='center', va='bottom', fontsize=8)
            ax.axhline(0.5, color='gray', ls='--', lw=1)
        ax.set_title('年度选种命中率（平仓PnL>0 占比）')
        ax.set_ylabel('Hit Rate')
        ax.grid(axis='y', alpha=0.3)
    else:
        ax.text(0.5, 0.5, 'No trades.csv', ha='center', va='center')

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'[viz-aw] 特色诊断已保存: {save_path}', flush=True)


def plot_legs_compare_aw(save_path, n_legs):
    """10腿错位执行对比(2×2: 归一权益 / 回撤 / 腿间相关 / 各腿年度收益)。"""
    datas, caps = {}, {}
    for k in range(n_legs):
        dd = os.path.join(XROOT, f'leg_{k}')
        if os.path.exists(os.path.join(dd, 'daily_account.csv')):
            datas[f'leg{k}'] = P._leg_data(dd)
            caps[f'leg{k}'] = P.CAPITAL if hasattr(P, 'CAPITAL') else 1_000_000
    if not datas:
        return
    fig, axes = plt.subplots(2, 2, figsize=(22, 13))
    fig.suptitle('纯时序全品种版 10 腿(3min错位执行)对比', fontsize=16)

    ax = axes[0, 0]
    for n, dd in datas.items():
        ax.plot(dd['eq'].index, dd['eq'].values / caps[n], lw=1.0, alpha=0.8, label=n)
    ax.axhline(1, color='k', lw=0.5)
    ax.legend(fontsize=8, ncol=2)
    ax.set_title('各腿归一化权益')
    ax.grid(True)

    ax = axes[0, 1]
    for n, dd in datas.items():
        s = dd['eq'] / caps[n]
        ax.plot(s.index, (s - s.cummax()).values * 100, lw=0.9, label=n)
    ax.legend(fontsize=8, ncol=2)
    ax.set_title('各腿回撤%')
    ax.grid(True)

    ax = axes[1, 0]
    rets = pd.DataFrame({n: dd['eq'].diff() / caps[n] for n, dd in datas.items()})
    corr = rets.corr()
    sns.heatmap(corr, cmap='coolwarm', vmin=0, vmax=1, annot=True, fmt='.3f', ax=ax,
                annot_kws={'fontsize': 7})
    ax.set_title('腿间日收益相关系数')

    ax = axes[1, 1]
    yrs = {}
    for n, dd in datas.items():
        r = dd['eq'].diff() / caps[n]
        if len(r):
            r.iloc[0] = (dd['eq'].iloc[0] - caps[n]) / caps[n]
        y = r.resample('YE').sum()
        y.index = y.index.year
        yrs[n] = y
    all_years = sorted(set().union(*[set(y.index) for y in yrs.values()]))
    w = 0.8 / len(yrs)
    for k, (n, y) in enumerate(yrs.items()):
        ax.bar([i + (k - len(yrs) / 2 + 0.5) * w for i in range(len(all_years))],
               [y.get(v, np.nan) * 100 for v in all_years], width=w, label=n)
    ax.set_xticks(range(len(all_years)))
    ax.set_xticklabels([str(v) for v in all_years], rotation=45, fontsize=8)
    ax.axhline(0, color='k', lw=0.5)
    ax.set_title('各腿逐年收益%')
    ax.grid(axis='y')
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'[viz-aw] 腿对比已保存: {save_path}', flush=True)


def render_all(n_legs=10):
    """渲染全部图表: 每腿绩效/执行 + 组合绩效/执行 + 腿对比 + 特色诊断。"""
    import pickle
    diag = {}
    dj = os.path.join(XROOT, 'diag.pkl')
    if os.path.exists(dj):
        diag = pickle.load(open(dj, 'rb')).get('diag', {})
    for k in range(n_legs):
        dd = os.path.join(XROOT, f'leg_{k}')
        if os.path.exists(os.path.join(dd, 'daily_account.csv')):
            plot_performance_aw(dd, 1_000_000,
                                f'树模型趋势策略·纯时序全品种版(77池) · leg{k}(独立相位+{k*3}min)'
                                f' | 名义本金 100万',
                                os.path.join(dd, 'performance.png'), diag)
            d = P._leg_data(dd)
            P.plot_execution_analysis(d['tr'], 1_000_000, f'leg{k}',
                                      os.path.join(dd, 'execution.png'))
    if os.path.exists(os.path.join(PORT_ROOT, 'daily_account.csv')):
        plot_performance_aw(PORT_ROOT, 1_000_000,
                            '树模型趋势策略·纯时序全品种版(77池) · 组合(10腿等权)'
                            ' | 名义本金 100万/腿(组合归一1倍)',
                            os.path.join(PORT_ROOT, 'performance.png'), diag)
        d = P._leg_data(PORT_ROOT)
        P.plot_execution_analysis(d['tr'], 1_000_000, '组合',
                                  os.path.join(PORT_ROOT, 'execution.png'))
        plot_legs_compare_aw(os.path.join(XROOT, 'legs_compare.png'), n_legs)
        plot_diagnostics_aw(os.path.join(PORT_ROOT, 'diagnostics.png'), diag)


if __name__ == '__main__':
    render_all()