# -*- coding: utf-8 -*-
"""进一步研究20261020 · 实验骨架公共模块（路径 / 并行驱动 / 指标聚合 / 对照）。

原则:
  - **复用** `../trend_ts_bag_atr.py`, 不复制策略逻辑(除需要"换标签/换训练周期"等必须改写的函数)。
  - 每个实验脚本既是"单腿 worker"(`--leg k`: 在本进程 import 策略、设开关/打补丁, 再跑该腿),
    也是"驱动"(`--run-arm`: 用本模块 run_arm 并行起腿进程, 再聚合)。
  - 结果落在 `进一步研究20261020/results/<arm>/leg_k/` 与 `<arm>/portfolio/`。
  - 所有开关随环境变量传递, 便于复现; 严格沿用主策略的因果/切分约定。
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import psutil

LAB = os.path.dirname(os.path.abspath(__file__))            # .../进一步研究20261020/lab
RESEARCH = os.path.dirname(LAB)                             # .../进一步研究20261020
ROOT = os.path.dirname(RESEARCH)                           # .../树模型趋势策略纯时序全品种初稿
STRATEGY = os.path.join(ROOT, 'trend_ts_bag_atr.py')
DEPS = os.path.join(ROOT, '_deps')
RESULTS = os.path.join(RESEARCH, 'results')
LOGS = os.path.join(RESEARCH, 'logs')
for _p in (ROOT, DEPS, LAB):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.makedirs(RESULTS, exist_ok=True)
os.makedirs(LOGS, exist_ok=True)

SCREEN_LEGS = [1, 2, 3]          # 默认筛选场(与历史实验一致: 最强/最有代表性的相位腿)
GATE_LEGS = 10                   # 门槛复核要求的腿数


# ============================================================
# 策略导入 / 指标
# ============================================================
def import_strategy():
    """import 主策略(须在设置 TS_XROOT 等环境变量**之后**调用, 因 XROOT 在 import 期求值)。"""
    import trend_ts_bag_atr as S
    return S


def _equity(path):
    d = pd.read_csv(path, parse_dates=['date'])
    d['td'] = pd.DatetimeIndex(d['date']).normalize()
    return d.groupby('td')['equity_net'].last()


def _metrics(eq, capital, trades_df=None):
    import puppy_core as P
    return P.compute_metrics(eq, capital, trades_df)


def _safe(s):
    import puppy_core as P
    return P.yearly_returns(s, 1.0)


def leg_metrics(arm_dir, k, capital=1_000_000.0):
    """读某腿的指标(逐日权益 + 交易口径)。Args: arm_dir, k; Returns: dict 或 None"""
    dp = os.path.join(arm_dir, f'leg_{k}', 'daily_account.csv')
    if not os.path.exists(dp):
        return None
    eq = _equity(dp)
    tp = os.path.join(arm_dir, f'leg_{k}', 'trades.csv')
    tr = pd.read_csv(tp) if os.path.exists(tp) else None
    return _metrics(eq, capital, tr if (tr is not None and len(tr)) else None)


def aggregate_arm(arm_dir, legs, capital=1_000_000.0, label='', oos_split='2021-01-01'):
    """把若干腿等权聚合为组合(归一到 1×腿资金), 返回组合指标 + 逐年 + OOS(与主策略同口径)。"""
    import puppy_core as P
    eqs, trs, cal = [], [], set()
    for k in legs:
        dp = os.path.join(arm_dir, f'leg_{k}', 'daily_account.csv')
        if not os.path.exists(dp):
            continue
        e = _equity(dp)
        eqs.append(e)
        cal |= set(e.index)
        tp = os.path.join(arm_dir, f'leg_{k}', 'trades.csv')
        if os.path.exists(tp):
            t = pd.read_csv(tp)
            if len(t):
                t['date'] = pd.to_datetime(t['date'], format='mixed')
                t['leg'] = f'leg{k}'
                trs.append(t)
    if not eqs:
        return None
    cal = pd.DatetimeIndex(sorted(cal))
    N = len(eqs)
    port = sum(e.reindex(cal).ffill().fillna(capital) for e in eqs) / N
    trades_all = pd.concat(trs, ignore_index=True) if trs else None
    m = _metrics(port, capital, trades_all)
    yr = P.yearly_returns(port, capital)
    oos = P.oos_metrics(port, capital, oos_split, trades_all)
    out = {'label': label, 'n_legs': N, 'start': str(cal[0].date()), 'end': str(cal[-1].date()),
           'n_days': len(cal), 'cum': m['cum'], 'annual_return': m['annual_return'],
           'sharpe': m['sharpe'], 'max_dd': m['max_dd'], 'calmar': m['calmar'],
           'underwater_days': m['underwater_days'], 'day_win_rate': m['day_win_rate'],
           'oos_sharpe': oos.get('sharpe', np.nan), 'oos_cum': oos.get('cum', np.nan),
           'oos_max_dd': oos.get('max_dd', np.nan), 'n_closed_trades': m['n_closed_trades'],
           'yearly': {int(y): float(v) for y, v in yr.items()}}
    os.makedirs(os.path.join(arm_dir, 'portfolio'), exist_ok=True)
    with open(os.path.join(arm_dir, 'portfolio', 'metrics.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    port.to_frame('equity_net').to_csv(os.path.join(arm_dir, 'portfolio',
                                                    'daily_account.csv'),
                                       index_label='date')
    if trades_all is not None:
        trades_all.to_csv(os.path.join(arm_dir, 'portfolio', 'trades.csv'), index=False)
    return out


def fmt(m):
    """单行格式化。"""
    if not m:
        return '--'
    return (f"{m['label']:<22} 累计{m['cum']:+.1%} 年化{m['annual_return']:+.1%} "
            f"夏普{m['sharpe']:.3f} 回撤{m['max_dd']:.2%} 卡玛{m['calmar']:.2f} "
            f"水下{m['underwater_days']}d OOS夏普{m['oos_sharpe']:.3f} ({m['n_legs']}腿)")


# ============================================================
# 并行驱动(一进程一腿 + 内存守卫)
# ============================================================
def run_arm(script, arm_dir, legs, env_extra=None, min_avail_gb=None, poll=3.0,
            aggregate=True, capital=1_000_000.0, label='', oos_split='2021-01-01',
            stagger=None, max_concurrent=None):
    """并行跑一个实验臂。Args: script(worker 脚本路径), arm_dir, legs, env_extra(dict), ...

    stagger: 相邻启动最小间隔(秒) —— 必须 > 契约层加载时长(约50s), 否则"可用内存"在进程真正
             吃掉内存前仍是高的 → 会一次启动过多进程而 OOM(实测教训)。
    并发/内存参数可由环境变量覆盖: LAB_STAGGER / LAB_MAX_CONCURRENT / LAB_MIN_AVAIL_GB
    (本机常有第三方大内存进程共存, 故必须能下调并发)。
    """
    if min_avail_gb is None:
        min_avail_gb = float(os.environ.get('LAB_MIN_AVAIL_GB', '14'))
    if stagger is None:
        stagger = float(os.environ.get('LAB_STAGGER', '50'))
    if max_concurrent is None:
        max_concurrent = int(os.environ.get('LAB_MAX_CONCURRENT', '6'))
    env = dict(os.environ)
    env.update({k: str(v) for k, v in (env_extra or {}).items()})
    env['TS_XROOT'] = arm_dir
    env.setdefault('TS_FREE_HEAVY', '1')
    env['PYTHONUNBUFFERED'] = '1'
    os.makedirs(arm_dir, exist_ok=True)
    log_dir = os.path.join(LOGS, os.path.basename(os.path.normpath(arm_dir)))
    os.makedirs(log_dir, exist_ok=True)
    need = min_avail_gb * (1024 ** 3)
    pending, running = list(legs), {}
    last_start = [0.0]
    t0 = time.time()
    print(f'[arm] {os.path.basename(arm_dir)} | 腿 {pending} | env {env_extra} | → {arm_dir}',
          flush=True)
    while pending or running:
        while pending:
            if len(running) >= max_concurrent:
                break
            if psutil.virtual_memory().available < need:
                break
            if (time.time() - last_start[0]) < stagger:
                break
            k = pending.pop(0)
            fh = open(os.path.join(log_dir, f'leg_{k}.log'), 'w', encoding='utf-8')
            cmd = [sys.executable, script, '--leg', str(k)]
            p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=fh,
                                 stderr=subprocess.STDOUT)
            running[p] = (k, fh, time.time())
            last_start[0] = time.time()
            print(f'[arm] 启动 leg {k} (pid {p.pid}) | 可用 '
                  f'{psutil.virtual_memory().available/1e9:.1f}GB | 在跑 {len(running)}',
                  flush=True)
        for p in list(running):
            if p.poll() is not None:
                k, fh, tk = running.pop(p)
                fh.close()
                print(f'[arm] leg {k} {"完成" if p.returncode == 0 else "失败 rc=" + str(p.returncode)}'
                      f' ({time.time()-tk:.0f}s)', flush=True)
                if p.returncode != 0:
                    for q in running:
                        q.terminate()
                    raise RuntimeError(f'leg {k} 失败, 见 {log_dir}/leg_{k}.log')
        time.sleep(poll)
    print(f'[arm] {os.path.basename(arm_dir)} 全部腿完成 {time.time()-t0:.0f}s', flush=True)
    m = aggregate_arm(arm_dir, legs, capital=capital, label=label or os.path.basename(arm_dir),
                      oos_split=oos_split)
    if aggregate and m:
        print('[arm] ' + fmt(m), flush=True)
    return m


# ============================================================
# worker 入口辅助
# ============================================================
def parse_worker_argv(desc=''):
    """worker 侧统一 CLI: --leg k (+ 透传开关由环境变量承载)。"""
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument('--leg', type=int, default=None)
    return ap.parse_args()


def worker_leg(argv=None):
    a = parse_worker_argv()
    if a.leg is None:
        raise SystemExit('worker 模式需要 --leg k')
    return a.leg


def worker_main(exec_mode='mkt', main_only=False):
    """通用单腿 worker: 加载契约层 → 跑该腿(可选释放重对象) → 退出。

    说明: 所有"仅靠环境变量即可切换"的实验(装袋棵数/种子、复利模式、仓位规则…)直接用它,
          无需各自重写 worker。需要"改写函数"的实验(标签/训练周期)用专用 worker 脚本先打补丁。
    """
    a = parse_worker_argv()
    if a.leg is None:
        raise SystemExit('worker 模式需要 --leg k')
    S = import_strategy()
    t0 = time.time()
    contract = S.load_contract_layer()
    if a.leg == 0:
        S._write_liq_diag(contract.get('liq'))
    S._run_one_leg(a.leg, contract, contract.get('p1m'), exec_mode, main_only,
                   free_heavy=S.FREE_HEAVY)
    print(f'[worker] leg {a.leg} 完成 ({time.time()-t0:.0f}s)', flush=True)

