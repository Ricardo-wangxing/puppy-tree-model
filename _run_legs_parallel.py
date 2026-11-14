# -*- coding: utf-8 -*-
"""初稿 · 10 腿并行驱动(2026-10-20)。

用途: 以"一进程一腿"的方式并行跑 10 条腿(--leg k), 全部完成后在主进程做组合聚合 + 可视化。

设计要点(内存约束下接近 10 路并行):
  - 每腿进程独立加载契约层(con1m≈5.3GB + p1m≈2.9GB ≈ 10.6GB);
  - 该腿数据构建完成后立即释放 con1m/p1m(TS_FREE_HEAVY=1, 见 trend_ts_bag_atr._run_one_leg)
    → 训练/模拟阶段稳态内存降到 ≈1.5GB;
  - 驱动侧用 psutil 监视"系统可用内存", 仅当其 ≥ --min-avail-gb 时才启动新腿 →
    加载阶段最多 2~3 个进程重叠, 峰值内存受控, 不牺牲正确性(每腿仍是独立完整流程)。
  - 断点续跑: 每腿 meta.json 存在则子进程自动跳过。

用法(工作目录 = 初稿目录):
    python _run_legs_parallel.py                     # 全部 10 腿 → 组合 + 可视化
    python _run_legs_parallel.py --legs 0 1 2       # 只跑指定腿
    python _run_legs_parallel.py --no-portfolio      # 只跑腿, 不聚合
    set TS_XROOT=<dir> & python _run_legs_parallel.py  # 指定输出根(否则走 ts_xsec)

所有 TS_* 开关(TS_REV2_MODE/TS_EP_MODE/TS_PURGE/TS_ENTRY_BAG/...)由**当前环境变量**继承,
故切换修复口径只需在调用前 set 环境变量。
"""
import argparse
import os
import subprocess
import sys
import time

import psutil

_HERE = os.path.dirname(os.path.abspath(__file__))
STRATEGY = os.path.join(_HERE, 'trend_ts_bag_atr.py')
LOG_DIR = os.path.join(_HERE, '_parallel_logs')


def _log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def main():
    ap = argparse.ArgumentParser(description='10 腿并行驱动(一进程一腿 + 内存守卫)')
    ap.add_argument('--legs', type=int, nargs='*', default=None,
                    help='要跑的腿序号(默认 0..9)')
    ap.add_argument('--short-legs', action='store_true',
                    help='短腿版(在 _run_legs_parallel.py 的 90s 烟雾: 只跑 2015 年)')
    ap.add_argument('--min-avail-gb', type=float, default=14.0,
                    help='启动新腿前要求的最小"系统可用内存"(GB); 默认 14(契约层10.6+腿数据)')
    ap.add_argument('--stagger', type=float, default=50.0,
                    help='相邻两次启动的最小间隔(秒)。必须 > 契约层加载时长(约50s), 否则'
                         '"可用内存"在进程真正吃掉内存前仍是高的 → 会一次启动过多进程')
    ap.add_argument('--max-concurrent', type=int, default=6,
                    help='同时在跑的腿数上限(另受 --min-avail-gb 约束)')
    ap.add_argument('--poll', type=float, default=3.0, help='内存轮询间隔(秒)')
    ap.add_argument('--no-portfolio', action='store_true', help='跳过组合聚合与可视化')
    ap.add_argument('--exec-mode', default='mkt', choices=['mkt', 'passive'])
    a = ap.parse_args()

    legs = a.legs if a.legs else list(range(10))
    os.makedirs(LOG_DIR, exist_ok=True)
    need = a.min_avail_gb * (1024 ** 3)

    env = dict(os.environ)
    env.setdefault('TS_FREE_HEAVY', '1')
    env['PYTHONUNBUFFERED'] = '1'

    pending = list(legs)
    running = {}          # Popen -> (leg, logfile handle, t0)
    last_start = [0.0]
    t0 = time.time()
    _log(f'并行驱动: 腿 {pending} | 最小可用内存 {a.min_avail_gb}GB | '
         f'错峰 {a.stagger:.0f}s | 并发上限 {a.max_concurrent} | '
         f'开关 REV2={env.get("TS_REV2_MODE", "asof")} EP={env.get("TS_EP_MODE", "shift1")} '
         f'PURGE={env.get("TS_PURGE", "1")} XROOT={env.get("TS_XROOT", "(默认 ts_xsec)")}')

    while pending or running:
        # 1) 在"内存充足 + 未超过并发上限 + 距离上次启动足够久"时启动新腿
        while pending:
            avail = psutil.virtual_memory().available
            if avail < need:
                break
            if len(running) >= a.max_concurrent:
                break
            if (time.time() - last_start[0]) < a.stagger:
                break
            k = pending.pop(0)
            lp = os.path.join(LOG_DIR, f'leg_{k}.log')
            fh = open(lp, 'w', encoding='utf-8')
            cmd = [sys.executable, STRATEGY, '--leg', str(k), '--exec-mode', a.exec_mode]
            p = subprocess.Popen(cmd, cwd=_HERE, env=env, stdout=fh, stderr=subprocess.STDOUT)
            running[p] = (k, fh, time.time())
            last_start[0] = time.time()
            _log(f'启动 leg {k} (pid {p.pid}) | 可用内存 {avail/1e9:.1f}GB | 在跑 {len(running)} '
                 f'| 待启 {pending}')
        # 2) 回收已完成的子进程
        for p in list(running):
            if p.poll() is not None:
                k, fh, tk = running.pop(p)
                fh.close()
                ok = '完成' if p.returncode == 0 else f'失败(rc={p.returncode})'
                _log(f'leg {k} {ok} ({time.time()-tk:.0f}s) → {LOG_DIR}/leg_{k}.log')
                if p.returncode != 0:
                    _log(f'⚠ leg {k} 出错, 详见日志; 中止驱动')
                    for q, (kk, f2, _t) in running.items():
                        q.terminate()
                    sys.exit(1)
        # 3) 若仍有待启腿但内存不足 → 等待
        if pending and not running:
            _log(f'等待可用内存(当前 {psutil.virtual_memory().available/1e9:.1f}GB < '
                 f'{a.min_avail_gb}GB) ...')
        time.sleep(a.poll)

    _log(f'10 腿全部完成 累计 {time.time()-t0:.0f}s')
    if a.no_portfolio:
        return
    _log('组合聚合 ...')
    subprocess.run([sys.executable, STRATEGY, '--portfolio-only'], cwd=_HERE, env=env,
                   check=True)
    _log('可视化 ...')
    subprocess.run([sys.executable, STRATEGY, '--viz-only'], cwd=_HERE, env=env, check=True)
    _log('全部完成')


if __name__ == '__main__':
    main()
