#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用 TqSdk 免费版查询指定期货合约最近一段历史 K 线。

安装：python -m pip install -U tqsdk
运行：python tqsdk_history_demo.py
分钟线：python tqsdk_history_demo.py --symbol SHFE.cu2505 --duration 60 --length 8000
保存：python tqsdk_history_demo.py --output cu2505_daily.csv

默认查询已经到期的铜 2025 年 5 月合约。账号密码交互输入，也可通过
TQ_USER / TQ_PASSWORD 环境变量提供，使用快期账户，无需期货交易账户。

get_kline_serial 从该合约最新可用 K 线往前取，不能指定历史起止日期。
已到期合约也依赖服务端是否保留数据；未到期合约的最后一根可能尚未完成。
本例仅获取单个订阅序列的快照，不进行历史翻页或批量下载。

官方参考（核对日期 2026-11-14）：
https://doc.shinnytech.com/tqsdk/latest/reference/tqsdk.api.html
https://forum.shinnytech.com/question/26506/
"""

import argparse
import getpass
import os
from pathlib import Path
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--symbol', default='SHFE.cu2505', help='完整合约代码，区分大小写')
    parser.add_argument('--duration', type=int, default=86400,
                        help='K线周期（秒）：60=1分钟，1800=30分钟，86400=日线')
    parser.add_argument('--length', type=int, default=500, help='请求根数，范围1～10000')
    parser.add_argument('--output', type=Path, help='可选：保存CSV的路径')
    args = parser.parse_args()
    if not 1 <= args.length <= 10000:
        parser.error('--length 必须在1～10000之间')
    if not 1 <= args.duration <= 86400 * 28 or (
            args.duration > 86400 and args.duration % 86400 != 0):
        parser.error('--duration 须为正数；超过日线须为86400的整数倍，最多28天')

    try:
        import pandas as pd
        from tqsdk import TqApi, TqAuth
    except ImportError as exc:
        raise SystemExit('请先安装依赖：python -m pip install -U tqsdk') from exc

    user = os.environ.get('TQ_USER') or input('快期账号：').strip()
    password = os.environ.get('TQ_PASSWORD') or getpass.getpass('快期密码：')
    if not user or not password:
        raise SystemExit('账号和密码不能为空')

    with TqApi(auth=TqAuth(user, password)) as api:
        klines = api.get_kline_serial(args.symbol, args.duration, data_length=args.length)
        deadline = time.time() + 30
        while not api.is_serial_ready(klines):
            if time.time() >= deadline or not api.wait_update(deadline=deadline):
                raise TimeoutError('等待K线数据超时，请检查网络、合约代码和账号权限')

        # 去掉历史不足时填充的空行；复制后处理，不修改SDK维护的原始序列。
        data = klines.loc[(klines['id'] >= 0) & (klines['datetime'] > 0)].copy()
        data = data.dropna(subset=['open', 'high', 'low', 'close'])

    if data.empty:
        raise SystemExit('没有返回有效K线，请检查合约代码、历史数据覆盖和账号权限')

    # datetime为Unix纳秒时间戳，转为北京时间；时间表示K线起始时刻。
    data.insert(0, 'time_shanghai', pd.to_datetime(
        data['datetime'].astype('int64'), unit='ns', utc=True).dt.tz_convert('Asia/Shanghai'))
    columns = ['time_shanghai', 'id', 'datetime', 'open', 'high', 'low', 'close',
               'volume', 'open_oi', 'close_oi']
    data = data[columns].reset_index(drop=True)
    print(f'合约：{args.symbol}；周期：{args.duration}秒；实际返回：{len(data)}根')
    print(f'时间范围：{data.time_shanghai.iloc[0]} ～ {data.time_shanghai.iloc[-1]}')
    print(data.tail(10).to_string(index=False))
    if args.output:
        data.to_csv(args.output, index=False, encoding='utf-8-sig')
        print(f'已保存：{args.output.resolve()}')


if __name__ == '__main__':
    main()
