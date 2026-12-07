"""训练某一年交易要用的模型；只训练，不模拟买卖，也不算赚了多少。"""

import argparse
import pickle
from pathlib import Path

from .market import load_cache
from .model import build_features, train_year
from .settings import Settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--year', type=int, required=True, help='学好的模型要拿去交易哪一年')
    parser.add_argument('--cache', type=Path, default=Path(__file__).resolve().parents[1] / 'cache',
                        help='放历史行情文件的文件夹，这里只读不改')
    parser.add_argument('--phase', type=int, default=0, choices=range(0, 30, 3),
                        help='这条腿把K线往后错开几分钟：0、3、6……27；每条腿要各练各的')
    parser.add_argument('--varieties', nargs='+', help='可选：只练其中几个品种，比如 rb cu m')
    parser.add_argument('--output', type=Path, default=None, help='可选：把练好的模型存成文件')
    args = parser.parse_args()

    settings = Settings()  # 用默认设置，也就是策略平时用的那一套数字。
    data = load_cache(args.cache, phase_minutes=args.phase, varieties=args.varieties)
    features = build_features(data)  # 先看每天有没有趋势，再算出每根2小时K线的那几个数字。
    model = train_year(data, features, args.year, settings)  # 学入场模型、定门槛、学危险模型。
    print(f'目标年={args.year}，相位=+{args.phase}分钟，品种数={len(data.pool)}')
    print(model.training_info)

    if args.output:
        # 只存模型和设置这些小东西；很大的行情数据和仓位不存进去。
        with args.output.open('wb') as stream:
            pickle.dump({'settings': settings, 'year_model': model,
                         'phase_minutes': args.phase, 'varieties': data.pool}, stream)
        print(f'模型已保存：{args.output.resolve()}')


if __name__ == '__main__':
    main()
