"""按一个目标年份训练策略模型；不运行历史成交或计算收益。"""

import argparse
import pickle
from pathlib import Path

from .market import load_cache
from .model import build_features, train_year
from .settings import Settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--year', type=int, required=True, help='模型将用于交易的目标年份')
    parser.add_argument('--cache', type=Path, default=Path(__file__).resolve().parents[1] / 'cache',
                        help='现有七个行情/交易约束缓存所在目录，仅读取')
    parser.add_argument('--phase', type=int, default=0, choices=range(0, 30, 3),
                        help='采样相位（分钟）：0、3、6……27；每相位需要独立训练')
    parser.add_argument('--varieties', nargs='+', help='可选：缩小研究品种池，如rb cu m')
    parser.add_argument('--output', type=Path, default=None, help='可选：保存本年模型的pickle文件')
    args = parser.parse_args()

    settings = Settings()  # 统一参数入口，默认值就是当前策略的默认配置。
    data = load_cache(args.cache, phase_minutes=args.phase, varieties=args.varieties)
    features = build_features(data)  # 日线→Root/Episode→滞后日线特征与2h特征。
    model = train_year(data, features, args.year, settings)  # 训练Entry、验证阈值、训练Danger。
    print(f'目标年={args.year}，相位=+{args.phase}分钟，品种数={len(data.pool)}')
    print(model.training_info)

    if args.output:
        # 只保存小体积模型、参数和训练品种；不重复保存大型行情或持仓状态。
        with args.output.open('wb') as stream:
            pickle.dump({'settings': settings, 'year_model': model,
                         'phase_minutes': args.phase, 'varieties': data.pool}, stream)
        print(f'模型已保存：{args.output.resolve()}')


if __name__ == '__main__':
    main()
