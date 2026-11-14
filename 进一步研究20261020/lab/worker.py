# -*- coding: utf-8 -*-
"""通用单腿 worker（纯环境变量驱动；供 common.run_arm 以独立进程调用）。

所有"仅靠环境变量切换"的实验（装袋棵数/种子、复利模式、训练窗长度、仓位规则…）都用它。
需要"改写函数"的实验（标签变体 / 冻结模型）请用各自专用 worker 脚本先打补丁再调 worker_main。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

if __name__ == '__main__':
    C.worker_main()
