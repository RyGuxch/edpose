#!/usr/bin/env python3
"""
简单训练日志可视化脚本

功能：
- 读取一个或多个训练日志目录下的 log.txt
- 使用 plot_utils.plot_logs 画出指定字段的 train/test 曲线
- 支持指数滑动平均平滑
- 可选择保存为图片文件

用法示例：
    python plot_my_logs.py logs/nreal_overfit_test \
        --fields loss_bbox_unscaled,loss_giou_unscaled,loss_keypoints_unscaled,mAP \
        --ewm-col 0.6 \
        --output plots/curves.png

注意：
- 要确保当前目录下能 import 到 plot_utils.py
- 默认为读取每个目录里的 log.txt
"""

import argparse
from pathlib import Path

from util.plot_utils import plot_logs  # 就是你贴出来那个文件里的函数
from util.plot_utils import plot_all_logs



def parse_args():
    parser = argparse.ArgumentParser("Plot training logs with plot_utils.plot_logs")
    parser.add_argument(
        "logs",
        nargs="+",
        help="一个或多个日志目录（目录中应包含 log.txt）",
    )
    parser.add_argument(
        "--fields",
        type=str,
        default="class_error,loss_bbox_unscaled,mAP",
        help="要绘制的字段名称，逗号分隔，不带 train_ / test_ 前缀。例如："
             "class_error,loss_bbox_unscaled,loss_keypoints_unscaled,mAP",
    )
    parser.add_argument(
        "--ewm-col",
        type=float,
        default=0.0,
        help="指数滑动平均的 com 参数，0 表示不平滑，0.3 / 0.6 会更平滑",
    )
    parser.add_argument(
        "--log-name",
        type=str,
        default="log.txt",
        help="日志文件名，默认 log.txt",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="",
        help="输出图片路径，如 plots/all_curves.png，不填则只弹出窗口不保存",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # 把字符串路径转换为 Path
    log_dirs = [Path(p) for p in args.logs]

    # 解析字段列表
    fields = [f.strip() for f in args.fields.split(",") if f.strip()]

    print("==> 日志目录:")
    for d in log_dirs:
        print("   -", d)

    print("==> 绘制字段:", fields)
    print("==> EWM 平滑参数 com =", args.ewm_col)
    print("==> 日志文件名:", args.log_name)

    # 调用你之前的工具函数
    fig, axs = plot_logs(
        logs=log_dirs,
        fields=fields,
        ewm_col=args.ewm_col,
        log_name=args.log_name,
    )

    # 保存或展示
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
        print(f"==> 已保存图片到: {out_path}")
    else:
        # 如果你在服务器无图形界面，可以照样保存；如果本地的话可以直接 show
        import matplotlib.pyplot as plt
        plt.show()


if __name__ == "__main__":
    main()
