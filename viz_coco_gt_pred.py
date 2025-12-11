#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
import os
from pathlib import Path

import torch
# 手动导入 fx 子模块，并挂到 torch.fx 上
try:
    import torch.fx as _fx
    torch.fx = _fx
except Exception as e:
    print("Warning: torch.fx not available:", e)

import numpy as np  # 其实目前没用到，但保留也无妨

from util.config import Config, DictAction
from util.utils import ModelEma
import util.misc as utils
from models.registry import MODULE_BUILD_FUNCS
from datasets import build_dataset, get_coco_api_from_dataset
from engine import inference_vis


def build_model_main(args):
    build_func = MODULE_BUILD_FUNCS.get(args.modelname)
    model, criterion, postprocessors = build_func(args)
    return model, criterion, postprocessors


def get_args():
    parser = argparse.ArgumentParser("ED-Pose visualize script")
    parser.add_argument(
        "-c", "--config_file", required=True,
        help="edpose config 文件路径, 如 config/edpose.cfg.py"
    )
    parser.add_argument(
        "--ckpt", required=True,
        help="训练好的权重路径 checkpoint.pth"
    )
    parser.add_argument(
        "--output_dir", required=True,
        help="可视化结果保存目录"
    )
    parser.add_argument(
        '--options',
        nargs='+',
        action=DictAction,
        help='同 main.py，可选覆盖 config 里的某些字段，如 lr_drop=40'
    )
    parser.add_argument('--dataset_file', default='coco')
    parser.add_argument('--device', default='cuda')

    # 为 inference_vis 准备的 amp 参数（默认 False）
    parser.add_argument(
        '--amp',
        action='store_true',
        help="是否使用混合精度，可视化一般不用，默认 False"
    )

    # 额外加一个 max_vis，方便以后想改数量
    parser.add_argument(
        '--max_vis',
        type=int,
        default=100,
        help='最多可视化多少张图片，默认 100'
    )

    return parser.parse_args()


def main():
    args = get_args()

    # 读取 cfg，并把里面的字段 merge 到 args 上（跟 main 一致）
    print(f"Loading cfg from {args.config_file}")
    cfg = Config.fromfile(args.config_file)
    if args.options is not None:
        cfg.merge_from_dict(args.options)
    cfg_dict = cfg._cfg_dict.to_dict()
    for k, v in cfg_dict.items():
        if not hasattr(args, k):
            setattr(args, k, v)

    # 设定 COCO 根目录
    if args.dataset_file == "coco":
        args.coco_path = os.environ.get("EDPOSE_COCO_PATH")
        assert args.coco_path is not None, \
            "请先 export EDPOSE_CO_PATH=你的COCO根目录"

    device = torch.device(args.device)

    # 构建模型
    model, criterion, postprocessors = build_model_main(args)
    model.to(device)

    # 加载 checkpoint
    print(f"Loading checkpoint from {args.ckpt}")
    checkpoint = torch.load(args.ckpt, map_location="cpu")
    model.load_state_dict(checkpoint["model"])
    model.eval()

    # 构建完整的 val dataset
    dataset_val_full = build_dataset(image_set="val", args=args)
    print(f"[DEBUG] full val dataset size: {len(dataset_val_full)}")

    # -------- 只取前 max_vis 张做可视化 --------
    max_vis = min(args.max_vis, len(dataset_val_full))
    indices = list(range(max_vis))

    from torch.utils.data import Subset
    dataset_val = Subset(dataset_val_full, indices)
    print(f"[DEBUG] visualize subset size: {len(dataset_val)}")

    sampler_val = torch.utils.data.SequentialSampler(dataset_val)
    data_loader_val = torch.utils.data.DataLoader(
        dataset_val,
        batch_size=1,
        sampler=sampler_val,
        drop_last=False,
        collate_fn=utils.collate_fn,
        num_workers=2,
    )

    # COCO api 还是用完整的 dataset 构建即可
    base_ds = get_coco_api_from_dataset(dataset_val_full)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Start inference_vis on val subset ... "
          f"(max {max_vis} images)")
    inference_vis(
        model, criterion, postprocessors,
        data_loader_val, base_ds, device,
        str(out_dir),
        wo_class_error=False,
        args=args
    )
    print(f"Done. Visualization saved to {out_dir}")


if __name__ == "__main__":
    main()
