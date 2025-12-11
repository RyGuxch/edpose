#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
从原 val2017 中切出新的 train2017 + val2017（约占原 val 的 1/4）。
并复制图像到新的 images/train2017 与 images/val2017。
COCO 标注也一并生成。

使用示例：
python tools/split_from_val_to_new_train_val.py \
    --img-dir data/nreal_small/images/val2017 \
    --ann data/nreal_small/annotations/person_keypoints_val2017.json \
    --out-dir data/nreal_small \
    --subset-ratio 0.25 \
    --train-ratio 0.8 \
    --seed 42
"""

import argparse
import json
import random
import shutil
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--img-dir", required=True,
                        help="原 val2017 图像目录")
    parser.add_argument("--ann", required=True,
                        help="原 val2017 的 JSON 文件路径")
    parser.add_argument("--out-dir", required=True,
                        help="新数据输出根目录 (包含 images/ annotations/)")
    parser.add_argument("--subset-ratio", type=float, default=0.25,
                        help="从原 val 中抽取多少比例作为新的 train+val，总量约为原来的 1/4")
    parser.add_argument("--train-ratio", type=float, default=0.8,
                        help="抽取的样本中多少比例作为 train")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)

    img_dir = Path(args.img_dir)
    ann_path = Path(args.ann)
    out_dir = Path(args.out_dir)

    assert img_dir.is_dir(), "图像目录不存在"
    assert ann_path.is_file(), "标注文件不存在"

    # 读 JSON
    print(f"[INFO] Loading annotation: {ann_path}")
    with ann_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    images = data["images"]
    annotations = data["annotations"]
    categories = data["categories"]

    num_total = len(images)
    subset_size = max(1, int(num_total * args.subset_ratio))

    print(f"[INFO] 原 val 数量: {num_total}")
    print(f"[INFO] 抽取子集大小: {subset_size} ({args.subset_ratio*100:.1f}%)")

    # 随机抽 subset
    img_ids = [img["id"] for img in images]
    subset_ids = set(random.sample(img_ids, subset_size))

    subset_images = [img for img in images if img["id"] in subset_ids]
    subset_anns = [ann for ann in annotations if ann["image_id"] in subset_ids]

    # 再切 train/val
    train_size = int(len(subset_images) * args.train_ratio)
    train_ids = set(random.sample([img["id"] for img in subset_images], train_size))
    val_ids = set([img_id for img_id in subset_ids if img_id not in train_ids])

    train_images = [img for img in subset_images if img["id"] in train_ids]
    train_anns = [ann for ann in subset_anns if ann["image_id"] in train_ids]

    val_images = [img for img in subset_images if img["id"] in val_ids]
    val_anns = [ann for ann in subset_anns if ann["image_id"] in val_ids]

    print(f"[INFO] 新 train 数量: {len(train_images)}")
    print(f"[INFO] 新 val 数量:   {len(val_images)}")

    # 输出目录
    train_img_dir = out_dir / "images/train2017"
    val_img_dir = out_dir / "images/val2017"
    train_img_dir.mkdir(parents=True, exist_ok=True)
    val_img_dir.mkdir(parents=True, exist_ok=True)

    # 复制图片
    print("[INFO] Copying images...")
    def copy_images(image_list, dst_dir):
        for img in image_list:
            src = img_dir / img["file_name"]
            shutil.copy(src, dst_dir / img["file_name"])

    copy_images(train_images, train_img_dir)
    copy_images(val_images, val_img_dir)

    # 生成新的 JSON
    ann_out = out_dir / "annotations"
    ann_out.mkdir(parents=True, exist_ok=True)

    train_json = {
        "images": train_images,
        "annotations": train_anns,
        "categories": categories,
    }
    val_json = {
        "images": val_images,
        "annotations": val_anns,
        "categories": categories,
    }

    with (ann_out / "person_keypoints_train2017.json").open("w") as f:
        json.dump(train_json, f)

    with (ann_out / "person_keypoints_val2017.json").open("w") as f:
        json.dump(val_json, f)

    print("[INFO] 完成！新的 train2017 与 val2017 已创建。")


if __name__ == "__main__":
    main()