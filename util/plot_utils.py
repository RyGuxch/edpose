"""
Plotting utilities to visualize training logs.
"""
import torch
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path, PurePath


def _to_scalar(value):
    if isinstance(value, (list, tuple, np.ndarray)):
        if len(value) == 0:
            return np.nan
        return value[0]
    return value


def _ensure_numeric_columns(df: pd.DataFrame, columns):
    processed = df.copy()
    for col in columns:
        if col in processed.columns:
            processed[col] = pd.to_numeric(processed[col].apply(_to_scalar), errors='coerce')
    return processed


def plot_logs(logs, fields=('class_error', 'loss_bbox_unscaled', 'mAP'), ewm_col=0, log_name='log.txt'):
    '''
    Function to plot specific fields from training log(s). Plots both training and test results.

    :: Inputs - logs = list containing Path objects, each pointing to individual dir with a log file
              - fields = which results to plot from each log file - plots both training and test for each field.
              - ewm_col = optional, which column to use as the exponential weighted smoothing of the plots
              - log_name = optional, name of log file if different than default 'log.txt'.

    :: Outputs - matplotlib plots of results in fields, color coded for each log file.

    For each field:
        - train_<field> 画实线
        - test_<field> 画虚线（如果存在）
        - mAP 从 test_coco_eval_bbox 的 AP50 ([:, 1]) 画线
    '''
    func_name = "plot_utils.py::plot_logs"

    # -------- 参数检查 --------
    if not isinstance(logs, list):
        if isinstance(logs, PurePath):
            logs = [logs]
            print(f"{func_name} info: logs param expects a list argument, converted to list[Path].")
        else:
            raise ValueError(
                f"{func_name} - invalid argument for logs parameter.\n"
                f"Expect list[Path] or single Path obj, received {type(logs)}"
            )

    for dir in logs:
        if not isinstance(dir, PurePath):
            raise ValueError(f"{func_name} - non-Path object in logs argument of {type(dir)}: \n{dir}")
        if not dir.exists():
            raise ValueError(f"{func_name} - invalid directory in logs argument:\n{dir}")
        fn = Path(dir / log_name)
        if not fn.exists():
            print(f"-> missing {log_name}.  Have you gotten to Epoch 1 in training?")
            print(f"--> full path of missing log file: {fn}")
            return

    # -------- 读取所有 log.txt --------
    dfs = [pd.read_json(Path(p) / log_name, lines=True) for p in logs]

    # -------- 创建子图 --------
    fig, axs = plt.subplots(ncols=len(fields), figsize=(4 * len(fields), 5))
    if len(fields) == 1:
        axs = [axs]  # 统一成可迭代

    colors = sns.color_palette(n_colors=len(logs))

    # -------- 逐个实验 / 逐个字段作图 --------
    for df, color, log_dir in zip(dfs, colors, logs):
        exp_name = Path(log_dir).name

        for j, field in enumerate(fields):
            ax = axs[j]

            # ===== 特殊情况：mAP，使用 test_coco_eval_bbox =====
            if field == 'mAP':
                if 'test_coco_eval_bbox' not in df.columns:
                    print(f"{func_name} warn: 'test_coco_eval_bbox' not in log for {exp_name}, skip mAP.")
                    continue

                # 每一行是一个 list，长度类似 12；stack 后 shape: [T, 12]
                valid = df['test_coco_eval_bbox'].dropna()
                if len(valid) == 0:
                    print(f"{func_name} warn: no valid 'test_coco_eval_bbox' values for {exp_name}.")
                    continue

                arr = np.stack(valid.values)  # [T, K]
                # 常见约定：index=1 是 AP50，这里可以按需改成 0（AP）或其他 index
                ap50 = pd.Series(arr[:, 1])

                if ewm_col and ewm_col > 0:
                    ap50 = ap50.ewm(com=ewm_col).mean()

                ax.plot(
                    ap50.index,
                    ap50.values,
                    color=color,
                    linestyle='-',
                    label=f"{exp_name} mAP@50"
                )
            # ===== 一般情况：loss / error 等，画 train_ 和 test_ =====
            else:
                train_col = f"train_{field}"
                test_col = f"test_{field}"
                cols_exist = [c for c in [train_col, test_col] if c in df.columns]

                if not cols_exist:
                    print(f"{func_name} warn: neither {train_col} nor {test_col} in log for {exp_name}.")
                    continue

                # 只取这几列，避免其他 object 列参与 ewm 导致 DataError
                numeric = df[cols_exist].copy()

                # 逐列转为数值（支持 list / array -> 取第一个元素）
                for col in cols_exist:
                    numeric[col] = pd.to_numeric(
                        numeric[col].apply(_to_scalar),
                        errors='coerce'
                    )

                # 平滑
                if ewm_col and ewm_col > 0:
                    numeric = numeric.ewm(com=ewm_col).mean()

                # 画线：train 实线，test 虚线
                styles = {
                    train_col: "-",
                    test_col: "--",
                }
                for col in cols_exist:
                    ax.plot(
                        numeric.index,
                        numeric[col].values,
                        color=color,
                        linestyle=styles.get(col, "-"),
                        label=f"{exp_name} {col}"
                    )

    # -------- 设置标题 & 图例 --------
    for ax, field in zip(axs, fields):
        ax.set_title(field)
        ax.legend()
        ax.grid(True, linestyle=":")

    fig.tight_layout()
    return fig, axs

def plot_all_logs(logs, ewm_col=0, log_name="log.txt"):
    """
    自动绘制 log.txt 中所有可数值化的 train_*/test_* 指标 + mAP (来自 test_coco_eval_bbox)
    每个指标一个 subplot，不需要用户提供 fields。

    :: Inputs
        logs : List[Path]
        ewm_col : smoothing factor
        log_name : 'log.txt'

    :: Outputs
        fig, axs
    """
    func_name = "plot_utils.py::plot_all_logs"

    # ---- 读取 log 文件 ----
    dfs = [pd.read_json(Path(p) / log_name, lines=True) for p in logs]
    log_names = [Path(p).name for p in logs]

    # ---- 自动收集所有可绘制字段 ----
    numeric_fields = set()
    has_mAP = False

    for df in dfs:
        for col in df.columns:
            # train_xxx + test_xxx 维度都可以作图
            if col.startswith("train_") or col.startswith("test_"):
                # 排除 list 类指标（如 coco_eval）
                if df[col].dropna().apply(lambda v: isinstance(v, (int, float)) or
                                          (isinstance(v, list) and len(v)==1)).all():
                    numeric_fields.add(col)

        # 处理 mAP
        if "test_coco_eval_bbox" in df.columns:
            has_mAP = True

    # 将字段按名字归为 train/test pair，例如 loss_ce、loss_giou 等
    grouped = {}
    for col in numeric_fields:
        base = col.replace("train_", "").replace("test_", "")
        grouped.setdefault(base, []).append(col)

    # mAP 作为额外字段加入
    if has_mAP:
        grouped["mAP"] = ["mAP"]

    # ---- 创建子图 ----
    n = len(grouped)
    fig, axs = plt.subplots(nrows=1, ncols=n, figsize=(4*n, 5))
    if n == 1:
        axs = [axs]

    colors = sns.color_palette(n_colors=len(logs))

    # ---- 开始绘图 ----
    for ax, (base_field, cols) in zip(axs, grouped.items()):
        for df, color, exp_name in zip(dfs, colors, log_names):

            # mAP 特殊处理
            if base_field == "mAP":
                if "test_coco_eval_bbox" not in df.columns:
                    continue
                valid = df["test_coco_eval_bbox"].dropna()
                arr = np.stack(valid.values)
                series = pd.Series(arr[:, 1])  # AP50

                if ewm_col > 0:
                    series = series.ewm(com=ewm_col).mean()

                ax.plot(series.index, series.values,
                        color=color, linestyle="-",
                        label=f"{exp_name} mAP50")

            else:
                # 一般 loss / metric 处理
                for col in cols:
                    if col not in df:
                        continue
                    series = df[col].dropna().apply(_to_scalar)
                    series = pd.to_numeric(series, errors="coerce")

                    if ewm_col > 0:
                        series = series.ewm(com=ewm_col).mean()

                    linestyle = "-" if col.startswith("train_") else "--"
                    ax.plot(series.index, series.values,
                            color=color,
                            linestyle=linestyle,
                            label=f"{exp_name} {col}")

        ax.set_title(base_field)
        ax.grid(True, linestyle=":")
        ax.legend()

    fig.tight_layout()
    return fig, axs




def plot_precision_recall(files, naming_scheme='iter'):
    if naming_scheme == 'exp_id':
        # name becomes exp_id
        names = [f.parts[-3] for f in files]
    elif naming_scheme == 'iter':
        names = [f.stem for f in files]
    else:
        raise ValueError(f'not supported {naming_scheme}')
    fig, axs = plt.subplots(ncols=2, figsize=(16, 5))
    for f, color, name in zip(files, sns.color_palette("Blues", n_colors=len(files)), names):
        data = torch.load(f)
        precision = data['precision']
        recall = data['params'].recThrs
        scores = data['scores']
        precision = precision[0, :, :, 0, -1].mean(1)
        scores = scores[0, :, :, 0, -1].mean(1)
        prec = precision.mean()
        rec = data['recall'][0, :, 0, -1].mean()
        print(f'{naming_scheme} {name}: mAP@50={prec * 100: 05.1f}, ' +
              f'score={scores.mean():0.3f}, ' +
              f'f1={2 * prec * rec / (prec + rec + 1e-8):0.3f}'
              )
        axs[0].plot(recall, precision, c=color)
        axs[1].plot(recall, scores, c=color)

    axs[0].set_title('Precision / Recall')
    axs[0].legend(names)
    axs[1].set_title('Scores / Recall')
    axs[1].legend(names)
    return fig, axs