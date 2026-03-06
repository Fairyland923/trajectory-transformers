"""
数据预处理脚本
将原始CSV轨迹数据处理为适合Transformer模型输入的滑动窗口格式。

用法:
    python data_processing.py

输出:
    processed_data/train.pt   - 训练集
    processed_data/val.pt     - 验证集
    processed_data/test.pt    - 测试集
    processed_data/norm_stats.json - 归一化统计量（用于反归一化）
"""

import pandas as pd
import numpy as np
import torch
import os
import json
import time


def process_data(
    csv_path="datasets/radar_data_20260110.csv",
    input_len=60,       # 输入序列长度（前60个点）
    pred_len=10,        # 预测序列长度（后10个点）
    stride=10,          # 滑动窗口步长
    train_ratio=0.8,    # 训练集比例
    val_ratio=0.1,      # 验证集比例（测试集 = 1 - train - val）
    output_dir="processed_data",
    min_trajectory_len=100,  # 过滤掉过短的轨迹
):
    """
    处理CSV数据为滑动窗口格式。

    每个样本:
      - input:  (input_len, 2)  -> 前60个时间步的 [经度, 纬度]
      - target: (pred_len, 2)   -> 后10个时间步的 [经度, 纬度]
    """

    start_time = time.time()
    print("=" * 60)
    print("开始数据预处理")
    print("=" * 60)

    # ========== 1. 加载CSV ==========
    print(f"\n[1/5] 加载CSV: {csv_path}")
    df = pd.read_csv(csv_path)
    print(f"  总行数: {len(df):,}")
    print(f"  列名: {list(df.columns)}")
    print(f"  船只数量: {df['UID'].nunique()}")

    # 解析时间
    df["Time"] = pd.to_datetime(df["Time"])

    # ========== 2. 计算归一化统计量 ==========
    print("\n[2/5] 计算归一化统计量")
    lon_mean = df["Longitude"].mean()
    lon_std = df["Longitude"].std()
    lat_mean = df["Latitude"].mean()
    lat_std = df["Latitude"].std()

    norm_stats = {
        "lon_mean": float(lon_mean),
        "lon_std": float(lon_std),
        "lat_mean": float(lat_mean),
        "lat_std": float(lat_std),
        "input_len": input_len,
        "pred_len": pred_len,
    }
    print(f"  经度: mean={lon_mean:.6f}, std={lon_std:.6f}")
    print(f"  纬度: mean={lat_mean:.6f}, std={lat_std:.6f}")

    # 归一化
    df["Longitude"] = (df["Longitude"] - lon_mean) / lon_std
    df["Latitude"] = (df["Latitude"] - lat_mean) / lat_std

    # ========== 3. 按船只分组，创建滑动窗口 ==========
    print(f"\n[3/5] 按船只分组并创建滑动窗口 (input={input_len}, pred={pred_len}, stride={stride})")
    window_len = input_len + pred_len
    all_inputs = []
    all_targets = []

    grouped = df.groupby("UID")
    ship_count = 0
    skipped_count = 0

    for uid, group in grouped:
        # 按时间排序
        group = group.sort_values("Time").reset_index(drop=True)

        # 过滤过短的轨迹
        if len(group) < max(window_len, min_trajectory_len):
            skipped_count += 1
            continue

        ship_count += 1
        coords = group[["Longitude", "Latitude"]].values.astype(np.float32)  # (T, 2)

        # 滑动窗口
        num_windows = (len(coords) - window_len) // stride + 1
        for i in range(num_windows):
            start = i * stride
            window = coords[start : start + window_len]
            inp = window[:input_len]   # (input_len, 2)
            tgt = window[input_len:]   # (pred_len, 2)
            all_inputs.append(inp)
            all_targets.append(tgt)

        if ship_count % 50 == 0:
            print(f"  已处理 {ship_count} 艘船, 累计样本: {len(all_inputs):,}")

    print(f"  有效船只: {ship_count}, 跳过(过短): {skipped_count}")

    all_inputs = np.array(all_inputs, dtype=np.float32)
    all_targets = np.array(all_targets, dtype=np.float32)
    print(f"  总样本数: {len(all_inputs):,}")
    print(f"  输入形状: {all_inputs.shape}  (样本数, {input_len}, 2)")
    print(f"  目标形状: {all_targets.shape}  (样本数, {pred_len}, 2)")

    # ========== 4. 打乱并划分数据集 ==========
    print(f"\n[4/5] 划分数据集 (train={train_ratio}, val={val_ratio}, test={1-train_ratio-val_ratio})")
    np.random.seed(42)
    indices = np.random.permutation(len(all_inputs))
    all_inputs = all_inputs[indices]
    all_targets = all_targets[indices]

    n = len(all_inputs)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    splits = {
        "train": (all_inputs[:n_train], all_targets[:n_train]),
        "val": (all_inputs[n_train : n_train + n_val], all_targets[n_train : n_train + n_val]),
        "test": (all_inputs[n_train + n_val :], all_targets[n_train + n_val :]),
    }

    for name, (inp, tgt) in splits.items():
        print(f"  {name}: {len(inp):,} 样本")

    # ========== 5. 保存 ==========
    print(f"\n[5/5] 保存到 {output_dir}/")
    os.makedirs(output_dir, exist_ok=True)

    for name, (inp, tgt) in splits.items():
        save_path = os.path.join(output_dir, f"{name}.pt")
        torch.save(
            {"inputs": torch.from_numpy(inp), "targets": torch.from_numpy(tgt)},
            save_path,
        )
        print(f"  保存: {save_path} ({len(inp):,} 样本)")

    stats_path = os.path.join(output_dir, "norm_stats.json")
    with open(stats_path, "w") as f:
        json.dump(norm_stats, f, indent=2, ensure_ascii=False)
    print(f"  保存: {stats_path}")

    elapsed = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"数据预处理完成! 耗时: {elapsed:.1f}s")
    print(f"{'='*60}")


if __name__ == "__main__":
    process_data()
