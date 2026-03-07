"""
数据预处理脚本
将原始CSV轨迹数据处理为适合Transformer模型输入的滑动窗口格式。

策略: 相对偏移 + Z-score归一化
  1. 时间间隔检测: 相邻点时间差超过阈值则断开轨迹，避免"瞬移"样本
  2. 相对偏移: 每个窗口以输入序列最后一个点为参考原点，计算偏移量
  3. Z-score归一化: 对偏移量做标准化，使数值在神经网络友好的区间

用法:
    python data_processing.py

输出:
    processed_data/train.pt   - 训练集 (inputs, targets, origins)
    processed_data/val.pt     - 验证集 (inputs, targets, origins)
    processed_data/test.pt    - 测试集 (inputs, targets, origins)
    processed_data/norm_stats.json - 偏移量归一化统计量（用于反归一化）
"""

import pandas as pd
import numpy as np
import torch
import os
import json
import time


def process_data(
    csv_path="datasets/radar_data_20260110.csv",
    input_len=60,           # 输入序列长度（前60个点）
    pred_len=10,            # 预测序列长度（后10个点）
    stride=10,              # 滑动窗口步长
    train_ratio=0.8,        # 训练集比例
    val_ratio=0.1,          # 验证集比例（测试集 = 1 - train - val）
    output_dir="processed_data",
    min_segment_len=100,    # 过滤掉过短的连续片段
    max_time_gap_seconds=300,  # 相邻点最大允许时间间隔（秒），超过则断开
):
    """
    处理CSV数据为滑动窗口格式（相对偏移 + Z-score归一化）。

    每个样本:
      - input:  (input_len, 2)  -> 前60个时间步的归一化偏移量 [Δ经度, Δ纬度]
      - target: (pred_len, 2)   -> 后10个时间步的归一化偏移量 [Δ经度, Δ纬度]
      - origin: (2,)            -> 参考原点的绝对经纬度（用于还原真实坐标）
    """

    start_time = time.time()
    print("=" * 60)
    print("开始数据预处理（相对偏移 + Z-score归一化）")
    print("=" * 60)

    # ========== 1. 加载CSV ==========
    print(f"\n[1/6] 加载CSV: {csv_path}")
    df = pd.read_csv(csv_path)
    print(f"  总行数: {len(df):,}")
    print(f"  列名: {list(df.columns)}")
    print(f"  船只数量: {df['UID'].nunique()}")

    # 解析时间
    df["Time"] = pd.to_datetime(df["Time"])

    # 打印经纬度范围，帮助理解数据分布
    print(f"  经度范围: [{df['Longitude'].min():.6f}, {df['Longitude'].max():.6f}]")
    print(f"  纬度范围: [{df['Latitude'].min():.6f}, {df['Latitude'].max():.6f}]")

    # ========== 2. 按船只分组，按时间间隔分割轨迹，创建滑动窗口 ==========
    print(f"\n[2/6] 按船只分组 → 时间间隔分割(gap>{max_time_gap_seconds}s) → 滑动窗口")
    print(f"       (input={input_len}, pred={pred_len}, stride={stride})")

    window_len = input_len + pred_len
    all_inputs = []     # 存储偏移量（未归一化）
    all_targets = []    # 存储偏移量（未归一化）
    all_origins = []    # 存储绝对坐标参考原点

    grouped = df.groupby("UID")
    ship_count = 0
    segment_count = 0
    skipped_short = 0

    for uid, group in grouped:
        # 按时间排序
        group = group.sort_values("Time").reset_index(drop=True)
        ship_count += 1

        # 计算相邻点的时间差（秒）
        time_diffs = group["Time"].diff().dt.total_seconds()

        # 找出时间间隔过大的断点位置
        gap_mask = time_diffs > max_time_gap_seconds
        gap_indices = gap_mask[gap_mask].index.tolist()

        # 按断点分割成多段连续轨迹
        # 例如 gap_indices=[50, 120] → 片段: [0,50), [50,120), [120,N)
        segment_breaks = [0] + gap_indices + [len(group)]

        for seg_idx in range(len(segment_breaks) - 1):
            seg_start = segment_breaks[seg_idx]
            seg_end = segment_breaks[seg_idx + 1]
            seg_len = seg_end - seg_start

            # 跳过过短的片段
            if seg_len < max(window_len, min_segment_len):
                skipped_short += 1
                continue

            segment_count += 1
            coords = group.iloc[seg_start:seg_end][["Longitude", "Latitude"]].values.astype(np.float32)

            # 滑动窗口
            num_windows = (len(coords) - window_len) // stride + 1
            for i in range(num_windows):
                start = i * stride
                window = coords[start : start + window_len]

                # 参考原点 = 输入序列的最后一个点（绝对坐标）
                origin = window[input_len - 1].copy()  # (2,)

                # 计算相对偏移: 所有点相对于参考原点的位移
                window_offset = window - origin

                inp = window_offset[:input_len]     # (input_len, 2)
                tgt = window_offset[input_len:]     # (pred_len, 2)

                all_inputs.append(inp)
                all_targets.append(tgt)
                all_origins.append(origin)

        if ship_count % 50 == 0:
            print(f"  已处理 {ship_count} 艘船, 连续片段: {segment_count}, 累计样本: {len(all_inputs):,}")

    print(f"  总船只: {ship_count}, 连续片段: {segment_count}, 跳过(过短): {skipped_short}")

    all_inputs = np.array(all_inputs, dtype=np.float32)
    all_targets = np.array(all_targets, dtype=np.float32)
    all_origins = np.array(all_origins, dtype=np.float32)

    print(f"  总样本数: {len(all_inputs):,}")
    print(f"  输入形状: {all_inputs.shape}  (样本数, {input_len}, 2)")
    print(f"  目标形状: {all_targets.shape}  (样本数, {pred_len}, 2)")
    print(f"  原点形状: {all_origins.shape}  (样本数, 2)")

    # ========== 3. 计算偏移量的 Z-score 统计量 ==========
    print("\n[3/6] 计算偏移量的Z-score统计量")

    # 合并所有偏移数据来计算统计量（输入+目标一起算，保证同一尺度）
    all_offsets = np.concatenate([
        all_inputs.reshape(-1, 2),
        all_targets.reshape(-1, 2),
    ], axis=0)

    offset_mean = all_offsets.mean(axis=0)  # (2,)
    offset_std = all_offsets.std(axis=0)    # (2,)

    # 防止除以0（如果所有船都静止不动的极端情况）
    offset_std = np.where(offset_std < 1e-8, 1e-8, offset_std)

    norm_stats = {
        "offset_lon_mean": float(offset_mean[0]),
        "offset_lon_std": float(offset_std[0]),
        "offset_lat_mean": float(offset_mean[1]),
        "offset_lat_std": float(offset_std[1]),
        "input_len": input_len,
        "pred_len": pred_len,
    }

    print(f"  偏移量经度: mean={offset_mean[0]:.8f}, std={offset_std[0]:.8f}")
    print(f"  偏移量纬度: mean={offset_mean[1]:.8f}, std={offset_std[1]:.8f}")

    # ========== 4. Z-score 归一化 ==========
    print("\n[4/6] 对偏移量进行Z-score归一化")
    all_inputs = (all_inputs - offset_mean) / offset_std
    all_targets = (all_targets - offset_mean) / offset_std

    print(f"  归一化后输入范围: [{all_inputs.min():.4f}, {all_inputs.max():.4f}]")
    print(f"  归一化后目标范围: [{all_targets.min():.4f}, {all_targets.max():.4f}]")

    # ========== 5. 打乱并划分数据集 ==========
    print(f"\n[5/6] 划分数据集 (train={train_ratio}, val={val_ratio}, test={1-train_ratio-val_ratio:.1f})")
    np.random.seed(42)
    indices = np.random.permutation(len(all_inputs))
    all_inputs = all_inputs[indices]
    all_targets = all_targets[indices]
    all_origins = all_origins[indices]

    n = len(all_inputs)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    splits = {
        "train": {
            "inputs": all_inputs[:n_train],
            "targets": all_targets[:n_train],
            "origins": all_origins[:n_train],
        },
        "val": {
            "inputs": all_inputs[n_train : n_train + n_val],
            "targets": all_targets[n_train : n_train + n_val],
            "origins": all_origins[n_train : n_train + n_val],
        },
        "test": {
            "inputs": all_inputs[n_train + n_val :],
            "targets": all_targets[n_train + n_val :],
            "origins": all_origins[n_train + n_val :],
        },
    }

    for name, data in splits.items():
        print(f"  {name}: {len(data['inputs']):,} 样本")

    # ========== 6. 保存 ==========
    print(f"\n[6/6] 保存到 {output_dir}/")
    os.makedirs(output_dir, exist_ok=True)

    for name, data in splits.items():
        save_path = os.path.join(output_dir, f"{name}.pt")
        torch.save(
            {
                "inputs": torch.from_numpy(data["inputs"]),
                "targets": torch.from_numpy(data["targets"]),
                "origins": torch.from_numpy(data["origins"]),
            },
            save_path,
        )
        print(f"  保存: {save_path} ({len(data['inputs']):,} 样本)")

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
