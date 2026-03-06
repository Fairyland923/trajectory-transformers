"""
预测与可视化脚本 - 加载训练好的模型进行预测并绘制结果。

用法:
    训练完成后运行:  python predict.py

输出:
    prediction_results/ 目录下的可视化图片和指标
"""

import os
import json
import numpy as np
import torch
import matplotlib.pyplot as plt

# 设置中文字体，解决 matplotlib 警告和中文乱码
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

from torch.utils.data import DataLoader

from model import TrajectoryTransformerConfig, TrajectoryTransformerModel


# ============================================================
# 配置
# ============================================================
MODEL_DIR = "./best_model"
DATA_DIR = "processed_data"
OUTPUT_DIR = "prediction_results"
NUM_VISUALIZE = 8  # 可视化样本数量
BATCH_SIZE = 128


def denormalize(data, lon_mean, lon_std, lat_mean, lat_std):
    """将归一化数据还原为真实经纬度。

    Args:
        data: numpy array, shape (..., 2)，最后一维是[经度, 纬度]
    """
    result = data.copy()
    result[..., 0] = data[..., 0] * lon_std + lon_mean
    result[..., 1] = data[..., 1] * lat_std + lat_mean
    return result


def main():
    print("=" * 60)
    print("轨迹预测 - 推理与可视化")
    print("=" * 60)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ----- 1. 加载归一化统计量 -----
    stats_path = os.path.join(DATA_DIR, "norm_stats.json")
    with open(stats_path, "r") as f:
        norm_stats = json.load(f)
    print(f"\n归一化统计量: {norm_stats}")

    # ----- 2. 加载模型 -----
    print(f"\n加载模型: {MODEL_DIR}")
    config = TrajectoryTransformerConfig.from_pretrained(MODEL_DIR)
    model = TrajectoryTransformerModel.from_pretrained(MODEL_DIR)
    model.eval()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    print(f"  设备: {device}")
    print(f"  模型参数: {sum(p.numel() for p in model.parameters()):,}")

    # ----- 3. 加载测试数据 -----
    print("\n加载测试数据...")
    test_data = torch.load(os.path.join(DATA_DIR, "test.pt"), weights_only=True)
    test_inputs = test_data["inputs"]   # (N, input_len, 2)
    test_targets = test_data["targets"] # (N, pred_len, 2)
    print(f"  测试样本数: {len(test_inputs)}")

    # ----- 4. 批量预测 -----
    print("\n开始预测...")
    all_predictions = []

    with torch.no_grad():
        for i in range(0, len(test_inputs), BATCH_SIZE):
            batch_input = test_inputs[i : i + BATCH_SIZE].to(device)
            outputs = model(input_values=batch_input)
            preds = outputs.logits.cpu().numpy()
            all_predictions.append(preds)

    all_predictions = np.concatenate(all_predictions, axis=0)  # (N, pred_len, 2)
    test_targets_np = test_targets.numpy()
    test_inputs_np = test_inputs.numpy()

    print(f"  预测完成: {all_predictions.shape}")

    # ----- 5. 计算指标 -----
    print("\n" + "-" * 40)
    print("测试集评估指标 (归一化空间)")
    print("-" * 40)

    mse = np.mean((all_predictions - test_targets_np) ** 2)
    mae = np.mean(np.abs(all_predictions - test_targets_np))
    rmse = np.sqrt(mse)

    print(f"  MSE:  {mse:.6f}")
    print(f"  MAE:  {mae:.6f}")
    print(f"  RMSE: {rmse:.6f}")

    # 反归一化后计算指标
    pred_real = denormalize(all_predictions, **{k: norm_stats[k] for k in ["lon_mean", "lon_std", "lat_mean", "lat_std"]})
    target_real = denormalize(test_targets_np, **{k: norm_stats[k] for k in ["lon_mean", "lon_std", "lat_mean", "lat_std"]})

    mse_real = np.mean((pred_real - target_real) ** 2)
    mae_real = np.mean(np.abs(pred_real - target_real))

    print(f"\n测试集评估指标 (真实经纬度)")
    print(f"  MSE:  {mse_real:.10f}")
    print(f"  MAE:  {mae_real:.8f}")

    # 逐步误差
    print(f"\n逐时间步MAE (真实经纬度):")
    for t in range(config.pred_len):
        step_mae = np.mean(np.abs(pred_real[:, t, :] - target_real[:, t, :]))
        print(f"  Step {t+1:2d}: MAE = {step_mae:.8f}")

    # ----- 6. 可视化 -----
    print(f"\n绘制 {NUM_VISUALIZE} 个可视化样本...")

    # 随机选择样本
    np.random.seed(0)
    vis_indices = np.random.choice(len(test_inputs), NUM_VISUALIZE, replace=False)

    fig, axes = plt.subplots(2, NUM_VISUALIZE // 2, figsize=(5 * (NUM_VISUALIZE // 2), 10))
    axes = axes.flatten()

    for plot_idx, sample_idx in enumerate(vis_indices):
        ax = axes[plot_idx]

        # 获取数据（反归一化）
        inp = denormalize(
            test_inputs_np[sample_idx],
            **{k: norm_stats[k] for k in ["lon_mean", "lon_std", "lat_mean", "lat_std"]},
        )
        tgt = denormalize(
            test_targets_np[sample_idx],
            **{k: norm_stats[k] for k in ["lon_mean", "lon_std", "lat_mean", "lat_std"]},
        )
        pred = denormalize(
            all_predictions[sample_idx],
            **{k: norm_stats[k] for k in ["lon_mean", "lon_std", "lat_mean", "lat_std"]},
        )

        # 绘制: 经度 vs 纬度
        ax.plot(inp[:, 0], inp[:, 1], "b.-", label="输入轨迹", alpha=0.6, markersize=2)
        ax.plot(tgt[:, 0], tgt[:, 1], "g.-", label="真实轨迹", linewidth=2, markersize=4)
        ax.plot(pred[:, 0], pred[:, 1], "r.--", label="预测轨迹", linewidth=2, markersize=4)

        # 连接输入和目标/预测的首尾
        ax.plot(
            [inp[-1, 0], tgt[0, 0]], [inp[-1, 1], tgt[0, 1]],
            "g-", alpha=0.3, linewidth=1,
        )
        ax.plot(
            [inp[-1, 0], pred[0, 0]], [inp[-1, 1], pred[0, 1]],
            "r--", alpha=0.3, linewidth=1,
        )

        ax.set_title(f"样本 #{sample_idx}", fontsize=10)
        ax.set_xlabel("经度")
        ax.set_ylabel("纬度")
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    plt.suptitle("轨迹预测结果可视化", fontsize=14, fontweight="bold")
    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, "prediction_visualization.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  可视化已保存: {save_path}")

    # ----- 7. 保存指标 -----
    metrics = {
        "normalized": {"mse": float(mse), "mae": float(mae), "rmse": float(rmse)},
        "real_coords": {"mse": float(mse_real), "mae": float(mae_real)},
        "num_test_samples": len(test_inputs),
    }
    metrics_path = os.path.join(OUTPUT_DIR, "test_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(f"  指标已保存: {metrics_path}")

    print(f"\n{'='*60}")
    print("推理完成!")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
