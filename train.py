"""
训练脚本 - 使用HuggingFace Trainer训练轨迹预测Transformer模型。

用法:
    1. 先运行 data_processing.py 生成处理后的数据
    2. 运行本脚本:  python train.py

输出:
    results/        - 训练过程中的检查点
    best_model/     - 最佳模型
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import Trainer, TrainingArguments

from model import TrajectoryTransformerConfig, TrajectoryTransformerModel


# ============================================================
# 超参数配置 (在这里修改)
# ============================================================
# 模型参数
INPUT_DIM = 2                # 特征维度 (经度, 纬度)
D_MODEL = 64                 # Transformer 隐藏维度
NHEAD = 4                    # 注意力头数
NUM_ENCODER_LAYERS = 3       # Encoder层数
DIM_FEEDFORWARD = 256        # 前馈网络维度
DROPOUT = 0.1                # Dropout比率
INPUT_LEN = 60               # 输入序列长度
PRED_LEN = 10                # 预测序列长度

# 训练参数
NUM_EPOCHS = 20              # 训练轮数
BATCH_SIZE = 64              # 批大小
LEARNING_RATE = 1e-3         # 学习率
WEIGHT_DECAY = 0.01          # 权重衰减
WARMUP_RATIO = 0.1           # 学习率预热比例

# 路径
DATA_DIR = "processed_data"
OUTPUT_DIR = "./results"
BEST_MODEL_DIR = "./best_model"


# ============================================================
# 数据集
# ============================================================
class TrajectoryDataset(Dataset):
    """轨迹预测数据集。"""

    def __init__(self, data_path: str):
        """
        Args:
            data_path: .pt文件路径，包含 'inputs' 和 'targets' 两个tensor
        """
        data = torch.load(data_path, weights_only=True)
        self.inputs = data["inputs"]    # (N, input_len, 2)
        self.targets = data["targets"]  # (N, pred_len, 2)
        print(f"  加载数据: {data_path} -> {len(self)} 样本")

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        return {
            "input_values": self.inputs[idx],   # (input_len, 2)
            "labels": self.targets[idx],        # (pred_len, 2)
        }


# ============================================================
# 评估指标
# ============================================================
def compute_metrics(eval_pred):
    """计算MSE和MAE指标。"""
    predictions, labels = eval_pred

    # 兼容不同transformers版本的输出格式
    if isinstance(predictions, tuple):
        predictions = predictions[0]

    mse = np.mean((predictions - labels) ** 2)
    mae = np.mean(np.abs(predictions - labels))
    rmse = np.sqrt(mse)

    return {
        "mse": mse,
        "mae": mae,
        "rmse": rmse,
    }


# ============================================================
# 主函数
# ============================================================
def main():
    print("=" * 60)
    print("开始训练轨迹预测Transformer模型")
    print("=" * 60)

    # ----- 1. 创建模型 -----
    print("\n[1/4] 创建模型")
    config = TrajectoryTransformerConfig(
        input_dim=INPUT_DIM,
        d_model=D_MODEL,
        nhead=NHEAD,
        num_encoder_layers=NUM_ENCODER_LAYERS,
        dim_feedforward=DIM_FEEDFORWARD,
        dropout=DROPOUT,
        input_len=INPUT_LEN,
        pred_len=PRED_LEN,
    )
    model = TrajectoryTransformerModel(config)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  总参数量: {total_params:,}")
    print(f"  可训练参数: {trainable_params:,}")
    print(f"  模型配置: d_model={D_MODEL}, nhead={NHEAD}, layers={NUM_ENCODER_LAYERS}")

    # ----- 2. 加载数据 -----
    print("\n[2/4] 加载数据")
    train_dataset = TrajectoryDataset(os.path.join(DATA_DIR, "train.pt"))
    val_dataset = TrajectoryDataset(os.path.join(DATA_DIR, "val.pt"))

    # ----- 3. 配置训练参数 -----
    print("\n[3/4] 配置训练参数")
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE * 2,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        warmup_ratio=WARMUP_RATIO,
        lr_scheduler_type="cosine",

        # 评估与保存策略
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="mse",
        greater_is_better=False,

        # 日志
        logging_dir=os.path.join(OUTPUT_DIR, "logs"),
        logging_steps=50,
        report_to="none",  # 不使用wandb等外部日志

        # 性能优化
        fp16=torch.cuda.is_available(),
        dataloader_num_workers=4,
        save_total_limit=3,  # 最多保留3个检查点

        # 其他
        seed=42,
        remove_unused_columns=False,  # 保留所有列
    )

    print(f"  Epochs: {NUM_EPOCHS}")
    print(f"  Batch Size: {BATCH_SIZE}")
    print(f"  Learning Rate: {LEARNING_RATE}")
    print(f"  FP16: {training_args.fp16}")

    # ----- 4. 训练 -----
    print("\n[4/4] 开始训练")
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
    )

    # 训练
    train_result = trainer.train()

    # 打印训练结果
    print("\n" + "=" * 60)
    print("训练完成!")
    print(f"  训练损失: {train_result.training_loss:.6f}")

    # 在验证集上评估
    eval_result = trainer.evaluate()
    print(f"  验证 MSE:  {eval_result['eval_mse']:.6f}")
    print(f"  验证 MAE:  {eval_result['eval_mae']:.6f}")
    print(f"  验证 RMSE: {eval_result['eval_rmse']:.6f}")

    # 保存最佳模型
    trainer.save_model(BEST_MODEL_DIR)
    print(f"\n最佳模型已保存到: {BEST_MODEL_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
