# 🚢 轨迹预测 Transformer 项目说明

## 项目结构

```
trajectory-transformers/
├── datasets/
│   └── radar_data_20260110.csv    # 原始雷达轨迹数据
├── data_processing.py              # Step 1: 数据预处理
├── model.py                        # 模型定义 (HuggingFace兼容)
├── train.py                        # Step 2: 训练
├── predict.py                      # Step 3: 推理与可视化
└── requirements.txt                # 依赖
```

## 快速开始

### Step 1: 安装依赖
```bash
pip install -r requirements.txt
```

### Step 2: 数据预处理
```bash
python data_processing.py
```
> 读取CSV → 按船只UID分组 → 时间排序 → 按时间间隔分割连续片段 → 滑动窗口(60+10) → 相对偏移(零点化) → Z-score归一化 → 划分train/val/test → 保存为.pt

### Step 3: 训练模型
```bash
python train.py
```
> 使用HuggingFace Trainer训练，自动评估、保存最佳模型到 `./best_model`

### Step 4: 推理与可视化
```bash
python predict.py
```
> 加载最佳模型 → 测试集推理 → 计算MSE/MAE → 绘制轨迹对比图

---

## 模型架构

```
输入 (batch, 60, 2) [归一化偏移量 Δ经度, Δ纬度]
    ↓ Linear(2 → 64)
    ↓ 正弦位置编码
    ↓ TransformerEncoder × 3层 (d_model=64, nhead=4)
    ↓ 平均池化 → (batch, 64)
    ↓ MLP → (batch, 10×2)
    ↓ Reshape
输出 (batch, 10, 2) [归一化偏移量 Δ经度, Δ纬度]
还原: 反Z-score → 加回参考原点 → 绝对经纬度
```

## 关键超参数 (在 [train.py](file:///c:/Users/fairyland/Desktop/trajectory-transformers/train.py) 顶部修改)

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `D_MODEL` | 64 | Transformer隐藏维度 |
| `NHEAD` | 4 | 注意力头数 |
| `NUM_ENCODER_LAYERS` | 3 | Encoder层数 |
| `DIM_FEEDFORWARD` | 256 | FFN维度 |
| `INPUT_LEN` | 60 | 输入序列长度 |
| `PRED_LEN` | 10 | 预测序列长度 |
| `NUM_EPOCHS` | 20 | 训练轮数 |
| `BATCH_SIZE` | 64 | 批大小 |
| `LEARNING_RATE` | 1e-3 | 学习率 |

> [!TIP]
> 如果GPU显存不足，可以减小 `BATCH_SIZE` 或 `D_MODEL`。
> 如果欠拟合，可以增大 `D_MODEL`、`NUM_ENCODER_LAYERS` 或 `NUM_EPOCHS`。
