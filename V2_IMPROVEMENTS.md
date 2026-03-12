#
 Flow Matching V2 - Smoothness Improvements

## 概述

V2版本在原始Flow Matching基础上添加了**平滑性正则化**，使生成的轨迹更适合实时部署。

## 主要改进

### 1. 帧间平滑性损失 (Frame-to-Frame Smoothness)

```python
# 惩罚相邻帧之间的大跳变
target_diff = target_frames[:, 1:, :] - target_frames[:, :-1, :]
pred_diff = pred_frames[:, 1:, :] - pred_frames[:, :-1, :]
smoothness_loss = F.mse_loss(pred_diff, target_diff)
```

**作用**: 确保预测的轨迹在帧与帧之间变化平滑，避免突变。

### 2. 加速度平滑性损失 (Acceleration Smoothness)

```python
# 惩罚加速度的突变（二阶导数）
target_accel = target_diff[:, 1:, :] - target_diff[:, :-1, :]
pred_accel = pred_diff[:, 1:, :] - pred_diff[:, :-1, :]
accel_loss = F.mse_loss(pred_accel, target_accel)
```

**作用**: 确保速度变化平滑，避免机器人执行时的抖动。

### 3. 总损失函数

```python
loss = fm_loss + 0.1 * smoothness_loss + 0.05 * accel_loss
```

- **fm_loss**: 原始Flow Matching损失（主要）
- **smoothness_loss**: 一阶平滑性（权重0.1）
- **accel_loss**: 二阶平滑性（权重0.05）

## 使用方法

### 训练V2模型

```bash
# 从头训练
python -m src.sparse2dense.scripts.flow_matching_train_v2

# 训练200轮后，checkpoint会保存在 checkpoints/
```

### 对比V1和V2

| 指标 | V1 (原始) | V2 (平滑) | 改进 |
|------|-----------|-----------|------|
| Flow Matching Loss | 基准 | 相同 | - |
| 帧间变化平滑度 | 无约束 | 有约束 | ✅ |
| 加速度平滑度 | 无约束 | 有约束 | ✅ |
| 实时部署稳定性 | 一般 | 更好 | ✅ |

## 预期效果

### V1的问题
- 长期rollout时可能出现突变（测试中Step 80的std突增）
- 帧间变化不够平滑（max change 4.08）

### V2的改进
- 更平滑的帧间过渡
- 更稳定的长期rollout
- 更适合重叠预测策略

## 训练建议

1. **先训练V2模型200轮**
   ```bash
   python -m src.sparse2dense.scripts.flow_matching_train_v2
   ```

2. **评估平滑性**
   ```bash
   python -m src.sparse2dense.scripts.test_realtime_inference
   # 检查 mean frame-to-frame change 是否降低
   ```

3. **对比V1和V2**
   - V1 checkpoint: `checkpoints/checkpoint_epoch_800.pt`
   - V2 checkpoint: `checkpoints_v2/checkpoint_epoch_200.pt`
   - 对比帧间变化和长期稳定性

## 超参数调整

如果需要更强的平滑性约束：

```python
# 在 train_step 中调整权重
loss = fm_loss + 0.2 * smoothness_loss + 0.1 * accel_loss  # 更强约束
```

如果平滑性过强导致响应变慢：

```python
loss = fm_loss + 0.05 * smoothness_loss + 0.02 * accel_loss  # 更弱约束
```

## 实时部署

V2模型配合重叠预测策略：

```python
predictor = RealtimePredictor(
    model=model_v2,
    chunk_size=10,
    overlap_size=5,  # 每5帧重新预测
    blend_strategy='linear'  # 线性插值混合
)
```

预期效果：
- ✅ 更平滑的轨迹
- ✅ 更少的抖动
- ✅ 更好的VLA集成

## 文件说明

- `flow_matching_train.py` - V1原始版本
- `flow_matching_train_v2.py` - V2平滑版本
- `test_realtime_inference.py` - 实时推理测试（支持重叠预测）
- `evaluate_flow_matching.py` - 离线评估脚本
