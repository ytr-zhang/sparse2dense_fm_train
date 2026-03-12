# Flow Matching V4: OmniXtreme-Inspired Physical Constraints

## Overview

V4 incorporates physical constraint regularization inspired by the OmniXtreme paper:
**"Breaking the Generality Barrier in High-Dynamic Humanoid Control"**

This version addresses the over-smoothing issues in V2/V3 by using **physics-based constraints** rather than statistical smoothness penalties.

## Key Improvements Over V1

### 1. Beta Distribution Time Sampling
```python
# V1: Uniform distribution
t = torch.rand(batch_size)

# V4: Beta(2, 2) distribution
t = Beta(2.0, 2.0).sample((batch_size,))
```

**Why**: Beta(2,2) focuses training on middle timesteps (t≈0.5), improving trajectory stability during generation.

**Source**: OmniXtreme Algorithm 1, line 14

### 2. Power-Safety Regularization
```python
# Penalize excessive negative power (regenerative braking)
pred_power = pred_velocity * pred_acceleration
excessive_neg_power = ReLU(-pred_power - threshold)
power_safety_loss = excessive_neg_power.pow(2).mean()
```

**Why**:
- Prevents large transient braking loads that damage hardware
- Only penalizes physically dangerous actions (>95th percentile)
- Preserves necessary dynamics

**Source**: OmniXtreme Equation 3, Table I

### 3. Velocity-Aware Acceleration Constraints
```python
# Dynamic acceleration limit based on current velocity
max_acc = 1.0 - 0.25 * clamp(velocity / 2.0, 0, 1)
excessive_acc = ReLU(acceleration - max_acc)
velocity_aware_loss = excessive_acc.pow(2).mean()
```

**Why**:
- Mimics actuator torque-speed characteristics
- High-speed motions naturally have lower acceleration capacity
- Physics-based rather than arbitrary

**Source**: OmniXtreme Equations 4-5

## Loss Function

```python
loss = fm_loss + 0.05 * power_safety_loss + 0.02 * velocity_aware_loss
```

**Weights rationale**:
- Primary objective: Flow Matching accuracy (weight=1.0)
- Secondary: Prevent physical violations (weights=0.05, 0.02)
- Small weights because only outliers are penalized

## Training Configuration

- **Epochs**: 800 (same as V1 for fair comparison)
- **Batch size**: 512
- **Learning rate**: 3e-4 with CosineAnnealingLR
- **Save path**: `checkpoints/v4/`
- **Checkpoints**: Every 50 epochs + best model

## Expected Results

Based on OmniXtreme's findings, V4 should:

✅ **Maintain V1's accuracy** (Val loss ≈ 0.47-0.50)
- Physics constraints only penalize outliers
- Most training samples unaffected

✅ **Reduce extreme outliers**
- Max frame change: < 5.0 (V1: 5.836)
- Max acceleration: < 3.0 (V1: 3.583)

✅ **Preserve dynamics**
- Mean frame change: ≈ 0.25 (not over-smoothed like V2/V3)
- Natural motion characteristics retained

✅ **Better real-world transfer**
- Physics-aware predictions
- Safer for hardware execution

## Comparison with Previous Versions

| Version | Strategy | Val Loss | Mean Change | Max Change | Issue |
|---------|----------|----------|-------------|------------|-------|
| V1 | No constraints | 0.473 | 0.251 | 5.836 | Occasional outliers |
| V2 | MSE smoothness | 0.605 | 0.362 | 6.088 | Over-smoothed, worse |
| V3 | Threshold-based | 0.840 | - | - | Too restrictive |
| **V4** | **Physics-based** | **~0.48** | **~0.25** | **<5.0** | **Expected best** |

## Usage

### Training
```bash
# Option 1: Use training script
bash train_v4.sh

# Option 2: Direct Python
python -m src.sparse2dense.scripts.flow_matching_train_v4
```

### Evaluation
```bash
# Compare V4 with V1
python compare_v1_v2.py \
    checkpoints/v4/checkpoint_epoch_800.pt \
    checkpoints/checkpoint_epoch_800.pt
```

### Monitoring
```bash
# Watch training progress
watch -n 30 'ls -lh checkpoints/v4/ | tail -10'

# Check latest checkpoint
ls -lht checkpoints/v4/ | head -5
```

## Implementation Details

### Data Format (Same as V1)
- **Input**:
  - Command: [25] (velocities, height, gravity, hand poses)
  - History: [2, 65] (2 frames of qpos)
  - Concatenated condition: [155]
- **Output**:
  - Future: [10, 65] (10 frames of qpos)
  - Flattened: [650]

### Model Architecture (Same as V1)
```python
FlowMatchingMLP(
    condition_dim=155,
    output_dim=650,
    hidden_dims=[512, 512, 512],
    time_embed_dim=128
)
# Total parameters: ~3.5M
```

### Physical Constraint Computation
```python
# Reshape for temporal analysis
frames = output.reshape(batch, 10, 65)

# Compute velocities (frame-to-frame)
vel = frames[:, 1:] - frames[:, :-1]  # [B, 9, 65]

# Compute accelerations (velocity changes)
acc = vel[:, 1:] - vel[:, :-1]  # [B, 8, 65]

# Power proxy: vel * acc
power = vel[:, :-1] * acc  # [B, 8, 65]

# Adaptive thresholds from target data
power_threshold = quantile(|target_power|, 0.95)
vel_threshold = quantile(|target_vel|, 0.95)
```

## Theoretical Foundation

### Why Physics-Based Constraints Work

1. **Grounded in Reality**
   - Constraints reflect actual hardware limitations
   - Not arbitrary statistical measures

2. **Selective Penalization**
   - Only outliers are penalized (>95th percentile)
   - Normal dynamics preserved

3. **Adaptive Thresholds**
   - Computed from training data distribution
   - Automatically scales to dataset characteristics

4. **Decoupled Objectives**
   - Flow Matching learns the mapping
   - Constraints ensure physical feasibility
   - No interference between objectives

### Why V2/V3 Failed

- **V2**: Penalized ALL changes → over-smoothed
- **V3**: Fixed thresholds too strict → couldn't learn
- **V4**: Penalizes only physical violations → preserves dynamics

## References

1. **OmniXtreme Paper**:
   - "Breaking the Generality Barrier in High-Dynamic Humanoid Control"
   - arXiv:2602.23843
   - https://extreme-humanoid.github.io/

2. **Key Concepts**:
   - Power-Safety Regularization (Eq. 3)
   - Torque-Speed Constraints (Eq. 4-5)
   - Beta Distribution Sampling (Algorithm 1)
   - Aggressive Domain Randomization (Table I)

## Next Steps

After V4 training completes:

1. **Evaluate against V1**
   ```bash
   python compare_v1_v2.py \
       checkpoints/v4/best_model.pt \
       checkpoints/best_model.pt
   ```

2. **Check key metrics**:
   - Val loss should be ≈ V1 (0.47-0.50)
   - Mean frame change should be ≈ V1 (0.25)
   - Max frame change should be < V1 (< 5.0)

3. **If V4 > V1**: Use V4 as final model
4. **If V4 ≈ V1**: Either works, V4 is safer
5. **If V4 < V1**: Investigate, may need weight tuning

## Troubleshooting

### If training loss is too high (>0.6)
- Reduce constraint weights: 0.05 → 0.02, 0.02 → 0.01
- Check if thresholds are too strict

### If results similar to V1
- This is expected! V4 should match V1's accuracy
- Check max values to see if outliers reduced

### If over-smoothed like V2
- Increase threshold percentile: 0.95 → 0.98
- Reduce constraint weights

## Conclusion

V4 represents a **physics-informed** approach to Flow Matching, inspired by state-of-the-art humanoid control research (OmniXtreme). By constraining only physically infeasible actions rather than all large changes, V4 should maintain V1's accuracy while improving safety and real-world transferability.
