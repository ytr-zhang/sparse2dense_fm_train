# Flow Matching V4 Training Status

## 🚀 Training Started

**Start Time**: 2026-03-12 01:02
**Status**: ✅ RUNNING
**PID**: 2213163
**Estimated Duration**: 15-20 hours (800 epochs)

## 📋 Configuration

```yaml
Model: Flow Matching V4 (OmniXtreme-inspired)
Architecture: Same as V1 (3-layer MLP [512, 512, 512])
Parameters: ~3.5M

Training:
  Epochs: 800
  Batch Size: 512
  Learning Rate: 3e-4
  Scheduler: CosineAnnealingLR (T_max = 100 epochs)

Data:
  Train Samples: ~270k
  Val Samples: ~30k
  Input Dim: 155 (25 command + 2×65 history)
  Output Dim: 650 (10×65 future frames)

Save Path: checkpoints/v4/
Checkpoints: Every 50 epochs + best model
```

## 🔬 Key Improvements Over V1

### 1. Beta Distribution Time Sampling
- **V1**: Uniform t ~ U(0, 1)
- **V4**: Beta t ~ Beta(2, 2)
- **Benefit**: Focus training on middle timesteps, improve stability

### 2. Power-Safety Regularization (Weight: 0.05)
```python
# Penalize excessive negative power (regenerative braking)
power = velocity * acceleration
excessive_neg_power = ReLU(-power - threshold_95th)
loss += 0.05 * excessive_neg_power²
```
- **Source**: OmniXtreme Equation 3
- **Benefit**: Prevent hardware-damaging transient braking

### 3. Velocity-Aware Constraints (Weight: 0.02)
```python
# Dynamic acceleration limit based on velocity
max_acc = 1.0 - 0.25 * clamp(velocity/2.0, 0, 1)
excessive_acc = ReLU(acceleration - max_acc)
loss += 0.02 * excessive_acc²
```
- **Source**: OmniXtreme Equations 4-5
- **Benefit**: Physics-based constraints, not statistical smoothness

## 📊 Expected Results

| Metric | V1@800 | V4@800 Expected | Improvement |
|--------|--------|-----------------|-------------|
| Val Loss | 0.473 | 0.47-0.50 | ≈ Same |
| Train Loss | 0.684 | 0.68-0.72 | ≈ Same |
| Mean Frame Change | 0.251 | ~0.25 | ≈ Same |
| Max Frame Change | 5.836 | <5.0 | ✅ Reduced |
| Mean Acceleration | 0.196 | ~0.20 | ≈ Same |
| Max Acceleration | 3.583 | <3.0 | ✅ Reduced |
| Trajectory Std | 0.679 | ~0.68 | ≈ Same |

**Key Insight**: V4 should match V1's accuracy while reducing extreme outliers.

## 🎯 Success Criteria

### ✅ Success (Use V4)
- Val loss ≤ 0.50
- Mean change ≈ 0.25 (not over-smoothed)
- Max change < 5.0 (reduced outliers)
- Physically safer for robot execution

### ⚠️ Acceptable (Either V1 or V4)
- Val loss ≈ 0.50-0.52
- Similar metrics to V1
- V4 slightly safer due to constraints

### ❌ Failure (Use V1)
- Val loss > 0.55
- Over-smoothed (mean change > 0.30)
- Lost dynamics like V2/V3

## 📈 Monitoring

### Quick Check
```bash
bash monitor_v4_training.sh
```

### Continuous Monitoring
```bash
# Auto-refresh every 30 seconds
watch -n 30 bash monitor_v4_training.sh

# Or tail the log
tail -f training_v4.log
```

### Check Checkpoints
```bash
# List all checkpoints
ls -lht checkpoints/v4/

# Check latest
ls -t checkpoints/v4/checkpoint_epoch_*.pt | head -1
```

## 🔄 Training Timeline

| Epoch | Time | Checkpoint | Notes |
|-------|------|------------|-------|
| 50 | ~1h | ✓ | First checkpoint |
| 100 | ~2h | ✓ | |
| 200 | ~4h | ✓ | Compare with V1@200 |
| 400 | ~8h | ✓ | Mid-training check |
| 600 | ~12h | ✓ | |
| 800 | ~16h | ✓ | Final model |

## 📝 Post-Training Evaluation

### Step 1: Compare with V1@800
```bash
python compare_v1_v2.py \
    checkpoints/v4/checkpoint_epoch_800.pt \
    checkpoints/checkpoint_epoch_800.pt
```

### Step 2: Analyze Results
Look for:
- Val loss comparison
- Smoothness metrics (mean/max frame change)
- Acceleration metrics
- Trajectory stability

### Step 3: Decision
- **If V4 ≥ V1**: Use V4 as final model ✅
- **If V4 ≈ V1**: Either works, V4 is safer ✅
- **If V4 < V1**: Investigate, may need weight tuning

## 🔧 Troubleshooting

### If Val Loss Too High (>0.55)
**Cause**: Constraints too strong
**Fix**: Reduce weights
```python
loss = fm_loss + 0.02 * power_loss + 0.01 * velocity_loss
```

### If Over-Smoothed (Mean Change >0.30)
**Cause**: Penalizing too many samples
**Fix**: Increase threshold percentile
```python
threshold = torch.quantile(target_power, 0.98)  # 95 → 98
```

### If Similar to V1
**Expected**: This is good! V4 should match V1's accuracy
**Check**: Look at max values to see if outliers reduced

## 📚 References

1. **OmniXtreme Paper**
   - Title: "Breaking the Generality Barrier in High-Dynamic Humanoid Control"
   - arXiv: 2602.23843
   - URL: https://extreme-humanoid.github.io/

2. **Key Concepts Applied**
   - Beta Distribution Sampling (Algorithm 1, line 14)
   - Power-Safety Regularization (Equation 3, Table I)
   - Torque-Speed Constraints (Equations 4-5)
   - Aggressive Domain Randomization (Table I)

3. **Implementation Files**
   - Training: `src/sparse2dense/scripts/flow_matching_train_v4.py`
   - Design Doc: `V4_DESIGN.md`
   - Monitor: `monitor_v4_training.sh`

## 🎓 Lessons Learned

### Why V2/V3 Failed
- **V2**: MSE smoothness penalty → over-smoothed all changes
- **V3**: Fixed thresholds → too restrictive, couldn't learn
- **Root Cause**: Statistical constraints, not physics-based

### Why V4 Should Work
- **Physics-Based**: Constraints reflect real hardware limits
- **Selective**: Only penalizes outliers (>95th percentile)
- **Adaptive**: Thresholds computed from training data
- **Proven**: OmniXtreme validated on real robots

### Key Insight
> "Don't penalize all large changes. Penalize only physically infeasible changes."

## 🚀 Next Steps After Training

1. **Immediate**: Compare V4@800 vs V1@800
2. **If Good**: Test with real VLA commands
3. **If Excellent**: Deploy to robot hardware
4. **Future**: Consider Stage 2 (Residual Post-training)

## 📊 Current Status

```
Status: ✅ RUNNING
PID: 2213163
Runtime: 37+ minutes
Progress: Initializing / Epoch 1
ETA: ~15-20 hours
```

---

**Last Updated**: 2026-03-12 01:40
**Next Check**: Monitor every 1-2 hours for first checkpoint
