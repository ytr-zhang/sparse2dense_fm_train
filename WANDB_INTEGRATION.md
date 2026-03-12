# WandB Integration Guide for Flow Matching Training

## Setup

### 1. Install WandB
```bash
pip install wandb
# or
uv pip install wandb
```

### 2. Login
```bash
wandb login
# Enter your API key when prompted
# Account: 2971289230@qq.com
```

### 3. Get API Key
- Visit: https://wandb.ai/settings
- Copy your API key
- Or run: `wandb login` and paste the key

## Usage in Training Scripts

### Basic Integration

```python
import wandb

# Initialize WandB
wandb.init(
    project="flow-matching-sparse2dense",
    name="v4-omnixtreme-800epochs",
    config={
        "model": "FlowMatchingMLP",
        "epochs": 800,
        "batch_size": 512,
        "learning_rate": 3e-4,
        "hidden_dims": [512, 512, 512],
        "time_embed_dim": 128,
        "version": "v4",
        "improvements": [
            "Beta(2,2) time sampling",
            "Power-Safety regularization",
            "Velocity-aware constraints"
        ]
    }
)

# Log metrics during training
for epoch in range(num_epochs):
    train_loss = train_one_epoch()
    val_loss = validate()

    wandb.log({
        "epoch": epoch,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "learning_rate": scheduler.get_last_lr()[0]
    })

# Finish
wandb.finish()
```

### Advanced: Log Detailed Metrics

```python
# In training loop
wandb.log({
    # Basic metrics
    "epoch": epoch,
    "train/loss": train_loss,
    "train/fm_loss": fm_loss,
    "train/power_safety_loss": power_safety_loss,
    "train/velocity_aware_loss": velocity_aware_loss,

    # Validation
    "val/loss": val_loss,

    # Learning rate
    "train/lr": scheduler.get_last_lr()[0],

    # System metrics
    "system/gpu_memory_mb": torch.cuda.memory_allocated() / 1e6,
    "system/gpu_utilization": get_gpu_utilization(),
})

# Log model checkpoints
wandb.save(f"checkpoints/v4/checkpoint_epoch_{epoch}.pt")
```

### Log Evaluation Results

```python
# After evaluation
wandb.log({
    "eval/mean_frame_change": mean_frame_change,
    "eval/max_frame_change": max_frame_change,
    "eval/mean_acceleration": mean_acceleration,
    "eval/max_acceleration": max_acceleration,
    "eval/trajectory_std": trajectory_std,
})

# Log visualizations
wandb.log({
    "eval/trajectory_plot": wandb.Image("visualizations/trajectory.png"),
    "eval/error_curves": wandb.Image("visualizations/error_curves.png"),
})
```

## Benefits

### ✅ No Local Storage
- All logs stored in cloud
- No disk space consumption
- Accessible from anywhere

### ✅ Real-time Monitoring
- View training progress from any device
- Share links with collaborators
- Mobile app available

### ✅ Experiment Comparison
- Compare multiple runs side-by-side
- Track hyperparameter effects
- Visualize trends

### ✅ Automatic Logging
- System metrics (GPU, CPU, memory)
- Git commit hash
- Code version
- Environment info

## Example: Modified V4 Training Script

```python
"""
Flow Matching V4 with WandB Integration
"""
import wandb
import torch
import torch.nn as nn
from pathlib import Path

class FlowMatchingTrainer:
    def __init__(self, model, train_loader, val_loader, lr, device, use_wandb=True):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.use_wandb = use_wandb

        self.optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=len(train_loader) * 100
        )

    def train(self, num_epochs, save_path="checkpoints"):
        Path(save_path).mkdir(parents=True, exist_ok=True)
        best_val_loss = float('inf')

        for epoch in range(num_epochs):
            # Training
            train_metrics = self.train_epoch()

            # Validation
            val_loss = self.validate()

            # Log to WandB
            if self.use_wandb:
                wandb.log({
                    "epoch": epoch,
                    "train/loss": train_metrics['loss'],
                    "train/fm_loss": train_metrics['fm_loss'],
                    "train/power_safety_loss": train_metrics['power_safety_loss'],
                    "train/velocity_aware_loss": train_metrics['velocity_aware_loss'],
                    "val/loss": val_loss,
                    "train/lr": self.scheduler.get_last_lr()[0],
                    "system/gpu_memory_gb": torch.cuda.memory_allocated() / 1e9,
                })

            # Print (minimal, since WandB has everything)
            print(f"Epoch {epoch+1}/{num_epochs}: "
                  f"train_loss={train_metrics['loss']:.4f}, "
                  f"val_loss={val_loss:.4f}")

            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                checkpoint_path = f"{save_path}/best_model.pt"
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'train_loss': train_metrics['loss'],
                    'val_loss': val_loss,
                }, checkpoint_path)

                if self.use_wandb:
                    wandb.save(checkpoint_path)
                    wandb.run.summary["best_val_loss"] = val_loss
                    wandb.run.summary["best_epoch"] = epoch

            # Save periodic checkpoints
            if (epoch + 1) % 50 == 0:
                checkpoint_path = f"{save_path}/checkpoint_epoch_{epoch+1}.pt"
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                }, checkpoint_path)

                if self.use_wandb:
                    wandb.save(checkpoint_path)

def main():
    # Initialize WandB
    wandb.init(
        project="flow-matching-sparse2dense",
        name="v4-omnixtreme-800epochs",
        config={
            "model": "FlowMatchingMLP",
            "version": "v4",
            "epochs": 800,
            "batch_size": 512,
            "learning_rate": 3e-4,
            "hidden_dims": [512, 512, 512],
            "time_embed_dim": 128,
            "history_len": 2,
            "future_len": 10,
            "improvements": {
                "beta_sampling": "Beta(2,2)",
                "power_safety_weight": 0.05,
                "velocity_aware_weight": 0.02,
            },
            "based_on": "OmniXtreme (arXiv:2602.23843)"
        },
        tags=["flow-matching", "omnixtreme", "sparse2dense", "v4"]
    )

    # ... rest of training code ...

    # Train
    trainer = FlowMatchingTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        lr=lr,
        device=device,
        use_wandb=True  # Enable WandB
    )

    trainer.train(num_epochs=800, save_path="checkpoints/v4")

    # Finish WandB run
    wandb.finish()

if __name__ == "__main__":
    main()
```

## Quick Start for Next Training

```bash
# 1. Install WandB (if not already)
uv pip install wandb

# 2. Login (one-time)
wandb login
# Enter API key from https://wandb.ai/settings

# 3. Run training with WandB
python -m src.sparse2dense.scripts.flow_matching_train_v5  # With WandB integrated

# 4. View results
# Visit: https://wandb.ai/your-username/flow-matching-sparse2dense
```

## WandB Dashboard Features

### Real-time Monitoring
- Loss curves (train/val)
- Learning rate schedule
- GPU utilization
- Memory usage

### Experiment Comparison
- Compare V1 vs V4 vs V5
- Overlay loss curves
- Diff hyperparameters

### Artifacts
- Model checkpoints
- Evaluation plots
- Configuration files

### Collaboration
- Share run links
- Add notes and comments
- Tag important runs

## Configuration for Your Account

```python
# In your training script
wandb.init(
    entity="2971289230",  # Your WandB username
    project="flow-matching-sparse2dense",
    name=f"v{version}-{description}",
    config=config_dict,
    tags=["flow-matching", "vla", "sparse2dense"]
)
```

## Disable WandB (for debugging)

```bash
# Temporarily disable
export WANDB_MODE=disabled
python train.py

# Or in code
wandb.init(mode="disabled")
```

## Notes for Current V4 Training

Since V4 is already running without WandB:
- ✅ Let it finish normally
- ✅ Logs are in `training_v4.log` (local)
- ✅ Next version (V5 or future) will use WandB
- ✅ No need to restart V4

## Future: V5 with WandB

When creating V5 or any future version:
1. Copy V4 script
2. Add WandB integration (see example above)
3. Run with `wandb login` first
4. All logs go to cloud automatically
5. No local log files needed

## Summary

**Current V4**: Local logs (training_v4.log)
**Future Versions**: WandB cloud logs
**Your Account**: 2971289230@qq.com
**Benefits**: No disk usage, real-time monitoring, easy comparison

---

**Remember**: Always run `wandb login` before training with WandB enabled!
