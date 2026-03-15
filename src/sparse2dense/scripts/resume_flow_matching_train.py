"""
Resume Flow Matching Training from Checkpoint
Continue training from a saved checkpoint for additional epochs
"""
import numpy as np
import torch
import torch.nn as nn
import sys
from torch.utils.data import DataLoader
from pathlib import Path
from tqdm import tqdm

from src.sparse2dense.scripts.flow_matching_train import (
    ActionChunkDataset,
    FlowMatchingMLP,
)
from src.sparse2dense.motion.motion_process import MotionLoader


def compute_chunk_jitter_metrics(joint_pos: np.ndarray, future_len: int) -> dict:
    """Compute intra-chunk and inter-chunk frame-step stats for GT data."""
    total_frames = int(joint_pos.shape[0])
    if total_frames < 2:
        return None

    step = np.linalg.norm(joint_pos[1:] - joint_pos[:-1], axis=1)
    step_idx = np.arange(total_frames - 1)

    inter_mask = (step_idx % future_len) == (future_len - 1)
    intra_mask = ~inter_mask

    intra = step[intra_mask]
    inter = step[inter_mask]
    eps = 1e-8

    return {
        "total_frames": total_frames,
        "num_boundaries": int(inter_mask.sum()),
        "intra_mean": float(np.mean(intra)),
        "inter_mean": float(np.mean(inter)),
        "inter_over_intra": float(np.mean(inter) / (np.mean(intra) + eps)),
    }


def print_chunk_jitter_report(metrics: dict, title: str):
    if metrics is None:
        print(f"{title}: not enough frames")
        return
    print("-" * 70)
    print(title)
    print(
        f"frames={metrics['total_frames']} boundaries={metrics['num_boundaries']} "
        f"intra={metrics['intra_mean']:.6f} inter={metrics['inter_mean']:.6f} "
        f"inter/intra={metrics['inter_over_intra']:.3f}"
    )


def analyze_dataset_chunk_smoothness(
    data_path: str,
    history_len: int = 2,
    future_len: int = 10,
    max_clips: int = 10,
    max_chunks_per_clip: int = 50,
    frame_offset: int = 0,
):
    """Analyze GT chunk-boundary smoothness from raw dataset motion.

    This simulates chunk playback in non-overlapping windows of `future_len`.
    """
    print("\n" + "=" * 70)
    print("Dataset 10-chunk smoothness diagnostics (GT)")
    print("=" * 70)

    loader = MotionLoader(data_path, device="cpu")
    motion_len = history_len + future_len
    num_total_clips = len(loader.clip_id_head)
    num_eval_clips = min(max_clips, num_total_clips)

    clip_ids = np.linspace(0, num_total_clips - 1, num_eval_clips, dtype=int)
    all_metrics = []

    for cid in clip_ids:
        head = int(loader.clip_id_head[cid].item())
        tail = int(loader.clip_id_tail[cid].item())
        clip_len = tail - head

        max_valid_offset = clip_len - motion_len
        if max_valid_offset < 0:
            continue

        off = min(max(frame_offset, 0), max_valid_offset)
        available = clip_len - off - motion_len + 1
        num_chunks = min(available // future_len, max_chunks_per_clip)
        if num_chunks <= 0:
            continue

        joint_pos_frames = []
        for chunk_i in range(num_chunks):
            start = head + off + chunk_i * future_len
            m_ids = torch.arange(motion_len) + start
            # keep future part only: [history_len : history_len + future_len)
            joint_pos = loader.joint_pos[m_ids][history_len:].cpu().numpy()
            joint_pos_frames.append(joint_pos)

        joint_pos_all = np.concatenate(joint_pos_frames, axis=0)
        metrics = compute_chunk_jitter_metrics(joint_pos_all, future_len=future_len)
        if metrics is not None:
            all_metrics.append(metrics)
            print_chunk_jitter_report(
                metrics,
                title=f"clip={cid} offset={off} chunks={num_chunks}",
            )

    if not all_metrics:
        print("No valid clips/chunks found for diagnostics.")
        return

    intra = np.mean([m["intra_mean"] for m in all_metrics])
    inter = np.mean([m["inter_mean"] for m in all_metrics])
    ratio = np.mean([m["inter_over_intra"] for m in all_metrics])

    print("-" * 70)
    print(
        f"Summary over {len(all_metrics)} clips: "
        f"intra={intra:.6f} inter={inter:.6f} inter/intra={ratio:.3f}"
    )
    print("=" * 70)


class ResumeFlowMatchingTrainer:
    """Trainer that resumes from checkpoint"""

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        start_epoch: int,
        best_val_loss: float,
        device: str = "cuda"
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.start_epoch = start_epoch
        self.best_val_loss = best_val_loss
        self.device = device

        # Create new scheduler for remaining epochs
        # Use warmup restarts for better convergence
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer,
            T_0=len(train_loader) * 50,  # Restart every 50 epochs
            T_mult=1,
            eta_min=1e-6
        )

    def train_step(self, condition: torch.Tensor, target: torch.Tensor) -> float:
        """Single training step"""
        self.model.train()
        condition = condition.to(self.device)
        target = target.to(self.device)

        batch_size = target.shape[0]

        # Sample time uniformly
        t = torch.rand(batch_size, device=self.device)

        # Sample noise
        x_0 = torch.randn_like(target)

        # Linear interpolation
        t_expanded = t[:, None]
        x_t = (1 - t_expanded) * x_0 + t_expanded * target

        # Target velocity
        target_velocity = target - x_0

        # Predict velocity
        pred_velocity = self.model(x_t, t, condition)

        # Flow matching loss
        loss = torch.nn.functional.mse_loss(pred_velocity, target_velocity)

        # Backward
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        self.scheduler.step()

        return loss.item()

    @torch.no_grad()
    def validate(self) -> float:
        """Validation"""
        self.model.eval()
        total_loss = 0.0
        num_batches = 0

        for condition, target in self.val_loader:
            condition = condition.to(self.device)
            target = target.to(self.device)

            batch_size = target.shape[0]
            t = torch.rand(batch_size, device=self.device)
            x_0 = torch.randn_like(target)
            t_expanded = t[:, None]
            x_t = (1 - t_expanded) * x_0 + t_expanded * target
            target_velocity = target - x_0

            pred_velocity = self.model(x_t, t, condition)
            loss = torch.nn.functional.mse_loss(pred_velocity, target_velocity)

            total_loss += loss.item()
            num_batches += 1

        return total_loss / num_batches

    def train(self, total_epochs: int, save_path: str = "checkpoints"):
        """Training loop"""
        Path(save_path).mkdir(parents=True, exist_ok=True)

        print(f"\nResuming training from epoch {self.start_epoch}")
        print(f"Target: epoch {total_epochs}")
        print(f"Best validation loss so far: {self.best_val_loss:.6f}")
        print(f"Current learning rate: {self.optimizer.param_groups[0]['lr']:.6f}\n")

        for epoch in range(self.start_epoch, total_epochs):
            # Training
            train_losses = []
            pbar = tqdm(
                self.train_loader,
                desc=f"Epoch {epoch+1}/{total_epochs}"
            )

            for condition, target in pbar:
                loss = self.train_step(condition, target)
                train_losses.append(loss)
                pbar.set_postfix({
                    "loss": f"{loss:.4f}",
                    "lr": f"{self.optimizer.param_groups[0]['lr']:.6f}"
                })

            avg_train_loss = np.mean(train_losses)

            # Validation
            val_loss = self.validate()

            print(f"Epoch {epoch+1}: train_loss={avg_train_loss:.4f}, val_loss={val_loss:.4f}")

            # Save best model
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'train_loss': avg_train_loss,
                    'val_loss': val_loss,
                }, f"{save_path}/best_model.pt")
                print(f"  → Saved best model (val_loss={val_loss:.4f})")

            # Save checkpoint every 50 epochs
            if (epoch + 1) % 50 == 0:
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'train_loss': avg_train_loss,
                    'val_loss': val_loss,
                }, f"{save_path}/checkpoint_epoch_{epoch+1}.pt")
                print(f"  → Saved checkpoint at epoch {epoch+1}")


def main():
    # Config
    checkpoint_path = "checkpoints/checkpoint_epoch_200.pt"
    data_path = "src/sparse2dense/motion/20260210livingroom_forlab"
    history_len = 2
    future_len = 10
    batch_size = 512
    additional_epochs = 600  # Train for 600 more epochs (200 -> 800)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    analyze_only = False
    analyze_clips = 10
    analyze_max_chunks = 50
    analyze_frame_offset = 0

    for arg in sys.argv[1:]:
        if "=" in arg:
            key, value = arg.split("=", 1)
            if key == "checkpoint_path":
                checkpoint_path = value
            elif key == "data_path":
                data_path = value
            elif key == "history_len":
                history_len = int(value)
            elif key == "future_len":
                future_len = int(value)
            elif key == "batch_size":
                batch_size = int(value)
            elif key == "additional_epochs":
                additional_epochs = int(value)
            elif key == "device":
                device = value
            elif key == "analyze_only":
                analyze_only = value.lower() in ("1", "true", "yes", "y")
            elif key == "analyze_clips":
                analyze_clips = int(value)
            elif key == "analyze_max_chunks":
                analyze_max_chunks = int(value)
            elif key == "analyze_frame_offset":
                analyze_frame_offset = int(value)

    print("="*60)
    print("Resume Flow Matching Training")
    print("="*60)
    print(f"Device: {device}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Additional epochs: {additional_epochs}")

    if analyze_only:
        analyze_dataset_chunk_smoothness(
            data_path=data_path,
            history_len=history_len,
            future_len=future_len,
            max_clips=analyze_clips,
            max_chunks_per_clip=analyze_max_chunks,
            frame_offset=analyze_frame_offset,
        )
        return

    # Load checkpoint
    print(f"\nLoading checkpoint...")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    start_epoch = checkpoint['epoch'] + 1

    print(f"Checkpoint loaded from epoch {checkpoint['epoch']}")
    if 'train_loss' in checkpoint:
        print(f"  Train loss: {checkpoint['train_loss']:.4f}")
    if 'val_loss' in checkpoint:
        print(f"  Val loss: {checkpoint['val_loss']:.4f}")

    # Load dataset
    print("\nLoading dataset...")
    dataset = ActionChunkDataset(
        data_path,
        history_len=history_len,
        future_len=future_len,
        load_normalize=True  # Use pre-computed normalization
    )

    # Split train/val (use same split as original)
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size]
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    # Get dimensions
    condition_dim = dataset.command.shape[-1] + history_len * dataset.motion_state.shape[-1]
    output_dim = future_len * dataset.motion_state.shape[-1]

    print(f"\nModel dimensions:")
    print(f"  Condition dim: {condition_dim}")
    print(f"  Output dim: {output_dim}")

    # Create model
    model = FlowMatchingMLP(
        condition_dim=condition_dim,
        output_dim=output_dim,
        hidden_dims=[512, 512, 512],
        time_embed_dim=128
    )

    # Load model state
    model.load_state_dict(checkpoint['model_state_dict'])

    num_params = sum(p.numel() for p in model.parameters())
    print(f"  Model parameters: {num_params/1e6:.2f}M")

    # Create optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=3e-4,  # Will be overridden by checkpoint state
        weight_decay=1e-4
    )

    # Load optimizer state
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    # Move optimizer state to device
    for state in optimizer.state.values():
        for k, v in state.items():
            if isinstance(v, torch.Tensor):
                state[k] = v.to(device)

    # Get best validation loss from checkpoint or set high value
    best_val_loss = checkpoint.get('val_loss', float('inf'))

    # Calculate total epochs
    total_epochs = start_epoch + additional_epochs

    # Create trainer
    trainer = ResumeFlowMatchingTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        start_epoch=start_epoch,
        best_val_loss=best_val_loss,
        device=device
    )

    # Resume training
    print(f"\nStarting training from epoch {start_epoch} to {total_epochs}...")
    trainer.train(total_epochs=total_epochs, save_path="checkpoints")

    print("\n" + "="*60)
    print("Training complete!")
    print("="*60)


if __name__ == "__main__":
    main()
