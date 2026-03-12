
"""
Flow Matching V3 with Adaptive Smoothness Regularization
Only penalizes excessive frame-to-frame changes and accelerations beyond threshold
Removes blanket acceleration penalty to preserve natural dynamics
the effect is not ideaal
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import Tuple
from tqdm import tqdm

from src.sparse2dense.motion.motion_process import MotionLoader, KEY_BODY_NAMES
from src.sparse2dense.utils.lab_api import matrix_from_quat, subtract_frame_transforms


def goal_conditioned_motion_chunk(
    motion_loader: MotionLoader,
    history_len: int = 2,
    future_len: int = 10
):
    """Extract motion chunks with history and future frames"""
    num_clips = len(motion_loader.clip_id_head)
    motion_len = history_len + future_len

    motion_state_list = []
    command_list = []

    for clip_id in range(num_clips):
        clip_head = motion_loader.clip_id_head[clip_id]
        clip_tail = motion_loader.clip_id_tail[clip_id]
        clip_len = clip_tail - clip_head
        num_motion_states = int(clip_len.item()) - motion_len + 1
        if num_motion_states <= 0:
            continue

        offset = torch.arange(motion_len, device=clip_head.device)
        m_ids_rel = (
            torch.arange(num_motion_states, device=clip_head.device)[:, None]
            + offset[None, :]
        )
        m_ids = m_ids_rel + clip_head

        # Extract motion state
        m_state = torch.cat(
            [
                motion_loader.root_link_pos_w[m_ids, ..., 2, None],
                motion_loader.projected_gravity_b[m_ids],
                motion_loader.body_lin_vel_navi[m_ids, 0, :2],
                motion_loader.body_ang_vel_navi[m_ids, 0, 2, None],
                motion_loader.joint_pos[m_ids],
                motion_loader.joint_vel[m_ids],
            ],
            dim=-1,
        )
        motion_state_list.append(m_state)

        # Extract command from future frames
        future_start = history_len
        future_end_ids = m_ids[:, -1]

        lin_vel = motion_loader.body_lin_vel_navi[m_ids, 0, :2]
        ang_vel = motion_loader.body_ang_vel_navi[m_ids, 0, 2]
        cmd_lin_vel = lin_vel[:, future_start:].mean(dim=1)
        cmd_ang_vel = ang_vel[:, future_start:].mean(dim=1)

        height = motion_loader.root_link_pos_w[m_ids, ..., 2, None]
        future_height = height[:, future_start:].mean(dim=1)

        motion_anchor_id = KEY_BODY_NAMES.index("torso_link")
        motion_hand_ids = [
            KEY_BODY_NAMES.index(n)
            for n in ("left_wrist_yaw_link", "right_wrist_yaw_link")
        ]

        anchor_quat = motion_loader.body_quat_w[future_end_ids, motion_anchor_id, None]
        anchor_quat = anchor_quat / (anchor_quat.norm(dim=-1, keepdim=True) + 1e-8)

        target_quat = motion_loader.body_quat_w[future_end_ids][:, motion_hand_ids]
        target_quat = target_quat / (target_quat.norm(dim=-1, keepdim=True) + 1e-8)

        hands_pos_anchor, hands_quat_anchor = subtract_frame_transforms(
            motion_loader.body_pos_w[future_end_ids, motion_anchor_id, None].expand(
                -1, len(motion_hand_ids), -1
            ),
            anchor_quat.expand(-1, len(motion_hand_ids), -1),
            motion_loader.body_pos_w[future_end_ids][:, motion_hand_ids],
            target_quat,
        )

        cmd_hands_pos = hands_pos_anchor
        cmd_hands_mat = matrix_from_quat(hands_quat_anchor)

        kpt_command = torch.cat(
            [
                cmd_lin_vel,
                cmd_ang_vel[..., None],
                future_height,
                motion_loader.projected_gravity_b[future_end_ids],
                cmd_hands_pos.flatten(-2),
                cmd_hands_mat[..., :2].flatten(-3),
            ],
            dim=-1,
        )
        command_list.append(kpt_command)

    motion_state = torch.cat(motion_state_list, dim=0)
    command = torch.cat(command_list, dim=0)
    return motion_state, command


def normalize(x, mean, std):
    return (x - mean) / std


def unnormalize(z, mean, std):
    return z * std + mean


class ActionChunkDataset(Dataset):
    """Dataset for action chunk prediction with Flow Matching"""

    def __init__(
        self,
        data_path: str,
        history_len: int = 2,
        future_len: int = 10,
        load_normalize: bool = False
    ):
        super().__init__()
        self.history_len = history_len
        self.future_len = future_len

        normalize_path = f"{data_path}_chunk_normalize.npz"

        if load_normalize and Path(normalize_path).exists():
            # Load pre-computed normalization
            norm_data = np.load(normalize_path)
            self.motion_mean = torch.from_numpy(norm_data["motion_mean"])
            self.motion_std = torch.from_numpy(norm_data["motion_std"])
            self.command_mean = torch.from_numpy(norm_data["command_mean"])
            self.command_std = torch.from_numpy(norm_data["command_std"])

            # Load motion data
            self.loader = MotionLoader(data_path, device="cpu")
            raw_motion_state, raw_command = goal_conditioned_motion_chunk(
                self.loader, history_len, future_len
            )
        else:
            # Compute normalization
            self.loader = MotionLoader(data_path, device="cpu")
            raw_motion_state, raw_command = goal_conditioned_motion_chunk(
                self.loader, history_len, future_len
            )

            self.motion_mean = raw_motion_state.mean(dim=[0, 1])
            self.motion_std = raw_motion_state.std(dim=[0, 1])
            self.command_mean = raw_command.mean(dim=0)
            self.command_std = raw_command.std(dim=0)

            # Save normalization
            np.savez(
                normalize_path,
                motion_mean=self.motion_mean.cpu().numpy(),
                motion_std=self.motion_std.cpu().numpy(),
                command_mean=self.command_mean.cpu().numpy(),
                command_std=self.command_std.cpu().numpy(),
            )

        self.motion_state = normalize(raw_motion_state, self.motion_mean, self.motion_std)
        self.command = normalize(raw_command, self.command_mean, self.command_std)

        print(f"Dataset loaded: {len(self)} samples")
        print(f"Motion state shape: {self.motion_state.shape}")
        print(f"Command shape: {self.command.shape}")

    def __len__(self) -> int:
        return self.motion_state.shape[0]

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            condition: [command + history_motion]
            target: future action chunk [future_len, motion_dim]
        """
        history_motion = self.motion_state[idx, :self.history_len, :]
        future_motion = self.motion_state[idx, self.history_len:, :]
        command = self.command[idx]

        # Condition: [command, history_motion_flattened]
        condition = torch.cat([command, history_motion.flatten()], dim=-1)

        # Target: future action chunk flattened
        target = future_motion.flatten()

        return condition, target


# ============================================================================
# Flow Matching Model
# ============================================================================

class FlowMatchingMLP(nn.Module):
    """MLP-based Flow Matching model for action chunk prediction"""

    def __init__(
        self,
        condition_dim: int,        output_dim: int,
        hidden_dims: list = [512, 512, 512],
        time_embed_dim: int = 128
    ):
        super().__init__()
        self.condition_dim = condition_dim
        self.output_dim = output_dim
        self.time_embed_dim = time_embed_dim

        # Time embedding (sinusoidal)
        self.time_mlp = nn.Sequential(
            nn.Linear(time_embed_dim, time_embed_dim),
            nn.SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim),
        )

        # Main network
        input_dim = output_dim + condition_dim + time_embed_dim
        layers = []
        prev_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Dropout(0.1),
            ])
            prev_dim = hidden_dim

        layers.append(nn.Linear(prev_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def sinusoidal_embedding(self, t: torch.Tensor) -> torch.Tensor:
        """Sinusoidal time embedding"""
        half_dim = self.time_embed_dim // 2
        emb = torch.log(torch.tensor(10000.0)) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=t.device) * -emb)
        emb = t[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        return emb

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x_t: noisy action chunk [batch, output_dim]
            t: time step [batch] in [0, 1]
            condition: [batch, condition_dim]
        Returns:
            velocity field [batch, output_dim]
        """
        t_emb = self.sinusoidal_embedding(t)
        t_emb = self.time_mlp(t_emb)

        # Concatenate all inputs
        net_input = torch.cat([x_t, condition, t_emb], dim=-1)
        velocity = self.net(net_input)

        return velocity


# ============================================================================
# Training
# ============================================================================

class FlowMatchingTrainer:
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader = None,
        lr: float = 3e-4,
        device: str = "cuda"
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device

        self.optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=len(train_loader) * 100
        )

    def train_step(self, condition: torch.Tensor, target: torch.Tensor) -> float:
        """Single training step with smoothness regularization"""
        self.model.train()
        condition = condition.to(self.device)
        target = target.to(self.device)

        batch_size = target.shape[0]

        # Sample time uniformly
        t = torch.rand(batch_size, device=self.device)

        # Sample noise
        x_0 = torch.randn_like(target)

        # Linear interpolation: x_t = (1-t)*x_0 + t*x_1
        t_expanded = t[:, None]
        x_t = (1 - t_expanded) * x_0 + t_expanded * target

        # Target velocity: dx/dt = x_1 - x_0
        target_velocity = target - x_0

        # Predict velocity
        pred_velocity = self.model(x_t, t, condition)

        # Flow matching loss
        fm_loss = F.mse_loss(pred_velocity, target_velocity)

        # === V3: Adaptive smoothness regularization ===
        # Only penalize EXCESSIVE changes beyond reasonable thresholds
        # Based on V1@800 statistics: mean frame change ≈ 0.25

        # Reshape target to [batch, 10, 65] for frame-wise operations
        target_frames = target.reshape(batch_size, 10, 65)
        pred_frames = pred_velocity.reshape(batch_size, 10, 65)

        # 1. Frame-to-frame change (velocity)
        target_diff = target_frames[:, 1:, :] - target_frames[:, :-1, :]  # [batch, 9, 65]
        pred_diff = pred_frames[:, 1:, :] - pred_frames[:, :-1, :]  # [batch, 9, 65]

        # Compute L2 norm per frame transition
        pred_diff_norm = torch.norm(pred_diff, dim=-1)  # [batch, 9]

        # Threshold: Based on empirical data, typical frame change is ~0.25
        # We penalize changes > 0.5 (2x typical) as "excessive"
        # This allows normal dynamics but prevents wild jumps
        threshold_velocity = 0.5
        excessive_change = F.relu(pred_diff_norm - threshold_velocity)  # Only positive values
        smoothness_loss = excessive_change.pow(2).mean()

        # 2. Acceleration (second-order derivative)
        target_accel = target_diff[:, 1:, :] - target_diff[:, :-1, :]  # [batch, 8, 65]
        pred_accel = pred_diff[:, 1:, :] - pred_diff[:, :-1, :]  # [batch, 8, 65]

        # Compute L2 norm of acceleration
        pred_accel_norm = torch.norm(pred_accel, dim=-1)  # [batch, 8]

        # Threshold: Typical acceleration is ~0.20
        # We penalize accelerations > 0.4 (2x typical) as "excessive"
        threshold_accel = 0.4
        excessive_accel = F.relu(pred_accel_norm - threshold_accel)
        accel_loss = excessive_accel.pow(2).mean()

        # Total loss with small weights (only penalizing outliers)
        # Weights are small because:
        # 1. We only penalize the tail of distribution (most samples contribute 0)
        # 2. We want FM loss to dominate
        loss = fm_loss + 0.05 * smoothness_loss + 0.02 * accel_loss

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
        if self.val_loader is None:
            return 0.0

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
            loss = F.mse_loss(pred_velocity, target_velocity)

            total_loss += loss.item()
            num_batches += 1

        return total_loss / num_batches

    def train(self, num_epochs: int, save_path: str = "checkpoints"):
        """Training loop"""
        Path(save_path).mkdir(parents=True, exist_ok=True)
        best_val_loss = float('inf')

        for epoch in range(num_epochs):
            # Training
            train_losses = []
            pbar = tqdm(self.train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")

            for condition, target in pbar:
                loss = self.train_step(condition, target)
                train_losses.append(loss)
                pbar.set_postfix({"loss": f"{loss:.4f}"})

            avg_train_loss = np.mean(train_losses)

            # Validation
            val_loss = self.validate()

            print(f"Epoch {epoch+1}: train_loss={avg_train_loss:.4f}, val_loss={val_loss:.4f}")

            # Save best model
            if val_loss < best_val_loss and self.val_loader is not None:
                best_val_loss = val_loss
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
                }, f"{save_path}/checkpoint_epoch_{epoch+1}.pt")


# ============================================================================
# Sampling (Inference)
# ============================================================================

@torch.no_grad()
def sample_action_chunk(
    model: nn.Module,
    condition: torch.Tensor,
    num_steps: int = 20,
    device: str = "cuda"
) -> torch.Tensor:
    """
    Sample action chunk using ODE solver
    
    Args:
        model: trained flow matching model
        condition: [batch, condition_dim]
        num_steps: number of ODE steps
        device: device
    
    Returns:
        sampled action chunk [batch, output_dim]
    """
    model.eval()
    condition = condition.to(device)
    batch_size = condition.shape[0]
    output_dim = model.output_dim

    # Start from noise
    x = torch.randn(batch_size, output_dim, device=device)

    # ODE integration (Euler method)
    dt = 1.0 / num_steps
    for step in range(num_steps):
        t = torch.ones(batch_size, device=device) * (step * dt)
        velocity = model(x, t, condition)
        x = x + velocity * dt

    return x


# ============================================================================
# Main
# ============================================================================

def main():
    # Config
    data_path = "src/sparse2dense/motion/20260210livingroom_forlab"
    history_len = 2
    future_len = 10
    batch_size = 512
    num_epochs = 200
    lr = 3e-4
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Device: {device}")
    print(f"History length: {history_len}")
    print(f"Future length: {future_len}")

    # Load dataset
    print("\nLoading dataset...")
    dataset = ActionChunkDataset(
        data_path,
        history_len=history_len,
        future_len=future_len,
        load_normalize=False
    )

    # Split train/val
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

    num_params = sum(p.numel() for p in model.parameters())
    print(f"  Model parameters: {num_params/1e6:.2f}M")

    # Train with V2 smoothness regularization
    print("\n=== Training with V2 Smoothness Regularization ===")
    print("Added losses:")
    print("  - Frame-to-frame smoothness (weight=0.1)")
    print("  - Acceleration smoothness (weight=0.05)")

    trainer = FlowMatchingTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        lr=lr,
        device=device
    )

    print(f"\nStarting training for {num_epochs} epochs...")
    trainer.train(num_epochs=num_epochs, save_path="checkpoints/v3")

    print("\nTraining complete!")


if __name__ == "__main__":
    main()
