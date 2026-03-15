
"""
Flow Matching V5 for Action Chunk Prediction
Predicts future 10-frame motion trajectory given command and history.

V5 improvements:
- Multi-frame boundary continuity (position + velocity)
- Shared high-t sampling for boundary branch with t^2 weighting
- Overlap-blend inference utility for chunk stitching
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import Tuple
from tqdm import tqdm

from src.sparse2dense.motion.motion_process import MotionLoader, KEY_BODY_NAMES
from src.sparse2dense.utils.lab_api import matrix_from_quat, subtract_frame_transforms

# ── Motion state layout ──────────────────────────────────────────────────
# [height(1), gravity(3), lin_vel_xy(2), ang_vel_z(1), joint_pos(29), joint_vel(29)] = 65
JOINT_POS_START = 7
JOINT_POS_END = 36
JOINT_POS_DIM = 29
MOTION_STATE_DIM = 65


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
    sample_clip_ids = []
    sample_start_offsets = []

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

        # Metadata for each sample (used to build next-chunk pairing)
        sample_clip_ids.append(
            torch.full(
                (num_motion_states,),
                clip_id,
                device=clip_head.device,
                dtype=torch.long,
            )
        )
        sample_start_offsets.append(
            torch.arange(num_motion_states, device=clip_head.device, dtype=torch.long)
        )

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
    sample_clip_ids = torch.cat(sample_clip_ids, dim=0)
    sample_start_offsets = torch.cat(sample_start_offsets, dim=0)
    return motion_state, command, sample_clip_ids, sample_start_offsets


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
            raw_motion_state, raw_command, sample_clip_ids, sample_start_offsets = goal_conditioned_motion_chunk(
                self.loader, history_len, future_len
            )
        else:
            # Compute normalization
            self.loader = MotionLoader(data_path, device="cpu")
            raw_motion_state, raw_command, sample_clip_ids, sample_start_offsets = goal_conditioned_motion_chunk(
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
        self.sample_clip_ids = sample_clip_ids.long()
        self.sample_start_offsets = sample_start_offsets.long()

        # Build next-chunk index map:
        # current sample starts at local offset k; next chunk starts at k + future_len
        index_by_key = {
            (int(self.sample_clip_ids[i]), int(self.sample_start_offsets[i])): i
            for i in range(self.motion_state.shape[0])
        }
        next_indices = torch.full((self.motion_state.shape[0],), -1, dtype=torch.long)
        for i in range(self.motion_state.shape[0]):
            key_next = (
                int(self.sample_clip_ids[i]),
                int(self.sample_start_offsets[i] + self.future_len),
            )
            j = index_by_key.get(key_next, -1)
            if j >= 0:
                next_indices[i] = j
        self.next_indices = next_indices

        # Target normalization stats (joint_pos only, for inference unnormalization)
        self.target_mean = self.motion_mean[JOINT_POS_START:JOINT_POS_END]
        self.target_std = self.motion_std[JOINT_POS_START:JOINT_POS_END]

        print(f"Dataset loaded: {len(self)} samples")
        print(f"Motion state shape: {self.motion_state.shape}")
        print(f"Command shape: {self.command.shape}")

    def __len__(self) -> int:
        return self.motion_state.shape[0]

    def _make_condition_target(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        history_motion = self.motion_state[idx, :self.history_len, :]
        future_motion = self.motion_state[idx, self.history_len:, :]
        command = self.command[idx]

        # Condition: [command, history_motion_flattened]
        condition = torch.cat([command, history_motion.flatten()], dim=-1)

        # Target: future joint_pos only (29 dims × future_len)
        target = future_motion[:, JOINT_POS_START:JOINT_POS_END].flatten()
        return condition, target

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            condition: [command + history_motion]
            target: future action chunk [future_len, motion_dim]
        """
        condition, target = self._make_condition_target(idx)

        next_idx = int(self.next_indices[idx].item())
        if next_idx >= 0:
            next_condition, next_target = self._make_condition_target(next_idx)
            has_next = torch.tensor(1.0, dtype=condition.dtype)
        else:
            # Keep tensor shapes consistent; this sample won't contribute to boundary loss
            next_condition, next_target = condition, target
            has_next = torch.tensor(0.0, dtype=condition.dtype)

        return condition, target, next_condition, next_target, has_next


# ============================================================================
# Flow Matching Model (Deep Residual MLP)
# ============================================================================

class ResidualBlock(nn.Module):
    """Pre-norm residual block: LayerNorm → Linear → SiLU → Dropout → Linear → skip"""

    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.linear1 = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.linear2 = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.act(self.linear1(self.norm1(x)))
        x = self.dropout(x)
        x = self.linear2(self.norm2(x))
        x = self.dropout(x)
        return x + residual


class FlowMatchingMLP(nn.Module):
    """Deep residual MLP for Flow Matching action chunk prediction.

    Architecture: input_proj → N × ResidualBlock → output_norm → output_proj
    Default 8 residual blocks ≈ 16 linear layers with skip connections.
    """

    def __init__(
        self,
        condition_dim: int,
        output_dim: int,
        hidden_dim: int = 512,
        num_blocks: int = 8,
        time_embed_dim: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.condition_dim = condition_dim
        self.output_dim = output_dim
        self.time_embed_dim = time_embed_dim

        # Time embedding (sinusoidal → MLP)
        self.time_mlp = nn.Sequential(
            nn.Linear(time_embed_dim, time_embed_dim),
            nn.SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim),
        )

        # Input projection
        input_dim = output_dim + condition_dim + time_embed_dim
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )

        # Deep residual trunk
        self.blocks = nn.ModuleList([
            ResidualBlock(hidden_dim, dropout=dropout) for _ in range(num_blocks)
        ])

        # Output projection
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.output_proj = nn.Linear(hidden_dim, output_dim)

    def sinusoidal_embedding(self, t: torch.Tensor) -> torch.Tensor:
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

        h = torch.cat([x_t, condition, t_emb], dim=-1)
        h = self.input_proj(h)
        for block in self.blocks:
            h = block(h)
        h = self.output_norm(h)
        return self.output_proj(h)


# ============================================================================
# Training (with temporal smoothness regularization)
# ============================================================================

class FlowMatchingTrainer:
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader = None,
        lr: float = 5e-5,
        device: str = "cuda",
        future_len: int = 10,
        joint_pos_dim: int = JOINT_POS_DIM,
        smoothness_weight: float = 0.1,
        boundary_weight: float = 0.3,
        acc_weight: float = 0.06,
        jerk_weight: float = 0.02,
        boundary_overlap_k: int = 3,
        boundary_vel_weight: float = 1.0,
        boundary_t_min: float = 0.6,
        boundary_t_power: float = 2.0,
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.future_len = future_len
        self.joint_pos_dim = joint_pos_dim
        self.smoothness_weight = smoothness_weight
        self.boundary_weight = boundary_weight
        self.acc_weight = acc_weight
        self.jerk_weight = jerk_weight
        self.boundary_overlap_k = boundary_overlap_k
        self.boundary_vel_weight = boundary_vel_weight
        self.boundary_t_min = boundary_t_min
        self.boundary_t_power = boundary_t_power

        self.optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=len(train_loader) * 100
        )

    def _smoothness_loss(self, x_flat: torch.Tensor) -> torch.Tensor:
        """Temporal smoothness: penalize frame-to-frame jitter.

        Args:
            x_flat: [batch, future_len * joint_pos_dim]
        Returns:
            scalar mean squared consecutive-frame difference
        """
        x = x_flat.view(-1, self.future_len, self.joint_pos_dim)
        diff = x[:, 1:, :] - x[:, :-1, :]
        return diff.pow(2).mean()

    def _weighted_smoothness_loss(self, x_flat: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Scheme B: apply stronger smoothness regularization at larger t.

        For low-t samples x_t is noise-dominated, so smoothness signal is unreliable.
        We weight smoothness by w(t) = clamp((t - 0.5) / 0.5, 0, 1).
        """
        x = x_flat.view(-1, self.future_len, self.joint_pos_dim)
        diff = x[:, 1:, :] - x[:, :-1, :]  # [B, T-1, D]
        per_sample = diff.pow(2).mean(dim=(1, 2))  # [B]

        weights = torch.clamp((t - 0.5) / 0.5, min=0.0, max=1.0)
        weighted = per_sample * weights
        denom = weights.sum() + 1e-8
        return weighted.sum() / denom

    def _weighted_derivative_matching_losses(
        self,
        pred_flat: torch.Tensor,
        target_flat: torch.Tensor,
        t: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Match GT acceleration/jerk at high t to suppress high-frequency jitter.

        Compared with minimizing |acc| or |jerk| to zero, derivative matching
        preserves dynamic motion while penalizing artificial oscillation.
        """
        pred = pred_flat.view(-1, self.future_len, self.joint_pos_dim)
        target = target_flat.view(-1, self.future_len, self.joint_pos_dim)

        weights = torch.clamp((t - 0.5) / 0.5, min=0.0, max=1.0)

        if self.future_len < 3:
            acc_loss = pred.new_tensor(0.0)
        else:
            pred_acc = pred[:, 2:, :] - 2.0 * pred[:, 1:-1, :] + pred[:, :-2, :]
            target_acc = target[:, 2:, :] - 2.0 * target[:, 1:-1, :] + target[:, :-2, :]
            per_sample_acc = (pred_acc - target_acc).pow(2).mean(dim=(1, 2))
            acc_loss = (per_sample_acc * weights).sum() / (weights.sum() + 1e-8)

        if self.future_len < 4:
            jerk_loss = pred.new_tensor(0.0)
        else:
            pred_acc = pred[:, 2:, :] - 2.0 * pred[:, 1:-1, :] + pred[:, :-2, :]
            target_acc = target[:, 2:, :] - 2.0 * target[:, 1:-1, :] + target[:, :-2, :]
            pred_jerk = pred_acc[:, 1:, :] - pred_acc[:, :-1, :]
            target_jerk = target_acc[:, 1:, :] - target_acc[:, :-1, :]
            per_sample_jerk = (pred_jerk - target_jerk).pow(2).mean(dim=(1, 2))
            jerk_loss = (per_sample_jerk * weights).sum() / (weights.sum() + 1e-8)

        return acc_loss, jerk_loss

    def _boundary_continuity_loss(
        self,
        cur_flat: torch.Tensor,
        nxt_flat: torch.Tensor,
        has_next: torch.Tensor,
        t_boundary: torch.Tensor,
    ) -> torch.Tensor:
        """Multi-frame boundary continuity loss (position + velocity).

        For overlap length k:
          L_pos compares last-k frames of current chunk and first-k of next chunk.
          L_vel compares finite differences over those overlap windows.
        """
        cur_frames = cur_flat.view(-1, self.future_len, self.joint_pos_dim)
        nxt_frames = nxt_flat.view(-1, self.future_len, self.joint_pos_dim)

        k = min(self.boundary_overlap_k, self.future_len)
        cur_overlap = cur_frames[:, -k:, :]
        nxt_overlap = nxt_frames[:, :k, :]

        pos_per_sample = (cur_overlap - nxt_overlap).pow(2).mean(dim=(1, 2))

        if k > 1:
            cur_vel = cur_overlap[:, 1:, :] - cur_overlap[:, :-1, :]
            nxt_vel = nxt_overlap[:, 1:, :] - nxt_overlap[:, :-1, :]
            vel_per_sample = (cur_vel - nxt_vel).pow(2).mean(dim=(1, 2))
        else:
            vel_per_sample = torch.zeros_like(pos_per_sample)

        per_sample = pos_per_sample + self.boundary_vel_weight * vel_per_sample

        # Emphasize cleaner high-t samples for boundary supervision.
        t_weight = t_boundary.pow(self.boundary_t_power)
        sample_weight = has_next * t_weight

        return (per_sample * sample_weight).sum() / (sample_weight.sum() + 1e-8)

    def train_step(
        self,
        condition: torch.Tensor,
        target: torch.Tensor,
        next_condition: torch.Tensor,
        next_target: torch.Tensor,
        has_next: torch.Tensor,
    ):
        """Single training step.

        Returns:
            (total_loss, fm_loss, smooth_loss, boundary_loss, acc_loss, jerk_loss)
        """
        self.model.train()
        condition = condition.to(self.device)
        target = target.to(self.device)
        next_condition = next_condition.to(self.device)
        next_target = next_target.to(self.device)
        has_next = has_next.to(self.device)

        batch_size = target.shape[0]

        # Sample time uniformly
        t = torch.rand(batch_size, device=self.device)

        # Sample noise
        x_0 = torch.randn_like(target)

        # Linear interpolation: x_t = (1-t)*x_0 + t*x_1
        t_exp = t[:, None]
        x_t = (1 - t_exp) * x_0 + t_exp * target

        # Target velocity: dx/dt = x_1 - x_0
        target_velocity = target - x_0

        # Predict velocity
        pred_velocity = self.model(x_t, t, condition)

        # Flow matching loss
        fm_loss = F.mse_loss(pred_velocity, target_velocity)

        # Temporal smoothness on predicted clean sample: x̂₁ = x_t + (1−t)·v
        x1_pred = x_t + (1 - t_exp) * pred_velocity
        smooth_loss = self._weighted_smoothness_loss(x1_pred, t)
        acc_loss, jerk_loss = self._weighted_derivative_matching_losses(
            pred_flat=x1_pred,
            target_flat=target,
            t=t,
        )

        # Boundary continuity loss with shared high-t sampling.
        # Use same t for current and next chunk and restrict to high interval [boundary_t_min, 1].
        t_boundary = self.boundary_t_min + (1.0 - self.boundary_t_min) * torch.rand(
            batch_size, device=self.device
        )
        t_boundary_exp = t_boundary[:, None]

        x0_cur = torch.randn_like(target)
        x_t_cur = (1 - t_boundary_exp) * x0_cur + t_boundary_exp * target
        pred_velocity_cur = self.model(x_t_cur, t_boundary, condition)
        x1_cur_pred = x_t_cur + (1 - t_boundary_exp) * pred_velocity_cur

        x0_next = torch.randn_like(next_target)
        x_t_next = (1 - t_boundary_exp) * x0_next + t_boundary_exp * next_target
        pred_velocity_next = self.model(x_t_next, t_boundary, next_condition)
        x1_next_pred = x_t_next + (1 - t_boundary_exp) * pred_velocity_next

        boundary_loss = self._boundary_continuity_loss(
            cur_flat=x1_cur_pred,
            nxt_flat=x1_next_pred,
            has_next=has_next,
            t_boundary=t_boundary,
        )

        loss = (
            fm_loss
            + self.smoothness_weight * smooth_loss
            + self.boundary_weight * boundary_loss
            + self.acc_weight * acc_loss
            + self.jerk_weight * jerk_loss
        )

        # Backward
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        self.scheduler.step()

        return (
            loss.item(),
            fm_loss.item(),
            smooth_loss.item(),
            boundary_loss.item(),
            acc_loss.item(),
            jerk_loss.item(),
        )

    @torch.no_grad()
    def validate(self):
        """Validation. Returns (total_loss, fm_loss, smooth_loss, boundary_loss, acc_loss, jerk_loss)."""
        if self.val_loader is None:
            return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

        self.model.eval()
        total_fm, total_sm, total_bd, total_acc, total_jk, n = 0.0, 0.0, 0.0, 0.0, 0.0, 0

        for condition, target, next_condition, next_target, has_next in self.val_loader:
            condition = condition.to(self.device)
            target = target.to(self.device)
            next_condition = next_condition.to(self.device)
            next_target = next_target.to(self.device)
            has_next = has_next.to(self.device)

            batch_size = target.shape[0]
            t = torch.rand(batch_size, device=self.device)
            x_0 = torch.randn_like(target)
            t_exp = t[:, None]
            x_t = (1 - t_exp) * x_0 + t_exp * target
            target_velocity = target - x_0

            pred_velocity = self.model(x_t, t, condition)
            fm_loss = F.mse_loss(pred_velocity, target_velocity)

            x1_pred = x_t + (1 - t_exp) * pred_velocity
            smooth_loss = self._weighted_smoothness_loss(x1_pred, t)
            acc_loss, jerk_loss = self._weighted_derivative_matching_losses(
                pred_flat=x1_pred,
                target_flat=target,
                t=t,
            )

            t_boundary = self.boundary_t_min + (1.0 - self.boundary_t_min) * torch.rand(
                batch_size, device=self.device
            )
            t_boundary_exp = t_boundary[:, None]

            x0_cur = torch.randn_like(target)
            x_t_cur = (1 - t_boundary_exp) * x0_cur + t_boundary_exp * target
            pred_velocity_cur = self.model(x_t_cur, t_boundary, condition)
            x1_cur_pred = x_t_cur + (1 - t_boundary_exp) * pred_velocity_cur

            x0_next = torch.randn_like(next_target)
            x_t_next = (1 - t_boundary_exp) * x0_next + t_boundary_exp * next_target
            pred_velocity_next = self.model(x_t_next, t_boundary, next_condition)
            x1_next_pred = x_t_next + (1 - t_boundary_exp) * pred_velocity_next

            boundary_loss = self._boundary_continuity_loss(
                cur_flat=x1_cur_pred,
                nxt_flat=x1_next_pred,
                has_next=has_next,
                t_boundary=t_boundary,
            )

            total_fm += fm_loss.item()
            total_sm += smooth_loss.item()
            total_bd += boundary_loss.item()
            total_acc += acc_loss.item()
            total_jk += jerk_loss.item()
            n += 1

        avg_fm = total_fm / n
        avg_sm = total_sm / n
        avg_bd = total_bd / n
        avg_acc = total_acc / n
        avg_jk = total_jk / n
        return (
            avg_fm
            + self.smoothness_weight * avg_sm
            + self.boundary_weight * avg_bd
            + self.acc_weight * avg_acc
            + self.jerk_weight * avg_jk,
            avg_fm,
            avg_sm,
            avg_bd,
            avg_acc,
            avg_jk,
        )

    def train(self, num_epochs: int, save_path: str = "checkpoints", start_epoch: int = 0):
        """Training loop with smoothness loss logging."""
        Path(save_path).mkdir(parents=True, exist_ok=True)
        best_val_loss = float('inf')

        for epoch in range(start_epoch, start_epoch + num_epochs):
            # Training
            train_losses, fm_losses, sm_losses, bd_losses, acc_losses, jk_losses = [], [], [], [], [], []
            pbar = tqdm(self.train_loader, desc=f"Epoch {epoch+1}/{start_epoch + num_epochs}")

            for condition, target, next_condition, next_target, has_next in pbar:
                loss, fm, sm, bd, acc, jk = self.train_step(
                    condition,
                    target,
                    next_condition,
                    next_target,
                    has_next,
                )
                train_losses.append(loss)
                fm_losses.append(fm)
                sm_losses.append(sm)
                bd_losses.append(bd)
                acc_losses.append(acc)
                jk_losses.append(jk)
                pbar.set_postfix(
                    {
                        "loss": f"{loss:.4f}",
                        "fm": f"{fm:.4f}",
                        "sm": f"{sm:.4f}",
                        "bd": f"{bd:.4f}",
                        "acc": f"{acc:.4f}",
                        "jk": f"{jk:.4f}",
                    }
                )

            avg_loss = np.mean(train_losses)
            avg_fm = np.mean(fm_losses)
            avg_sm = np.mean(sm_losses)
            avg_bd = np.mean(bd_losses)
            avg_acc = np.mean(acc_losses)
            avg_jk = np.mean(jk_losses)

            # Validation
            val_loss, val_fm, val_sm, val_bd, val_acc, val_jk = self.validate()

            print(
                f"Epoch {epoch+1}: "
                f"train={avg_loss:.4f} "
                f"(fm={avg_fm:.4f} sm={avg_sm:.4f} bd={avg_bd:.4f} acc={avg_acc:.4f} jk={avg_jk:.4f}) | "
                f"val={val_loss:.4f} "
                f"(fm={val_fm:.4f} sm={val_sm:.4f} bd={val_bd:.4f} acc={val_acc:.4f} jk={val_jk:.4f})"
            )

            # Save best model
            if val_loss < best_val_loss and self.val_loader is not None:
                best_val_loss = val_loss
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'train_loss': avg_loss,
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
    num_steps: int = 40,
    #num_steps: int = 50,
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

    dt = 1.0 / num_steps

    # # ODE integration (Euler method)
    # for step in range(num_steps):
    #     t = torch.ones(batch_size, device=device) * (step * dt)
    #     velocity = model(x, t, condition)
    #     x = x + velocity * dt

    # ODE integration (Midpoint method — 2nd order)
    for step in range(num_steps):
        t = torch.ones(batch_size, device=device) * (step * dt)
        t_mid = t + 0.5 * dt
        v1 = model(x, t, condition)
        x_mid = x + 0.5 * dt * v1
        v_mid = model(x_mid, t_mid, condition)
        x = x + dt * v_mid

    return x


@torch.no_grad()
def stitch_chunks_overlap_blend(
    pred_chunks_flat: torch.Tensor,
    future_len: int,
    joint_pos_dim: int,
    stride: int = 5,
    blend: str = "cosine",
) -> torch.Tensor:
    """Stitch chunk predictions with overlap-blend.

    Args:
        pred_chunks_flat: [num_chunks, future_len * joint_pos_dim]
        future_len: chunk length (e.g. 10)
        joint_pos_dim: per-frame joint dimension (29)
        stride: chunk step in frames (e.g. 5 for 50% overlap when future_len=10)
        blend: "linear" or "cosine"
    Returns:
        stitched frames [total_frames, joint_pos_dim]
    """
    num_chunks = pred_chunks_flat.shape[0]
    assert 1 <= stride <= future_len, f"stride must be in [1, {future_len}]"

    chunks = pred_chunks_flat.view(num_chunks, future_len, joint_pos_dim)
    total_frames = (num_chunks - 1) * stride + future_len

    out = torch.zeros(total_frames, joint_pos_dim, device=chunks.device, dtype=chunks.dtype)
    weight_sum = torch.zeros(total_frames, 1, device=chunks.device, dtype=chunks.dtype)

    overlap = future_len - stride
    if overlap > 0:
        if blend == "linear":
            ramp = torch.linspace(0.0, 1.0, overlap + 2, device=chunks.device, dtype=chunks.dtype)[1:-1]
        elif blend == "cosine":
            phase = torch.arange(1, overlap + 1, device=chunks.device, dtype=chunks.dtype)
            ramp = 0.5 - 0.5 * torch.cos(torch.pi * phase / (overlap + 1))
        else:
            raise ValueError(f"Unsupported blend mode: {blend}")

    for chunk_idx in range(num_chunks):
        start = chunk_idx * stride
        end = start + future_len
        local_w = torch.ones(future_len, device=chunks.device, dtype=chunks.dtype)

        if overlap > 0:
            if chunk_idx > 0:
                local_w[:overlap] *= ramp
            if chunk_idx < num_chunks - 1:
                local_w[-overlap:] *= torch.flip(ramp, dims=[0])

        out[start:end] += chunks[chunk_idx] * local_w[:, None]
        weight_sum[start:end] += local_w[:, None]

    return out / (weight_sum + 1e-8)


@torch.no_grad()
def sample_action_chunks_with_overlap_blend(
    model: nn.Module,
    conditions: torch.Tensor,
    future_len: int,
    joint_pos_dim: int,
    num_steps: int = 40,
    stride: int = 5,
    blend: str = "cosine",
    batch_size: int = 128,
    device: str = "cuda",
) -> torch.Tensor:
    """Run chunk inference then stitch by overlap-blend.

    Args:
        conditions: [num_chunks, condition_dim]
    Returns:
        stitched normalized joint_pos frames [total_frames, joint_pos_dim]
    """
    preds = []
    for i in range(0, conditions.shape[0], batch_size):
        cond = conditions[i:i + batch_size].to(device)
        pred = sample_action_chunk(model, cond, num_steps=num_steps, device=device)
        preds.append(pred)

    pred_chunks = torch.cat(preds, dim=0)
    return stitch_chunks_overlap_blend(
        pred_chunks_flat=pred_chunks,
        future_len=future_len,
        joint_pos_dim=joint_pos_dim,
        stride=stride,
        blend=blend,
    )


@torch.no_grad()
def sample_action_chunks(
    model: nn.Module,
    conditions: torch.Tensor,
    future_len: int,
    joint_pos_dim: int,
    num_steps: int = 40,
    inference_mode: str = "overlap_blend",
    stride: int = 5,
    blend: str = "cosine",
    batch_size: int = 128,
    device: str = "cuda",
) -> torch.Tensor:
    """Unified multi-chunk inference entry.

    Modes:
      - overlap_blend (default): stride-based overlap stitching for smoother transitions
      - hard: no overlap, direct chunk concatenation (legacy behavior)

    Args:
        conditions: [num_chunks, condition_dim]
    Returns:
        overlap_blend -> [total_frames, joint_pos_dim]
        hard -> [num_chunks * future_len, joint_pos_dim]
    """
    preds = []
    for i in range(0, conditions.shape[0], batch_size):
        cond = conditions[i:i + batch_size].to(device)
        pred = sample_action_chunk(model, cond, num_steps=num_steps, device=device)
        preds.append(pred)

    pred_chunks = torch.cat(preds, dim=0)

    if inference_mode == "hard":
        return pred_chunks.view(-1, joint_pos_dim)
    if inference_mode == "overlap_blend":
        return stitch_chunks_overlap_blend(
            pred_chunks_flat=pred_chunks,
            future_len=future_len,
            joint_pos_dim=joint_pos_dim,
            stride=stride,
            blend=blend,
        )

    raise ValueError(
        f"Unsupported inference_mode: {inference_mode}. "
        f"Use 'hard' or 'overlap_blend'."
    )


# ============================================================================
# Main
# ============================================================================

def main():
    # Config
    data_path = "src/sparse2dense/motion/20260210livingroom_forlab"
    history_len = 2
    future_len = 10
    batch_size = 512
    num_epochs = 500
    lr = 5e-5
    smoothness_weight = 0.3
    boundary_weight = 0.1
    acc_weight = 0.02
    jerk_weight = 0.01
    boundary_overlap_k = 3
    boundary_vel_weight = 1.0
    boundary_t_min = 0.6
    boundary_t_power = 2.0
    resume_from = "checkpoints/v5_smooth03/best_model.pt"
    resume_optimizer = False
    save_path = "checkpoints/v5"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    for arg in sys.argv[1:]:
        if "=" in arg:
            key, value = arg.split("=", 1)
            if key == "data_path":
                data_path = value
            elif key == "history_len":
                history_len = int(value)
            elif key == "future_len":
                future_len = int(value)
            elif key == "batch_size":
                batch_size = int(value)
            elif key == "num_epochs":
                num_epochs = int(value)
            elif key == "lr":
                lr = float(value)
            elif key == "smoothness_weight":
                smoothness_weight = float(value)
            elif key == "boundary_weight":
                boundary_weight = float(value)
            elif key == "acc_weight":
                acc_weight = float(value)
            elif key == "jerk_weight":
                jerk_weight = float(value)
            elif key == "boundary_overlap_k":
                boundary_overlap_k = int(value)
            elif key == "boundary_vel_weight":
                boundary_vel_weight = float(value)
            elif key == "boundary_t_min":
                boundary_t_min = float(value)
            elif key == "boundary_t_power":
                boundary_t_power = float(value)
            elif key == "resume_from":
                resume_from = value
            elif key == "resume_optimizer":
                resume_optimizer = value.lower() in ("1", "true", "yes", "y")
            elif key == "save_path":
                save_path = value
            elif key == "device":
                device = value

    print(f"Device: {device}")
    print(f"History length: {history_len}")
    print(f"Future length: {future_len}")
    print(f"Smoothness weight: {smoothness_weight}")
    print(f"Boundary weight: {boundary_weight}")
    print(f"Acceleration weight: {acc_weight}")
    print(f"Jerk weight: {jerk_weight}")
    print(f"Boundary overlap k: {boundary_overlap_k}")
    print(f"Boundary velocity weight: {boundary_vel_weight}")
    print(f"Boundary t min: {boundary_t_min}")
    print(f"Boundary t power: {boundary_t_power}")
    print(f"Resume from: {resume_from}")
    print(f"Resume optimizer: {resume_optimizer}")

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

    # Get dimensions — output is joint_pos only
    condition_dim = dataset.command.shape[-1] + history_len * dataset.motion_state.shape[-1]
    output_dim = future_len * JOINT_POS_DIM  # 10 × 29 = 290

    print(f"\nModel dimensions:")
    print(f"  Condition dim: {condition_dim}")
    print(f"  Output dim: {output_dim}  (joint_pos only: {JOINT_POS_DIM} × {future_len})")

    # Create model — deep residual MLP
    model = FlowMatchingMLP(
        condition_dim=condition_dim,
        output_dim=output_dim,
        hidden_dim=512,
        num_blocks=8,
        time_embed_dim=128,
        dropout=0.1,
    )

    num_params = sum(p.numel() for p in model.parameters())
    print(f"  Model parameters: {num_params/1e6:.2f}M")

    # Resume from checkpoint (model required, optimizer optional)
    start_epoch = 0
    ckpt = None
    if resume_from:
        ckpt_path = Path(resume_from)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"resume_from not found: {resume_from}")

        print(f"\nLoading resume checkpoint: {resume_from}")
        ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        start_epoch = int(ckpt.get("epoch", -1)) + 1
        print(f"  Loaded model at epoch {ckpt.get('epoch', -1)}")

        if resume_optimizer and "optimizer_state_dict" in ckpt:
            print("  Loading optimizer state")
            # trainer is created below, so optimizer state will be loaded after trainer init
        else:
            print("  Optimizer state not loaded (fresh optimizer for finetune)")

    # Train
    trainer = FlowMatchingTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        lr=lr,
        device=device,
        future_len=future_len,
        joint_pos_dim=JOINT_POS_DIM,
        smoothness_weight=smoothness_weight,
        boundary_weight=boundary_weight,
        acc_weight=acc_weight,
        jerk_weight=jerk_weight,
        boundary_overlap_k=boundary_overlap_k,
        boundary_vel_weight=boundary_vel_weight,
        boundary_t_min=boundary_t_min,
        boundary_t_power=boundary_t_power,
    )

    if ckpt is not None and resume_from and resume_optimizer:
        trainer.optimizer.load_state_dict(ckpt["optimizer_state_dict"])

    print(f"\nStarting training for {num_epochs} epochs from epoch {start_epoch}...")
    trainer.train(num_epochs=num_epochs, save_path=save_path, start_epoch=start_epoch)

    print("\nTraining complete!")


if __name__ == "__main__":
    main()
