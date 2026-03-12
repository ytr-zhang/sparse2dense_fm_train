import numpy as np
import torch

from typing import Tuple

from torch.utils.data import Dataset

from src.sparse2dense.motion.motion_process import MotionLoader, KEY_BODY_NAMES
from src.sparse2dense.utils.lab_api import matrix_from_quat, subtract_frame_transforms


def goal_conditioned_motion_state(motion_loader: MotionLoader, motion_len: int = 3):
    num_clips = len(motion_loader.clip_id_head)
    future_start = motion_len // 2

    motion_state_list = []
    command_list = []
    for clip_id in range(num_clips):
        clip_head = motion_loader.clip_id_head[clip_id]
        clip_tail = motion_loader.clip_id_tail[clip_id]
        clip_len = clip_tail - clip_head
        num_motion_states = int(clip_len.item()) - motion_len + 1
        if num_motion_states <= 0:
            continue  # Skip clips shorter than the window size

        offset = torch.arange(motion_len, device=clip_head.device)
        m_ids_rel = (
            torch.arange(num_motion_states, device=clip_head.device)[:, None]
            + offset[None, :]
        )
        m_ids = m_ids_rel + clip_head

        # Extract State
        m_state = torch.cat(
            [
                motion_loader.root_link_pos_w[m_ids, ..., 2, None],
                motion_loader.projected_gravity_b[m_ids],
                motion_loader.body_lin_vel_navi[m_ids, 0, :2],
                motion_loader.body_ang_vel_navi[m_ids, 0, 2, None],
                motion_loader.joint_pos[m_ids],
                motion_loader.joint_vel[m_ids],
                # motion_loader.ee_pos_b[m_ids].flatten(-2),
            ],
            dim=-1,
        )

        motion_state_list.append(m_state)

        future_end = m_ids[:, -1]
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

        # 3. Normalize Quaternions to prevent Division by Zero / NaN in helper functions
        anchor_quat = motion_loader.body_quat_w[future_end, motion_anchor_id, None]
        anchor_quat = anchor_quat / (anchor_quat.norm(dim=-1, keepdim=True) + 1e-8)

        target_quat = motion_loader.body_quat_w[future_end][:, motion_hand_ids]
        target_quat = target_quat / (target_quat.norm(dim=-1, keepdim=True) + 1e-8)

        hands_pos_anchor, hands_quat_anchor = subtract_frame_transforms(
            motion_loader.body_pos_w[future_end, motion_anchor_id, None].expand(
                -1, len(motion_hand_ids), -1
            ),
            anchor_quat.expand(-1, len(motion_hand_ids), -1),  # Use normalized
            motion_loader.body_pos_w[future_end][:, motion_hand_ids],
            target_quat,  # Use normalized
        )

        cmd_hands_pos = hands_pos_anchor
        cmd_hands_mat = matrix_from_quat(hands_quat_anchor)

        kpt_command = torch.cat(
            [
                cmd_lin_vel,
                cmd_ang_vel[..., None],
                future_height,
                motion_loader.projected_gravity_b[future_end],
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


class CommandMotionDataset(Dataset):
    def __init__(self, data_path: str, motion_len: int = 3):
        super().__init__()
        self.loader = MotionLoader(data_path, device="cpu")
        raw_motion_state, raw_command = goal_conditioned_motion_state(
            self.loader, motion_len
        )
        motion_mean = raw_motion_state.mean(dim=[0, 1])
        motion_std = raw_motion_state.std(dim=[0, 1])
        command_mean = raw_command.mean(dim=0)
        command_std = raw_command.std(dim=0)
        np.savez(
            f"{data_path}_normalize.npz",
            motion_mean=motion_mean.cpu().numpy(),
            motion_std=motion_std.cpu().numpy(),
            command_mean=command_mean.cpu().numpy(),
            command_std=command_std.cpu().numpy(),
        )
        self.motion_state = normalize(raw_motion_state, motion_mean, motion_std)
        self.command = normalize(raw_command, command_mean, command_std)

    def __len__(self) -> int:
        return self.motion_state.shape[0]

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            start_frame: The initial state (t=0). Shape: [Feature_Dim]
            future_trajectory: The ground truth future states (t=1 to T). Shape: [Window_Length-1, Feature_Dim]
        """

        start_motion = self.motion_state[idx, :2, :]
        command = self.command[idx]
        future_trajectory = self.motion_state[idx, 2:, :]
        inp = torch.cat([command, start_motion.flatten(-2)], dim=-1)
        return inp, future_trajectory


def demo_0(motion_path: str):
    mo_dataset = CommandMotionDataset(motion_path)

    for inp, oup in mo_dataset:
        print(inp.shape)


if __name__ == "__main__":
    demo_0("src/sparse2dense/motion/20260210livingroom_forlab")
