from pathlib import Path

import numpy as np
import torch

FULL_BODY_NAMES = (
    "pelvis",
    "left_hip_pitch_link",
    "left_hip_roll_link",
    "left_hip_yaw_link",
    "left_knee_link",
    "left_ankle_pitch_link",
    "left_ankle_roll_link",
    "right_hip_pitch_link",
    "right_hip_roll_link",
    "right_hip_yaw_link",
    "right_knee_link",
    "right_ankle_pitch_link",
    "right_ankle_roll_link",
    "waist_yaw_link",
    "waist_roll_link",
    "torso_link",
    "left_shoulder_pitch_link",
    "left_shoulder_roll_link",
    "left_shoulder_yaw_link",
    "left_elbow_link",
    "left_wrist_roll_link",
    "left_wrist_pitch_link",
    "left_wrist_yaw_link",
    "right_shoulder_pitch_link",
    "right_shoulder_roll_link",
    "right_shoulder_yaw_link",
    "right_elbow_link",
    "right_wrist_roll_link",
    "right_wrist_pitch_link",
    "right_wrist_yaw_link",
)

KEY_BODY_NAMES = (
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
)

EE_BODY_NAMES = (
    "left_ankle_roll_link",
    "right_ankle_roll_link",
    "left_wrist_yaw_link",
    "right_wrist_yaw_link",
)


@torch.jit.script
def quat_apply_inverse(quat: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    """Apply an inverse quaternion rotation to a vector.

    Args:
        quat: The quaternion in (w, x, y, z). Shape is (..., 4).
        vec: The vector in (x, y, z). Shape is (..., 3).

    Returns:
        The rotated vector in (x, y, z). Shape is (..., 3).
    """
    # store shape
    shape = vec.shape
    # reshape to (N, 3) for multiplication
    quat = quat.reshape(-1, 4)
    vec = vec.reshape(-1, 3)
    # extract components from quaternions
    xyz = quat[:, 1:]
    t = xyz.cross(vec, dim=-1) * 2
    return (vec - quat[:, 0:1] * t + xyz.cross(t, dim=-1)).view(shape)


@torch.jit.script
def normalize(x: torch.Tensor, eps: float = 1e-9) -> torch.Tensor:
    """Normalizes a given input tensor to unit length.

    Args:
        x: Input tensor of shape (N, dims).
        eps: A small value to avoid division by zero. Defaults to 1e-9.

    Returns:
        Normalized tensor of shape (N, dims).
    """
    return x / x.norm(p=2, dim=-1).clamp(min=eps, max=None).unsqueeze(-1)


@torch.jit.script
def yaw_quat(quat: torch.Tensor) -> torch.Tensor:
    """Extract the yaw component of a quaternion.

    Args:
        quat: The orientation in (w, x, y, z). Shape is (..., 4)

    Returns:
        A quaternion with only yaw component.
    """
    shape = quat.shape
    quat_yaw = quat.view(-1, 4)
    qw = quat_yaw[:, 0]
    qx = quat_yaw[:, 1]
    qy = quat_yaw[:, 2]
    qz = quat_yaw[:, 3]
    yaw = torch.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
    quat_yaw = torch.zeros_like(quat_yaw)
    quat_yaw[:, 3] = torch.sin(yaw / 2)
    quat_yaw[:, 0] = torch.cos(yaw / 2)
    quat_yaw = normalize(quat_yaw)
    return quat_yaw.view(shape)


class MotionLoader:
    def __init__(self, motion_file: str, device: str = "cpu") -> None:
        self.device = device
        motion_path = Path(motion_file)

        if motion_path.is_dir():
            motion_path_list = list(motion_path.glob("*.npz"))
        else:
            assert motion_path.is_file()
            motion_path_list = [motion_path]
        motion_path_list.sort()

        _idx = 0
        clip_id_head = []
        clip_id_tail = []
        clip_id_list = []
        data_list = []
        for clip_id, clip_file in enumerate(motion_path_list):
            try:
                clip_data = np.load(clip_file)
            except Exception:
                continue
            data_list.append(clip_data)
            mo_len = len(clip_data["joint_pos"])
            clip_id_head.append(_idx)
            _idx += mo_len
            clip_id_tail.append(_idx)
            clip_id_list.append(np.ones(mo_len) * clip_id)

        # clip ids
        self.clip_id_head = torch.tensor(clip_id_head, dtype=torch.long, device=device)
        self.clip_id_tail = torch.tensor(clip_id_tail, dtype=torch.long, device=device)
        self.clip_ids = torch.tensor(
            np.concatenate(clip_id_list), dtype=torch.long, device=device
        )

        # motion data
        mo_keys = data_list[0].keys()
        data = {
            k: np.concatenate([d[k] for d in data_list]) for k in mo_keys if k != "fps"
        }

        self.joint_pos = torch.tensor(
            data["joint_pos"], dtype=torch.float32, device=device
        )
        self.joint_vel = torch.tensor(
            data["joint_vel"], dtype=torch.float32, device=device
        )
        self._body_pos_w = torch.tensor(
            data["body_pos_w"], dtype=torch.float32, device=device
        )
        self._body_quat_w = torch.tensor(
            data["body_quat_w"], dtype=torch.float32, device=device
        )
        self._body_lin_vel_w = torch.tensor(
            data["body_lin_vel_w"], dtype=torch.float32, device=device
        )
        self._body_ang_vel_w = torch.tensor(
            data["body_ang_vel_w"], dtype=torch.float32, device=device
        )
        self._body_indexes = torch.tensor(
            [FULL_BODY_NAMES.index(n) for n in KEY_BODY_NAMES]
        )
        self.num_bodies = len(self._body_indexes)
        self.time_step_total = self.joint_pos.shape[0]
        self.gravity_vec_w = torch.tensor([0.0, 0.0, -1.0], device=self.device)[
            None
        ].expand((self.time_step_total, -1))

        self.ee_body_ids = [KEY_BODY_NAMES.index(n) for n in EE_BODY_NAMES]

    @property
    def body_pos_w(self) -> torch.Tensor:
        return self._body_pos_w[:, self._body_indexes]

    @property
    def body_quat_w(self) -> torch.Tensor:
        return self._body_quat_w[:, self._body_indexes]

    @property
    def body_lin_vel_w(self) -> torch.Tensor:
        return self._body_lin_vel_w[:, self._body_indexes]

    @property
    def body_ang_vel_w(self) -> torch.Tensor:
        return self._body_ang_vel_w[:, self._body_indexes]

    @property
    def root_link_pos_w(self) -> torch.Tensor:
        return self.body_pos_w[:, 0]

    @property
    def root_link_quat_w(self) -> torch.Tensor:
        return self.body_quat_w[:, 0]

    @property
    def ee_pos_b(self) -> torch.Tensor:
        root_pos_w = self.root_link_pos_w[:, None]
        root_quat_w = self.root_link_quat_w[:, None]
        ee_pos_w = self.body_pos_w[:, self.ee_body_ids]
        ee_pos_b = quat_apply_inverse(
            root_quat_w.expand(-1, len(self.ee_body_ids), -1),
            ee_pos_w - root_pos_w,
        )
        return ee_pos_b

    @property
    def projected_gravity_b(self) -> torch.Tensor:
        """Gravity vector projected into body frame. Shape (num_envs, 3)."""
        return quat_apply_inverse(self.root_link_quat_w, self.gravity_vec_w)

    @property
    def root_link_lin_vel_w(self) -> torch.Tensor:
        """Root link linear velocity in world frame. Shape (num_envs, 3)."""
        return self.body_lin_vel_w[:, 0]

    @property
    def root_link_ang_vel_w(self) -> torch.Tensor:
        """Root link angular velocity in world frame. Shape (num_envs, 3)."""
        return self.body_ang_vel_w[:, 0]

    @property
    def root_link_lin_vel_b(self) -> torch.Tensor:
        """Root link linear velocity in body frame. Shape (num_envs, 3)."""
        return quat_apply_inverse(self.root_link_quat_w, self.root_link_lin_vel_w)

    @property
    def root_link_ang_vel_b(self) -> torch.Tensor:
        """Root link angular velocity in body frame. Shape (num_envs, 3)."""
        return quat_apply_inverse(self.root_link_quat_w, self.root_link_ang_vel_w)

    @property
    def navi_pos_w(self) -> torch.Tensor:
        navi_pos_w_ = self.body_pos_w[:, 0].clone()
        navi_pos_w_[:, 2] = 0.0
        return navi_pos_w_

    @property
    def navi_quat_w(self) -> torch.Tensor:
        return yaw_quat(self.body_quat_w[:, 0])

    @property
    def body_lin_vel_navi(self):
        return quat_apply_inverse(
            self.navi_quat_w[:, None].expand(-1, self.num_bodies, -1),
            self.body_lin_vel_w,
        )

    @property
    def body_ang_vel_navi(self):
        return quat_apply_inverse(
            self.navi_quat_w[:, None].expand(-1, self.num_bodies, -1),
            self.body_ang_vel_w,
        )
