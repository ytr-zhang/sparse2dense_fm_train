"""
MuJoCo Dual-Robot Visualization for Flow Matching Evaluation
Simultaneously visualize ground truth (blue) and policy prediction (orange)
with time-aligned playback.

Loads only a single motion clip — no full dataset construction needed.

Usage:
    python -m src.sparse2dense.scripts.evaluate_flow_matching \
        checkpoint_path=checkpoints/v4/best_model.pt \
        [clip_id=0] [frame_offset=50] [speed=1.0] \
        [inference_mode=overlap_blend] [inference_stride=5] [inference_blend=cosine]

Controls:
    SPACE   - pause/resume
    R       - restart current clip
    N       - next random clip+offset
    Q/ESC   - quit
"""
import numpy as np
import torch
import torch.nn as nn
import mujoco
import mujoco.viewer
import sys
import time
from pathlib import Path

from src.sparse2dense.scripts.flow_matching_train import (
    FlowMatchingMLP,
    normalize,
    unnormalize,
    JOINT_POS_START,
    JOINT_POS_END,
    JOINT_POS_DIM,
    MOTION_STATE_DIM,
)
from src.sparse2dense.scripts.flow_matching_train_v5 import sample_action_chunks
from src.sparse2dense.motion.motion_process import MotionLoader, KEY_BODY_NAMES
from src.sparse2dense.utils.lab_api import matrix_from_quat, subtract_frame_transforms


# ============================================================================
# Helpers
# ============================================================================

# Joint order in our dataset's joint_pos (29 DOFs) — matches MuJoCo hinge order
JOINT_NAMES_29 = [
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]


def build_joint_index_map(mj_model, prefix: str):
    """Build mapping: data_joint_idx -> qposadr in MuJoCo model.

    Returns:
        qpos_addrs: list of 29 qpos addresses for this robot's hinge joints
        free_qposadr: qpos start address for the free joint (7 DOFs: pos[3] + quat[4])
    """
    qpos_addrs = [None] * 29
    free_qposadr = None
    for i in range(mj_model.njnt):
        name = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_JOINT, i)
        if name == f"{prefix}_floating_base_joint":
            free_qposadr = mj_model.jnt_qposadr[i]
        for data_idx, jname in enumerate(JOINT_NAMES_29):
            if name == f"{prefix}_{jname}":
                qpos_addrs[data_idx] = mj_model.jnt_qposadr[i]
                break
    assert all(a is not None for a in qpos_addrs), f"Missing joints for {prefix}"
    assert free_qposadr is not None, f"Free joint not found for {prefix}"
    return qpos_addrs, free_qposadr


def set_robot_pose(mj_data, qpos_addrs, free_qposadr, joint_pos, root_pos, root_quat):
    """Set a robot's qpos from our data format.

    Args:
        joint_pos: (29,) array of joint angles
        root_pos: (3,) world position
        root_quat: (4,) quaternion (w, x, y, z)
    """
    # Free joint: [x, y, z, qw, qx, qy, qz]
    mj_data.qpos[free_qposadr:free_qposadr + 3] = root_pos
    mj_data.qpos[free_qposadr + 3:free_qposadr + 7] = root_quat
    # Hinge joints
    for data_idx, qaddr in enumerate(qpos_addrs):
        mj_data.qpos[qaddr] = joint_pos[data_idx]


# ============================================================================
# Single-sample extraction (fast — no full dataset needed)
# ============================================================================

HISTORY_LEN = 2
FUTURE_LEN = 10
MOTION_LEN = HISTORY_LEN + FUTURE_LEN   # 12 frames per chunk


def extract_single_sample(
    loader: MotionLoader,
    clip_id: int,
    frame_offset: int,
    motion_mean: torch.Tensor,
    motion_std: torch.Tensor,
    command_mean: torch.Tensor,
    command_std: torch.Tensor,
):
    """Extract ONE (condition, target) sample from a specific clip and offset.

    This replicates goal_conditioned_motion_chunk logic for a single window,
    avoiding the O(all_clips × all_frames) cost.

    Returns:
        condition: (condition_dim,)  normalized
        target:    (future_len * motion_dim,) normalized
        raw_motion_state: (MOTION_LEN, 65) unnormalized motion state
    """
    head = loader.clip_id_head[clip_id]
    tail = loader.clip_id_tail[clip_id]
    clip_len = int((tail - head).item())
    assert frame_offset + MOTION_LEN <= clip_len, (
        f"frame_offset {frame_offset} + {MOTION_LEN} > clip_len {clip_len}"
    )

    # Global frame indices for the 12-frame window  (shape: (12,))
    m_ids = torch.arange(MOTION_LEN) + head + frame_offset

    # --- motion state (12, 65) ---
    m_state = torch.cat(
        [
            loader.root_link_pos_w[m_ids, ..., 2, None],        # height     (12,1)
            loader.projected_gravity_b[m_ids],                   # gravity    (12,3)
            loader.body_lin_vel_navi[m_ids, 0, :2],              # lin_vel_xy (12,2)
            loader.body_ang_vel_navi[m_ids, 0, 2, None],         # ang_vel_z  (12,1)
            loader.joint_pos[m_ids],                             # joint_pos  (12,29)
            loader.joint_vel[m_ids],                             # joint_vel  (12,29)
        ],
        dim=-1,
    )  # (12, 65)

    # --- command ---
    future_end_id = m_ids[-1]   # scalar
    lin_vel  = loader.body_lin_vel_navi[m_ids, 0, :2]   # (12,2)
    ang_vel  = loader.body_ang_vel_navi[m_ids, 0, 2]    # (12,)
    cmd_lin_vel = lin_vel[HISTORY_LEN:].mean(dim=0)      # (2,)
    cmd_ang_vel = ang_vel[HISTORY_LEN:].mean(dim=0).unsqueeze(0)  # (1,)

    height = loader.root_link_pos_w[m_ids, ..., 2, None]  # (12,1)
    future_height = height[HISTORY_LEN:].mean(dim=0)       # (1,)

    motion_anchor_id = KEY_BODY_NAMES.index("torso_link")
    motion_hand_ids = [
        KEY_BODY_NAMES.index(n)
        for n in ("left_wrist_yaw_link", "right_wrist_yaw_link")
    ]

    anchor_quat = loader.body_quat_w[future_end_id, motion_anchor_id].unsqueeze(0)  # (1,4)
    anchor_quat = anchor_quat / (anchor_quat.norm(dim=-1, keepdim=True) + 1e-8)

    target_quat = loader.body_quat_w[future_end_id][motion_hand_ids]  # (2,4)
    target_quat = target_quat / (target_quat.norm(dim=-1, keepdim=True) + 1e-8)

    hands_pos_anchor, hands_quat_anchor = subtract_frame_transforms(
        loader.body_pos_w[future_end_id, motion_anchor_id].unsqueeze(0).expand(len(motion_hand_ids), -1),
        anchor_quat.expand(len(motion_hand_ids), -1),
        loader.body_pos_w[future_end_id][motion_hand_ids],
        target_quat,
    )

    cmd_hands_mat = matrix_from_quat(hands_quat_anchor)

    command = torch.cat(
        [
            cmd_lin_vel,                                        # (2,)
            cmd_ang_vel,                                        # (1,)
            future_height,                                      # (1,)
            loader.projected_gravity_b[future_end_id],          # (3,)
            hands_pos_anchor.flatten(),                         # (6,)
            cmd_hands_mat[..., :2].flatten(),                   # (12,)
        ],
        dim=-1,
    )  # (25,)

    # --- normalize ---
    m_state_norm = normalize(m_state, motion_mean, motion_std)
    command_norm = normalize(command, command_mean, command_std)

    history = m_state_norm[:HISTORY_LEN].flatten()                # (2*65,)
    target  = m_state_norm[HISTORY_LEN:].flatten()                # (10*65,)
    condition = torch.cat([command_norm, history], dim=-1)         # (25 + 130,)

    # Also extract root body pose for visualization (12 frames)
    # body_pos_w uses KEY_BODY_NAMES indexing, root = index 0
    root_pos_w = loader.body_pos_w[m_ids, 0].clone()      # (12, 3)
    root_quat_w = loader.body_quat_w[m_ids, 0].clone()    # (12, 4) in (w,x,y,z)

    return condition, target, m_state, root_pos_w, root_quat_w


def prepare_chunk_playback_data(
    loader: MotionLoader,
    model: nn.Module,
    clip_id: int,
    frame_offset: int,
    norm_stats: dict,
    device: str = "cuda",
    max_chunks: int = 50,
    inference_batch_size: int = 64,
    inference_mode: str = "overlap_blend",
    inference_stride: int = 5,
    inference_blend: str = "cosine",
):
    """Chunk-based evaluation: predict one 10-frame chunk at a time,
    play ALL 10 predicted frames, then advance by FUTURE_LEN and repeat.

    Each chunk uses GT history (open-loop), matching real deployment:
      - Every 10 frames (200ms @50Hz), call the policy once
      - Execute the full 10-frame action chunk

    Returns dict with (total_frames, ...) arrays for GT and pred.
    """
    motion_mean = norm_stats["motion_mean"]
    motion_std  = norm_stats["motion_std"]
    command_mean = norm_stats["command_mean"]
    command_std  = norm_stats["command_std"]

    head = loader.clip_id_head[clip_id]
    tail = loader.clip_id_tail[clip_id]
    clip_len = int((tail - head).item())

    # Valid chunk starts satisfy: start + MOTION_LEN <= clip_len
    available_span = clip_len - frame_offset - MOTION_LEN
    assert available_span >= 0, f"Clip {clip_id} too short for offset {frame_offset}"

    if inference_mode == "hard":
        chunk_stride = FUTURE_LEN
    elif inference_mode == "overlap_blend":
        chunk_stride = inference_stride
    else:
        raise ValueError(
            f"Unsupported inference_mode: {inference_mode}. Use 'hard' or 'overlap_blend'."
        )

    num_chunks = min((available_span // chunk_stride) + 1, max_chunks)
    assert num_chunks > 0, f"Clip {clip_id} too short for offset {frame_offset}"

    JP_S, JP_E = JOINT_POS_START, JOINT_POS_END  # joint_pos slice in motion state

    # --- Phase 1: extract conditions and GT for each chunk ---
    print(
        f"  Extracting {num_chunks} chunks (len={FUTURE_LEN}, stride={chunk_stride}, "
        f"mode={inference_mode}) ..."
    )
    all_conditions = []

    for chunk_i in range(num_chunks):
        offset = frame_offset + chunk_i * chunk_stride
        condition, _target, raw_motion, root_pos_w, root_quat_w = extract_single_sample(
            loader, clip_id, offset,
            motion_mean, motion_std, command_mean, command_std,
        )
        all_conditions.append(condition)

    # --- Phase 2: batched model inference ---
    conditions = torch.stack(all_conditions)  # (num_chunks, cond_dim)
    print(
        f"  Running batched inference ({num_chunks} chunks, batch_size={inference_batch_size}, "
        f"mode={inference_mode}) ..."
    )

    pred_flat = sample_action_chunks(
        model=model,
        conditions=conditions,
        future_len=FUTURE_LEN,
        joint_pos_dim=JOINT_POS_DIM,
        num_steps=20,
        inference_mode=inference_mode,
        stride=inference_stride,
        blend=inference_blend,
        batch_size=inference_batch_size,
        device=device,
    ).cpu()

    total_frames = int(pred_flat.shape[0])

    # GT timeline aligned to policy playback timeline
    gt_start = int(head.item()) + frame_offset + HISTORY_LEN
    gt_ids = torch.arange(total_frames) + gt_start
    gt_joint_pos = loader.joint_pos[gt_ids].cpu().numpy()
    gt_root_pos = loader.body_pos_w[gt_ids, 0].cpu().numpy()
    gt_root_quat = loader.body_quat_w[gt_ids, 0].cpu().numpy()

    # Unnormalize: output is joint_pos only (29 dims per frame)
    target_mean = motion_mean[JP_S:JP_E]  # (29,)
    target_std  = motion_std[JP_S:JP_E]   # (29,)
    pred_all_frames = unnormalize(pred_flat, target_mean, target_std).numpy()

    return {
        "gt_joint_pos":  gt_joint_pos,                          # (total_frames, 29)
        "pred_joint_pos": pred_all_frames,                      # (total_frames, 29)
        "gt_root_pos":   gt_root_pos,                           # (total_frames, 3)
        "gt_root_quat":  gt_root_quat,                          # (total_frames, 4) wxyz
        "total_frames":  total_frames,
        "num_chunks":    num_chunks,
        "chunk_stride":  chunk_stride,
        "inference_mode": inference_mode,
    }


def compute_chunk_jitter_metrics(
    gt_joint_pos: np.ndarray,
    pred_joint_pos: np.ndarray,
    boundary_stride: int = FUTURE_LEN,
):
    """Compute intra-chunk and inter-chunk frame-difference statistics."""
    assert gt_joint_pos.shape == pred_joint_pos.shape
    total_frames = gt_joint_pos.shape[0]
    if total_frames < 2:
        return None

    pred_step = np.linalg.norm(pred_joint_pos[1:] - pred_joint_pos[:-1], axis=1)
    gt_step = np.linalg.norm(gt_joint_pos[1:] - gt_joint_pos[:-1], axis=1)

    step_idx = np.arange(total_frames - 1)
    inter_mask = (step_idx % boundary_stride) == (boundary_stride - 1)
    intra_mask = ~inter_mask

    pred_intra = pred_step[intra_mask]
    pred_inter = pred_step[inter_mask]
    gt_intra = gt_step[intra_mask]
    gt_inter = gt_step[inter_mask]

    eps = 1e-8
    metrics = {
        "total_frames": int(total_frames),
        "num_boundaries": int(inter_mask.sum()),
        "gt_intra_mean": float(np.mean(gt_intra)),
        "gt_inter_mean": float(np.mean(gt_inter)),
        "pred_intra_mean": float(np.mean(pred_intra)),
        "pred_inter_mean": float(np.mean(pred_inter)),
    }
    metrics["gt_inter_over_intra"] = metrics["gt_inter_mean"] / (metrics["gt_intra_mean"] + eps)
    metrics["pred_inter_over_intra"] = metrics["pred_inter_mean"] / (metrics["pred_intra_mean"] + eps)
    metrics["pred_over_gt_intra"] = metrics["pred_intra_mean"] / (metrics["gt_intra_mean"] + eps)
    metrics["pred_over_gt_inter"] = metrics["pred_inter_mean"] / (metrics["gt_inter_mean"] + eps)
    return metrics


def print_chunk_jitter_report(metrics: dict, title: str = "Chunk jitter diagnostics"):
    if metrics is None:
        print("No jitter metrics available (not enough frames).")
        return

    print("\n" + "-" * 70)
    print(title)
    print("-" * 70)
    print(
        f"frames={metrics['total_frames']}, boundaries={metrics['num_boundaries']} "
        f"(chunk_len={FUTURE_LEN})"
    )
    print("[Mean frame-step norm]")
    print(
        f"  GT   intra={metrics['gt_intra_mean']:.6f} "
        f"inter={metrics['gt_inter_mean']:.6f} "
        f"inter/intra={metrics['gt_inter_over_intra']:.3f}"
    )
    print(
        f"  Pred intra={metrics['pred_intra_mean']:.6f} "
        f"inter={metrics['pred_inter_mean']:.6f} "
        f"inter/intra={metrics['pred_inter_over_intra']:.3f}"
    )
    print("[Pred vs GT]")
    print(
        f"  intra ratio={metrics['pred_over_gt_intra']:.3f}x, "
        f"inter ratio={metrics['pred_over_gt_inter']:.3f}x"
    )
    print("-" * 70)


# ============================================================================
# MuJoCo Viewer
# ============================================================================

def run_mujoco_visualization(
    checkpoint_path: str,
    data_path: str = "src/sparse2dense/motion/20260210livingroom_forlab",
    clip_id: int = 0,
    frame_offset: int = 50,
    speed: float = 1.0,
    device: str = "cuda",
    analyze_only: bool = False,
    inference_mode: str = "overlap_blend",
    inference_stride: int = 5,
    inference_blend: str = "cosine",
):
    """Launch MuJoCo viewer with dual-robot visualization."""

    print("=" * 70)
    print("MuJoCo Dual-Robot Visualization")
    print("  Blue/transparent = Ground Truth (dataset)")
    print("  Orange/red       = Policy Prediction")
    print(f"  Inference mode   = {inference_mode}")
    print("=" * 70)

    # --- Load MotionLoader (fast: just reads .npz) ---
    print(f"\nLoading motion data: {data_path}")
    loader = MotionLoader(data_path, device="cpu")
    num_clips = len(loader.clip_id_head)
    print(f"  {num_clips} clips loaded")

    # --- Load normalization stats (fast: small .npz) ---
    norm_path = f"{data_path}_chunk_normalize.npz"
    print(f"Loading normalization stats: {norm_path}")
    nd = np.load(norm_path)
    norm_stats = {
        "motion_mean": torch.from_numpy(nd["motion_mean"]),
        "motion_std":  torch.from_numpy(nd["motion_std"]),
        "command_mean": torch.from_numpy(nd["command_mean"]),
        "command_std":  torch.from_numpy(nd["command_std"]),
    }

    # Infer dimensions from normalization stats
    motion_dim = norm_stats["motion_mean"].shape[0]  # 65
    command_dim = norm_stats["command_mean"].shape[0]  # 25
    condition_dim = command_dim + HISTORY_LEN * motion_dim
    output_dim = FUTURE_LEN * JOINT_POS_DIM  # 10 × 29 = 290 (joint_pos only)

    # --- Load model checkpoint ---
    print(f"\nLoading checkpoint: {checkpoint_path}")
    net = FlowMatchingMLP(
        condition_dim=condition_dim,
        output_dim=output_dim,
        hidden_dim=512,
        num_blocks=8,
        time_embed_dim=128,
    )
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    net.load_state_dict(ckpt["model_state_dict"])
    net = net.to(device)
    net.eval()
    print(f"  Loaded model from epoch {ckpt['epoch']}")

    # --- Load MuJoCo scene ---
    xml_path = str(Path(__file__).resolve().parent.parent / "g1_xml" / "scene_dual_29dof.xml")
    print(f"\nLoading MuJoCo scene: {xml_path}")
    mj_model = mujoco.MjModel.from_xml_path(xml_path)
    mj_data = mujoco.MjData(mj_model)

    # Build joint maps
    gt_qpos_addrs, gt_free_adr = build_joint_index_map(mj_model, "gt")
    pred_qpos_addrs, pred_free_adr = build_joint_index_map(mj_model, "pred")

    # --- Helper: max valid offset for a clip ---
    def max_offset(cid):
        cl = int((loader.clip_id_tail[cid] - loader.clip_id_head[cid]).item())
        return cl - MOTION_LEN

    # Clamp initial offset
    frame_offset = min(frame_offset, max_offset(clip_id))

    # --- Prepare initial data ---
    print(f"\nPreparing clip {clip_id}, frame_offset {frame_offset} ...")
    vis_data = prepare_chunk_playback_data(
        loader,
        net,
        clip_id,
        frame_offset,
        norm_stats,
        device,
        inference_mode=inference_mode,
        inference_stride=inference_stride,
        inference_blend=inference_blend,
    )

    gt_all_joints = vis_data["gt_joint_pos"]        # (total_frames, 29)
    pred_all_joints = vis_data["pred_joint_pos"]    # (total_frames, 29)
    gt_root_pos = vis_data["gt_root_pos"]           # (total_frames, 3)
    gt_root_quat = vis_data["gt_root_quat"]         # (total_frames, 4) wxyz
    total_frames = vis_data["total_frames"]
    num_chunks = vis_data["num_chunks"]
    chunk_stride = vis_data["chunk_stride"]

    metrics = compute_chunk_jitter_metrics(
        gt_all_joints,
        pred_all_joints,
        boundary_stride=chunk_stride,
    )
    print_chunk_jitter_report(metrics, title=f"Chunk jitter @ clip {clip_id}, offset {frame_offset}")

    if analyze_only:
        print("Analyze-only mode: skip MuJoCo viewer.")
        return

    # Playback state
    frame_idx = 0
    paused = False
    data_fps = 50.0
    frame_dt = 1.0 / (data_fps * speed)

    print(
        f"  {num_chunks} chunks (len={FUTURE_LEN}, stride={chunk_stride}) "
        f"= {total_frames} total frames"
    )
    print(f"  Playback speed: {speed}x ({data_fps * speed:.0f} fps)")
    print(f"\nControls:  SPACE=pause  N=next random  R=restart  Q=quit\n")

    def set_frame(fi):
        # GT robot: real root pose from data, shifted to y=+0.8
        gt_pos = gt_root_pos[fi].copy()
        gt_pos[1] += 0.8
        gt_quat = gt_root_quat[fi]
        set_robot_pose(mj_data, gt_qpos_addrs, gt_free_adr, gt_all_joints[fi], gt_pos, gt_quat)

        # Pred robot: same root pose but shifted to y=-0.8
        pred_pos = gt_root_pos[fi].copy()
        pred_pos[1] -= 0.8
        set_robot_pose(mj_data, pred_qpos_addrs, pred_free_adr, pred_all_joints[fi], pred_pos, gt_quat)
        mujoco.mj_forward(mj_model, mj_data)

    def load_new_random():
        nonlocal clip_id, frame_offset, vis_data
        nonlocal gt_all_joints, pred_all_joints
        nonlocal gt_root_pos, gt_root_quat
        nonlocal total_frames, num_chunks, frame_idx

        clip_id = np.random.randint(num_clips)
        mo = max_offset(clip_id)
        frame_offset = np.random.randint(0, max(mo, 1))
        print(f"  Loading clip {clip_id}, offset {frame_offset} ...")

        vis_data = prepare_chunk_playback_data(loader, net, clip_id, frame_offset, norm_stats, device)
        gt_all_joints = vis_data["gt_joint_pos"]
        pred_all_joints = vis_data["pred_joint_pos"]
        gt_root_pos = vis_data["gt_root_pos"]
        gt_root_quat = vis_data["gt_root_quat"]
        total_frames = vis_data["total_frames"]
        num_chunks = vis_data["num_chunks"]
        metrics = compute_chunk_jitter_metrics(gt_all_joints, pred_all_joints)
        print_chunk_jitter_report(metrics, title=f"Chunk jitter @ clip {clip_id}, offset {frame_offset}")
        frame_idx = 0

    quit_flag = [False]

    def key_callback(keycode):
        nonlocal paused, frame_idx
        if keycode == ord(' '):
            paused = not paused
            print(f"  {'Paused' if paused else 'Playing'}")
        elif keycode in (ord('N'), ord('n')):
            load_new_random()
        elif keycode in (ord('R'), ord('r')):
            frame_idx = 0
            print(f"  Restarted")
        elif keycode in (ord('Q'), ord('q'), 256):
            quit_flag[0] = True

    set_frame(0)

    with mujoco.viewer.launch_passive(mj_model, mj_data, key_callback=key_callback) as viewer:
        last_time = time.time()

        while viewer.is_running() and not quit_flag[0]:
            now = time.time()
            if not paused and (now - last_time) >= frame_dt:
                frame_idx = (frame_idx + 1) % total_frames
                set_frame(frame_idx)
                last_time = now

                if frame_idx % chunk_stride == 0:
                    chunk_i = frame_idx // chunk_stride
                    if chunk_i == 0:
                        print(f"  >> Loop restart")
                    else:
                        print(f"  >> Chunk {chunk_i}/{num_chunks}")

            viewer.sync()
            time.sleep(0.001)

    print("\nViewer closed.")


# ============================================================================
# Main
# ============================================================================

def main():
    checkpoint_path = "checkpoints/v5/best_model.pt"
    data_path = "src/sparse2dense/motion/20260210livingroom_forlab"
    clip_id = 0
    frame_offset = 50
    speed = 1.0
    device = "cuda" if torch.cuda.is_available() else "cpu"
    analyze_only = False
    inference_mode = "overlap_blend"
    inference_stride = 5
    inference_blend = "cosine"

    for arg in sys.argv[1:]:
        if "=" in arg:
            key, value = arg.split("=", 1)
            if key == "checkpoint_path":
                checkpoint_path = value
            elif key == "data_path":
                data_path = value
            elif key == "clip_id":
                clip_id = int(value)
            elif key == "frame_offset":
                frame_offset = int(value)
            elif key == "speed":
                speed = float(value)
            elif key == "device":
                device = value
            elif key == "analyze_only":
                analyze_only = value.lower() in ("1", "true", "yes", "y")
            elif key == "inference_mode":
                inference_mode = value
            elif key == "inference_stride":
                inference_stride = int(value)
            elif key == "inference_blend":
                inference_blend = value

    run_mujoco_visualization(
        checkpoint_path=checkpoint_path,
        data_path=data_path,
        clip_id=clip_id,
        frame_offset=frame_offset,
        speed=speed,
        device=device,
        analyze_only=analyze_only,
        inference_mode=inference_mode,
        inference_stride=inference_stride,
        inference_blend=inference_blend,
    )


if __name__ == "__main__":
    main()
