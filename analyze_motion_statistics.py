"""
Analyze motion data statistics to determine reasonable thresholds
for excessive frame-to-frame changes and accelerations
"""
import numpy as np
import torch
import matplotlib.pyplot as plt
from pathlib import Path

from src.sparse2dense.motion.motion_process import MotionLoader
from src.sparse2dense.scripts.flow_matching_train_v2 import goal_conditioned_motion_chunk, ActionChunkDataset


def analyze_motion_statistics():
    """Analyze frame-to-frame changes and accelerations in training data"""

    # Load data
    print("Loading motion data...")
    motion_dir = Path("src/sparse2dense/motion/20260210livingroom_forlab")
    motion_loader = MotionLoader(motion_dir, device="cpu")

    # Extract chunks
    print("Extracting motion chunks...")
    motion_state, command = goal_conditioned_motion_chunk(
        motion_loader, history_len=2, future_len=10
    )

    # Create dataset
    dataset = ActionChunkDataset(motion_state, command)
    print(f"Dataset size: {len(dataset)} samples")

    # Collect statistics
    all_frame_changes = []
    all_accelerations = []

    print("Computing statistics...")
    for i in range(min(10000, len(dataset))):  # Sample 10k for speed
        _, target = dataset[i]
        target_frames = target.reshape(10, 65)

        # Frame-to-frame changes (velocity)
        frame_diff = target_frames[1:] - target_frames[:-1]  # [9, 65]
        frame_change_norms = torch.norm(frame_diff, dim=-1).numpy()  # [9]
        all_frame_changes.extend(frame_change_norms)

        # Accelerations (second derivative)
        accel = frame_diff[1:] - frame_diff[:-1]  # [8, 65]
        accel_norms = torch.norm(accel, dim=-1).numpy()  # [8]
        all_accelerations.extend(accel_norms)

    all_frame_changes = np.array(all_frame_changes)
    all_accelerations = np.array(all_accelerations)

    # Compute statistics
    print("\n" + "="*70)
    print("FRAME-TO-FRAME CHANGE STATISTICS")
    print("="*70)
    print(f"Mean:   {all_frame_changes.mean():.4f}")
    print(f"Median: {np.median(all_frame_changes):.4f}")
    print(f"Std:    {all_frame_changes.std():.4f}")
    print(f"Min:    {all_frame_changes.min():.4f}")
    print(f"Max:    {all_frame_changes.max():.4f}")
    print(f"\nPercentiles:")
    for p in [50, 75, 90, 95, 99]:
        val = np.percentile(all_frame_changes, p)
        print(f"  {p}th: {val:.4f}")

    print("\n" + "="*70)
    print("ACCELERATION STATISTICS")
    print("="*70)
    print(f"Mean:   {all_accelerations.mean():.4f}")
    print(f"Median: {np.median(all_accelerations):.4f}")
    print(f"Std:    {all_accelerations.std():.4f}")
    print(f"Min:    {all_accelerations.min():.4f}")
    print(f"Max:    {all_accelerations.max():.4f}")
    print(f"\nPercentiles:")
    for p in [50, 75, 90, 95, 99]:
        val = np.percentile(all_accelerations, p)
        print(f"  {p}th: {val:.4f}")

    # Visualization
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Frame changes histogram
    axes[0, 0].hist(all_frame_changes, bins=100, alpha=0.7, edgecolor='black')
    axes[0, 0].axvline(np.percentile(all_frame_changes, 95), color='r',
                       linestyle='--', label='95th percentile')
    axes[0, 0].axvline(np.percentile(all_frame_changes, 99), color='orange',
                       linestyle='--', label='99th percentile')
    axes[0, 0].set_xlabel('Frame-to-Frame Change (L2 norm)')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].set_title('Distribution of Frame Changes')
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)

    # Frame changes CDF
    sorted_changes = np.sort(all_frame_changes)
    cdf = np.arange(1, len(sorted_changes) + 1) / len(sorted_changes)
    axes[0, 1].plot(sorted_changes, cdf)
    axes[0, 1].axhline(0.95, color='r', linestyle='--', label='95%')
    axes[0, 1].axhline(0.99, color='orange', linestyle='--', label='99%')
    axes[0, 1].set_xlabel('Frame-to-Frame Change')
    axes[0, 1].set_ylabel('Cumulative Probability')
    axes[0, 1].set_title('CDF of Frame Changes')
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)

    # Acceleration histogram
    axes[1, 0].hist(all_accelerations, bins=100, alpha=0.7, edgecolor='black')
    axes[1, 0].axvline(np.percentile(all_accelerations, 95), color='r',
                       linestyle='--', label='95th percentile')
    axes[1, 0].axvline(np.percentile(all_accelerations, 99), color='orange',
                       linestyle='--', label='99th percentile')
    axes[1, 0].set_xlabel('Acceleration (L2 norm)')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].set_title('Distribution of Accelerations')
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.3)

    # Acceleration CDF
    sorted_accel = np.sort(all_accelerations)
    cdf_accel = np.arange(1, len(sorted_accel) + 1) / len(sorted_accel)
    axes[1, 1].plot(sorted_accel, cdf_accel)
    axes[1, 1].axhline(0.95, color='r', linestyle='--', label='95%')
    axes[1, 1].axhline(0.99, color='orange', linestyle='--', label='99%')
    axes[1, 1].set_xlabel('Acceleration')
    axes[1, 1].set_ylabel('Cumulative Probability')
    axes[1, 1].set_title('CDF of Accelerations')
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.3)

    plt.tight_layout()
    output_path = "visualizations/motion_statistics.png"
    Path("visualizations").mkdir(exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n✓ Visualization saved: {output_path}")

    # Recommendations
    print("\n" + "="*70)
    print("THRESHOLD RECOMMENDATIONS")
    print("="*70)

    p95_change = np.percentile(all_frame_changes, 95)
    p99_change = np.percentile(all_frame_changes, 99)
    p95_accel = np.percentile(all_accelerations, 95)
    p99_accel = np.percentile(all_accelerations, 99)

    print(f"\nOption 1 (Conservative - penalize top 5%):")
    print(f"  Frame change threshold: {p95_change:.4f}")
    print(f"  Acceleration threshold: {p95_accel:.4f}")
    print(f"  → Penalizes 5% of training data")

    print(f"\nOption 2 (Aggressive - penalize top 1%):")
    print(f"  Frame change threshold: {p99_change:.4f}")
    print(f"  Acceleration threshold: {p99_accel:.4f}")
    print(f"  → Penalizes only 1% of training data (outliers)")

    print(f"\nOption 3 (Adaptive - use mean + 2*std):")
    mean_change = all_frame_changes.mean()
    std_change = all_frame_changes.std()
    mean_accel = all_accelerations.mean()
    std_accel = all_accelerations.std()
    print(f"  Frame change threshold: {mean_change + 2*std_change:.4f}")
    print(f"  Acceleration threshold: {mean_accel + 2*std_accel:.4f}")
    print(f"  → Penalizes ~2.5% of data (assuming normal distribution)")

    print("\n" + "="*70)


if __name__ == "__main__":
    analyze_motion_statistics()
