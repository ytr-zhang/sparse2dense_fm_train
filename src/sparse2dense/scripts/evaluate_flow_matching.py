"""
Evaluate and visualize Flow Matching predictions
"""
import numpy as np
import torch
import matplotlib.pyplot as plt
from pathlib import Path
from torch.utils.data import DataLoader
import sys

from src.sparse2dense.scripts.flow_matching_train import (
    ActionChunkDataset,
    FlowMatchingMLP,
    sample_action_chunk,
    unnormalize
)


@torch.no_grad()
def evaluate_model(
    model,
    dataset: ActionChunkDataset,
    num_samples: int = 100,
    device: str = "cuda"
):
    """Evaluate model on test samples"""
    model.eval()

    # Random sample indices
    indices = np.random.choice(len(dataset), num_samples, replace=False)

    mse_errors = []
    mae_errors = []

    for idx in indices:
        condition, target = dataset[idx]
        condition = condition.unsqueeze(0).to(device)
        target = target.unsqueeze(0).to(device)

        # Sample prediction
        pred = sample_action_chunk(model, condition, num_steps=20, device=device)

        # Compute errors
        mse = torch.mean((pred - target) ** 2).item()
        mae = torch.mean(torch.abs(pred - target)).item()

        mse_errors.append(mse)
        mae_errors.append(mae)

    return {
        'mse_mean': np.mean(mse_errors),
        'mse_std': np.std(mse_errors),
        'mae_mean': np.mean(mae_errors),
        'mae_std': np.std(mae_errors),
    }


def visualize_predictions(
    model,
    dataset: ActionChunkDataset,
    num_examples: int = 5,
    save_dir: str = "visualizations",
    device: str = "cuda"
):
    """Visualize predicted vs ground truth trajectories"""
    model.eval()
    Path(save_dir).mkdir(parents=True, exist_ok=True)

    motion_dim = dataset.motion_state.shape[-1]
    future_len = dataset.future_len

    # Select random samples
    indices = np.random.choice(len(dataset), num_examples, replace=False)

    for i, idx in enumerate(indices):
        condition, target = dataset[idx]
        condition_batch = condition.unsqueeze(0).to(device)

        # Sample prediction
        pred = sample_action_chunk(model, condition_batch, num_steps=20, device=device)
        pred = pred.squeeze(0).cpu()

        # Reshape to [future_len, motion_dim]
        pred_traj = pred.reshape(future_len, motion_dim)
        target_traj = target.reshape(future_len, motion_dim)

        # Unnormalize
        pred_traj_unnorm = unnormalize(pred_traj, dataset.motion_mean, dataset.motion_std)
        target_traj_unnorm = unnormalize(target_traj, dataset.motion_mean, dataset.motion_std)

        # Plot key dimensions
        fig, axes = plt.subplots(3, 3, figsize=(15, 12))
        fig.suptitle(f'Sample {i+1}: Predicted vs Ground Truth Trajectory', fontsize=16)

        # Select key features to visualize
        feature_names = [
            'Height (z)',
            'Gravity X',
            'Gravity Y',
            'Lin Vel X',
            'Lin Vel Y',
            'Ang Vel Z',
            'Joint Pos 0',
            'Joint Pos 1',
            'Joint Vel 0'
        ]

        feature_indices = [0, 1, 2, 3, 4, 5, 6, 7, 35]  # Select representative features

        for ax_idx, (ax, feat_name, feat_idx) in enumerate(zip(axes.flat, feature_names, feature_indices)):
            if feat_idx < motion_dim:
                ax.plot(pred_traj_unnorm[:, feat_idx].numpy(), 'b-', label='Predicted', linewidth=2)
                ax.plot(target_traj_unnorm[:, feat_idx].numpy(), 'r--', label='Ground Truth', linewidth=2)
                ax.set_xlabel('Frame')
                ax.set_ylabel('Value')
                ax.set_title(feat_name)
                ax.legend()
                ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(f"{save_dir}/sample_{i+1}.png", dpi=150, bbox_inches='tight')
        plt.close()

        print(f"Saved visualization {i+1}/{num_examples}")


def visualize_joint_trajectories(
    model,
    dataset: ActionChunkDataset,
    num_examples: int = 3,
    save_dir: str = "visualizations",
    device: str = "cuda"
):
    """Visualize all joint positions over time"""
    model.eval()
    Path(save_dir).mkdir(parents=True, exist_ok=True)

    motion_dim = dataset.motion_state.shape[-1]
    future_len = dataset.future_len

    # Joint positions start at index 6 (after height, gravity, velocities)
    joint_start_idx = 6
    num_joints = 29

    indices = np.random.choice(len(dataset), num_examples, replace=False)

    for i, idx in enumerate(indices):
        condition, target = dataset[idx]
        condition_batch = condition.unsqueeze(0).to(device)

        # Sample prediction
        pred = sample_action_chunk(model, condition_batch, num_steps=20, device=device)
        pred = pred.squeeze(0).cpu()

        # Reshape
        pred_traj = pred.reshape(future_len, motion_dim)
        target_traj = target.reshape(future_len, motion_dim)

        # Unnormalize
        pred_traj_unnorm = unnormalize(pred_traj, dataset.motion_mean, dataset.motion_std)
        target_traj_unnorm = unnormalize(target_traj, dataset.motion_mean, dataset.motion_std)

        # Extract joint positions
        pred_joints = pred_traj_unnorm[:, joint_start_idx:joint_start_idx+num_joints].numpy()
        target_joints = target_traj_unnorm[:, joint_start_idx:joint_start_idx+num_joints].numpy()

        # Plot
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        fig.suptitle(f'Sample {i+1}: Joint Position Trajectories', fontsize=16)

        # Predicted
        im1 = ax1.imshow(pred_joints.T, aspect='auto', cmap='viridis', interpolation='nearest')
        ax1.set_xlabel('Frame')
        ax1.set_ylabel('Joint Index')
        ax1.set_title('Predicted')
        plt.colorbar(im1, ax=ax1, label='Joint Position (rad)')

        # Ground Truth
        im2 = ax2.imshow(target_joints.T, aspect='auto', cmap='viridis', interpolation='nearest')
        ax2.set_xlabel('Frame')
        ax2.set_ylabel('Joint Index')
        ax2.set_title('Ground Truth')
        plt.colorbar(im2, ax=ax2, label='Joint Position (rad)')

        plt.tight_layout()
        plt.savefig(f"{save_dir}/joints_sample_{i+1}.png", dpi=150, bbox_inches='tight')
        plt.close()

        print(f"Saved joint visualization {i+1}/{num_examples}")


def compute_per_frame_error(
    model,
    dataset: ActionChunkDataset,
    num_samples: int = 100,
    device: str = "cuda"
):
    """Compute error for each frame in the prediction horizon"""
    model.eval()

    motion_dim = dataset.motion_state.shape[-1]
    future_len = dataset.future_len

    indices = np.random.choice(len(dataset), num_samples, replace=False)

    frame_errors = np.zeros(future_len)

    for idx in indices:
        condition, target = dataset[idx]
        condition_batch = condition.unsqueeze(0).to(device)
        target_batch = target.unsqueeze(0).to(device)

        # Sample prediction
        pred = sample_action_chunk(model, condition_batch, num_steps=20, device=device)

        # Reshape to [future_len, motion_dim]
        pred_traj = pred.reshape(1, future_len, motion_dim)
        target_traj = target_batch.reshape(1, future_len, motion_dim)

        # Compute per-frame MSE
        frame_mse = torch.mean((pred_traj - target_traj) ** 2, dim=[0, 2]).cpu().numpy()
        frame_errors += frame_mse

    frame_errors /= num_samples

    # Plot
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, future_len+1), frame_errors, 'b-o', linewidth=2, markersize=8)
    plt.xlabel('Frame Index', fontsize=12)
    plt.ylabel('Mean Squared Error', fontsize=12)
    plt.title('Prediction Error vs Prediction Horizon', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('visualizations/per_frame_error.png', dpi=150, bbox_inches='tight')
    plt.close()

    print("Saved per-frame error plot")

    return frame_errors


def main():
    # Config - parse key=value arguments from command line
    checkpoint_path = "checkpoints/checkpoint_epoch_200.pt"

    # Parse command line arguments in format: key=value
    for arg in sys.argv[1:]:
        if '=' in arg:
            key, value = arg.split('=', 1)
            if key == 'checkpoint_path':
                checkpoint_path = value

    data_path = "src/sparse2dense/motion/20260210livingroom_forlab"
    history_len = 2
    future_len = 10
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Device: {device}")
    print(f"Loading checkpoint: {checkpoint_path}")

    # Load dataset
    print("\nLoading dataset...")
    dataset = ActionChunkDataset(
        data_path,
        history_len=history_len,
        future_len=future_len,
        load_normalize=True  # Use pre-computed normalization
    )

    # Get dimensions
    condition_dim = dataset.command.shape[-1] + history_len * dataset.motion_state.shape[-1]
    output_dim = future_len * dataset.motion_state.shape[-1]

    # Create model
    model = FlowMatchingMLP(
        condition_dim=condition_dim,
        output_dim=output_dim,
        hidden_dims=[512, 512, 512],
        time_embed_dim=128
    )

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)

    print(f"Loaded model from epoch {checkpoint['epoch']}")

    # Evaluate
    print("\n" + "="*60)
    print("Evaluating model...")
    print("="*60)

    metrics = evaluate_model(model, dataset, num_samples=500, device=device)

    print(f"\nQuantitative Metrics (normalized space):")
    print(f"  MSE: {metrics['mse_mean']:.6f} ± {metrics['mse_std']:.6f}")
    print(f"  MAE: {metrics['mae_mean']:.6f} ± {metrics['mae_std']:.6f}")

    # Visualize
    print("\n" + "="*60)
    print("Generating visualizations...")
    print("="*60)

    visualize_predictions(model, dataset, num_examples=5, device=device)
    visualize_joint_trajectories(model, dataset, num_examples=3, device=device)

    # Per-frame error
    print("\nComputing per-frame errors...")
    frame_errors = compute_per_frame_error(model, dataset, num_samples=500, device=device)

    print("\nPer-frame MSE:")
    for i, err in enumerate(frame_errors):
        print(f"  Frame {i+1}: {err:.6f}")

    print("\n" + "="*60)
    print("Evaluation complete! Check the 'visualizations/' folder.")
    print("="*60)


if __name__ == "__main__":
    main()
