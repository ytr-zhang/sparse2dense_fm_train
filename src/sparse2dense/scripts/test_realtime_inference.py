"""
Real-time inference test for Flow Matching policy
Tests sparse-to-dense command mapping with overlapping prediction strategy
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent.parent.parent))


class FlowMatchingMLP(nn.Module):
    """Flow Matching model for action chunk prediction"""

    def __init__(self, condition_dim: int, output_dim: int,
                 hidden_dims: list = [512, 512, 512], time_embed_dim: int = 128):
        super().__init__()
        self.condition_dim = condition_dim
        self.output_dim = output_dim
        self.time_embed_dim = time_embed_dim

        # Time embedding
        self.time_mlp = nn.Sequential(
            nn.Linear(time_embed_dim, time_embed_dim),
            nn.SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim)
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
        Predict velocity field v_t
        Args:
            x_t: [batch, output_dim] - noisy sample at time t
            t: [batch] - time step
            condition: [batch, condition_dim] - conditioning information
        """
        t_emb = self.sinusoidal_embedding(t)
        t_emb = self.time_mlp(t_emb)

        # Concatenate all inputs
        net_input = torch.cat([x_t, condition, t_emb], dim=-1)
        velocity = self.net(net_input)
        return velocity

    @torch.no_grad()
    def sample(self, condition: torch.Tensor, num_steps: int = 50) -> torch.Tensor:
        """
        Sample from the model using ODE integration
        Args:
            condition: [batch, condition_dim]
            num_steps: number of integration steps
        Returns:
            x_1: [batch, output_dim] - generated sample
        """
        batch_size = condition.shape[0]
        device = condition.device

        # Start from noise
        x_t = torch.randn(batch_size, self.output_dim, device=device)

        # Euler integration
        dt = 1.0 / num_steps
        for step in range(num_steps):
            t = torch.ones(batch_size, device=device) * (step / num_steps)
            v_t = self.forward(x_t, t, condition)
            x_t = x_t + v_t * dt

        return x_t


class RealtimePredictor:
    """Real-time predictor with overlapping prediction strategy"""

    def __init__(self, model, device, data_mean, data_std,
                 chunk_size=10, overlap_size=5, blend_strategy='linear'):
        self.model = model
        self.device = device
        self.data_mean = data_mean
        self.data_std = data_std
        self.chunk_size = chunk_size
        self.overlap_size = overlap_size
        self.blend_strategy = blend_strategy

        # State
        self.history_buffer = []  # Store recent frames
        self.current_chunk = None
        self.chunk_index = 0

    def normalize(self, data):
        """Normalize data"""
        return (data - self.data_mean) / (self.data_std + 1e-8)

    def denormalize(self, data):
        """Denormalize data"""
        return data * (self.data_std + 1e-8) + self.data_mean

    def predict_chunk(self, command, history):
        """
        Predict a chunk of future frames
        Args:
            command: [25] - sparse command
            history: [2, 65] - recent 2 frames of qpos
        Returns:
            chunk: [10, 65] - predicted future qpos
        """
        # Normalize inputs
        command_norm = torch.FloatTensor(command).unsqueeze(0).to(self.device)
        history_tensor = torch.FloatTensor(history).to(self.device)
        history_norm = self.normalize(history_tensor)

        # Flatten history: [2, 65] -> [130]
        history_flat = history_norm.reshape(1, -1)

        # Condition: [command, history]
        condition = torch.cat([command_norm, history_flat], dim=-1)

        # Sample from model
        output_flat = self.model.sample(condition, num_steps=20)  # Use 20 steps for speed

        # Reshape: [1, 650] -> [10, 65]
        output_norm = output_flat.reshape(self.chunk_size, -1)

        # Denormalize
        chunk = self.denormalize(output_norm).cpu().numpy()

        return chunk

    def blend_chunks(self, old_chunk, new_chunk):
        """
        Blend overlapping regions of two chunks
        Args:
            old_chunk: [10, 65] - previous prediction
            new_chunk: [10, 65] - new prediction
        Returns:
            blended: [overlap_size, 65] - blended frames
        """
        # Extract overlapping regions
        old_overlap = old_chunk[-self.overlap_size:]  # Last 5 frames of old
        new_overlap = new_chunk[:self.overlap_size]   # First 5 frames of new

        if self.blend_strategy == 'linear':
            # Linear interpolation: gradually shift from old to new
            weights = np.linspace(1.0, 0.0, self.overlap_size)[:, None]
            blended = weights * old_overlap + (1 - weights) * new_overlap
        elif self.blend_strategy == 'new_only':
            # Just use new prediction
            blended = new_overlap
        elif self.blend_strategy == 'old_only':
            # Just use old prediction
            blended = old_overlap
        else:
            raise ValueError(f"Unknown blend strategy: {self.blend_strategy}")

        return blended

    def step(self, command):
        """
        Execute one step of real-time prediction
        Args:
            command: [25] - current sparse command
        Returns:
            qpos: [65] - next frame to execute
            info: dict - debugging info
        """
        # First prediction or need new chunk
        if self.current_chunk is None or self.chunk_index >= self.overlap_size:
            # Need at least 2 frames of history
            if len(self.history_buffer) < 2:
                # Return zero action if not enough history
                return np.zeros(65), {'status': 'initializing', 'chunk_index': 0}

            # Get recent history
            history = np.array(self.history_buffer[-2:])
            # Predict new chunk
            new_chunk = self.predict_chunk(command, history)

            # Blend with old chunk if exists
            if self.current_chunk is not None and self.chunk_index < self.chunk_size:
                # We have overlap to blend
                blended = self.blend_chunks(self.current_chunk, new_chunk)
                # Use blended frames + remaining new frames
                self.current_chunk = np.vstack([blended, new_chunk[self.overlap_size:]])
            else:
                # First chunk or no overlap
                self.current_chunk = new_chunk

            self.chunk_index = 0

        # Get next frame from current chunk
        qpos = self.current_chunk[self.chunk_index]
        self.chunk_index += 1

        # Update history buffer
        self.history_buffer.append(qpos)
        if len(self.history_buffer) > 10:  # Keep last 10 frames
            self.history_buffer.pop(0)

        info = {
            'status': 'running',
            'chunk_index': self.chunk_index,
            'history_len': len(self.history_buffer)
        }

        return qpos, info


def test_command_consistency(predictor, command, num_trials=5):
    """Test if similar commands produce similar outputs"""
    print("\n=== Test 1: Command Consistency ===")
    print(f"Testing command: {command[:5]}...")

    # Initialize with some history
    init_qpos = np.random.randn(65) * 0.1
    predictor.history_buffer = [init_qpos, init_qpos]

    predictions = []
    for i in range(num_trials):
        history = np.array(predictor.history_buffer[-2:])
        chunk = predictor.predict_chunk(command, history)
        predictions.append(chunk)

    # Compute variance across trials
    predictions = np.array(predictions)  # [num_trials, 10, 65]
    mean_pred = predictions.mean(axis=0)
    std_pred = predictions.std(axis=0)

    print(f"Mean std across all joints and frames: {std_pred.mean():.6f}")
    print(f"Max std: {std_pred.max():.6f}")
    print(f"Frame 1 std: {std_pred[0].mean():.6f}")
    print(f"Frame 10 std: {std_pred[9].mean():.6f}")

    return predictions


def test_command_variation(predictor, base_command):
    """Test how output changes with command variation"""
    print("\n=== Test 2: Command Variation ===")

    # Initialize
    init_qpos = np.random.randn(65) * 0.1
    predictor.history_buffer = [init_qpos, init_qpos]
    history = np.array(predictor.history_buffer[-2:])

    # Test original command
    chunk_original = predictor.predict_chunk(base_command, history)

    # Test slightly modified command
    modified_command = base_command.copy()
    modified_command[0] += 0.1  # Small change
    chunk_modified = predictor.predict_chunk(modified_command, history)

    # Compute difference
    diff = np.abs(chunk_original - chunk_modified)

    print(f"Command change: {base_command[0]:.3f} -> {modified_command[0]:.3f}")
    print(f"Mean output difference: {diff.mean():.6f}")
    print(f"Max output difference: {diff.max():.6f}")
    print(f"Frame 1 diff: {diff[0].mean():.6f}")
    print(f"Frame 10 diff: {diff[9].mean():.6f}")

    return chunk_original, chunk_modified


def test_long_rollout(predictor, command_sequence, max_steps=100):
    """Test long-term stability with overlapping prediction"""
    print("\n=== Test 3: Long-term Rollout ===")
    print(f"Running {max_steps} steps with overlapping prediction...")

    # Initialize
    init_qpos = np.random.randn(65) * 0.1
    predictor.history_buffer = [init_qpos, init_qpos]

    trajectory = []
    for step in range(max_steps):
        # Use command from sequence (cycle if needed)
        command = command_sequence[step % len(command_sequence)]

        qpos, info = predictor.step(command)
        trajectory.append(qpos)

        if step % 20 == 0:
            print(f"  Step {step}: chunk_index={info['chunk_index']}, "
                  f"qpos_mean={qpos.mean():.3f}, qpos_std={qpos.std():.3f}")

    trajectory = np.array(trajectory)  # [max_steps, 65]

    # Check for anomalies
    print(f"\nTrajectory statistics:")
    print(f"  Mean: {trajectory.mean():.3f}")
    print(f"  Std: {trajectory.std():.3f}")
    print(f"  Min: {trajectory.min():.3f}")
    print(f"  Max: {trajectory.max():.3f}")

    # Check for sudden jumps
    diffs = np.abs(np.diff(trajectory, axis=0))
    print(f"  Mean frame-to-frame change: {diffs.mean():.6f}")
    print(f"  Max frame-to-frame change: {diffs.max():.6f}")

    return trajectory


def visualize_results(trajectory, save_path="visualizations/realtime_test.png"):
    """Visualize rollout trajectory"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # Plot 1: First 10 joints over time
    ax = axes[0, 0]
    for i in range(min(10, trajectory.shape[1])):
        ax.plot(trajectory[:, i], label=f'Joint {i}', alpha=0.7)
    ax.set_xlabel('Time Step')
    ax.set_ylabel('Joint Value')
    ax.set_title('First 10 Joints Over Time')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
    ax.grid(True, alpha=0.3)

    # Plot 2: All joints heatmap
    ax = axes[0, 1]
    im = ax.imshow(trajectory.T, aspect='auto', cmap='RdBu_r',
                   vmin=-2, vmax=2, interpolation='nearest')
    ax.set_xlabel('Time Step')
    ax.set_ylabel('Joint Index')
    ax.set_title('All Joints Heatmap')
    plt.colorbar(im, ax=ax)

    # Plot 3: Frame-to-frame changes
    ax = axes[1, 0]
    diffs = np.abs(np.diff(trajectory, axis=0))
    ax.plot(diffs.mean(axis=1), label='Mean change', linewidth=2)
    ax.plot(diffs.max(axis=1), label='Max change', alpha=0.7)
    ax.set_xlabel('Time Step')
    ax.set_ylabel('Change Magnitude')
    ax.set_title('Frame-to-Frame Changes')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 4: Joint statistics
    ax = axes[1, 1]
    joint_means = trajectory.mean(axis=0)
    joint_stds = trajectory.std(axis=0)
    x = np.arange(len(joint_means))
    ax.errorbar(x, joint_means, yerr=joint_stds, fmt='o', alpha=0.6, markersize=3)
    ax.set_xlabel('Joint Index')
    ax.set_ylabel('Value')
    ax.set_title('Joint Statistics (Mean ± Std)')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\nVisualization saved to: {save_path}")
    plt.close()


def main():
    # Config
    checkpoint_path = "checkpoints/checkpoint_epoch_800.pt"
    data_path = "src/sparse2dense/motion/20260210livingroom_forlab"
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print("=== Real-time Inference Test ===")
    print(f"Device: {device}")
    print(f"Checkpoint: {checkpoint_path}")

    # Load normalization stats from pre-computed file
    print("\nLoading normalization stats...")
    normalize_path = f"{data_path}_chunk_normalize.npz"
    norm_data = np.load(normalize_path)
    data_mean = torch.from_numpy(norm_data["motion_mean"]).to(device)
    data_std = torch.from_numpy(norm_data["motion_std"]).to(device)
    print(f"Loaded normalization from: {normalize_path}")

    # Load checkpoint
    print("\nLoading checkpoint...")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # Create model
    condition_dim = 25 + 2 * 65  # command + 2 frames history
    output_dim = 10 * 65  # 10 frames future

    model = FlowMatchingMLP(
        condition_dim=condition_dim,
        output_dim=output_dim,
        hidden_dims=[512, 512, 512],
        time_embed_dim=128
    ).to(device)

    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    print(f"Model loaded from epoch {checkpoint['epoch']}")

    # Create predictor
    predictor = RealtimePredictor(
        model=model,
        device=device,
        data_mean=data_mean,
        data_std=data_std,
        chunk_size=10,
        overlap_size=5,
        blend_strategy='linear'
    )

    # Generate test commands
    np.random.seed(42)
    test_command = np.random.randn(25) * 0.5

    # Run tests
    test_command_consistency(predictor, test_command, num_trials=5)
    test_command_variation(predictor, test_command)

    # Test with command sequence
    command_sequence = [
        np.random.randn(25) * 0.5,
        np.random.randn(25) * 0.5,
        np.random.randn(25) * 0.5,
    ]

    trajectory = test_long_rollout(predictor, command_sequence, max_steps=100)

    # Visualize
    visualize_results(trajectory)

    print("\n=== Test Complete ===")
    print("Check visualizations/realtime_test.png for trajectory visualization")


if __name__ == "__main__":
    main()
