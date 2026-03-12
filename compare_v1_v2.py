"""
Compare multiple Flow Matching model checkpoints
Usage: python compare_v1_v2.py checkpoint1.pt checkpoint2.pt [checkpoint3.pt ...]
"""
import torch
import numpy as np
import sys
import argparse
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from src.sparse2dense.scripts.test_realtime_inference import (
    FlowMatchingMLP, RealtimePredictor,
    test_command_consistency, test_command_variation, test_long_rollout,
    visualize_results
)


def evaluate_model(checkpoint_path, model_name, data_path):
    """Evaluate a single model"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"\n{'='*70}")
    print(f"Evaluating: {model_name}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"{'='*70}")

    # Load normalization
    normalize_path = f"{data_path}_chunk_normalize.npz"
    norm_data = np.load(normalize_path)
    data_mean = torch.from_numpy(norm_data["motion_mean"]).to(device)
    data_std = torch.from_numpy(norm_data["motion_std"]).to(device)

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # Create model
    condition_dim = 25 + 2 * 65
    output_dim = 10 * 65

    model = FlowMatchingMLP(
        condition_dim=condition_dim,
        output_dim=output_dim,
        hidden_dims=[512, 512, 512],
        time_embed_dim=128
    ).to(device)

    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    print(f"✓ Model loaded from epoch {checkpoint['epoch']}")
    if 'train_loss' in checkpoint:
        print(f"  Train loss: {checkpoint['train_loss']:.4f}")
    if 'val_loss' in checkpoint:
        print(f"  Val loss: {checkpoint['val_loss']:.4f}")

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

    # Generate test command (same seed for fair comparison)
    np.random.seed(42)
    test_command = np.random.randn(25) * 0.5

    # Run tests
    print("\n[Test 1] Command Consistency")
    predictions = test_command_consistency(predictor, test_command, num_trials=5)

    print("\n[Test 2] Command Variation")
    chunk_original, chunk_modified = test_command_variation(predictor, test_command)

    print("\n[Test 3] Long-term Rollout")
    command_sequence = [
        np.random.randn(25) * 0.5,
        np.random.randn(25) * 0.5,
        np.random.randn(25) * 0.5,
    ]
    trajectory = test_long_rollout(predictor, command_sequence, max_steps=100)

    # Compute metrics
    diffs = np.abs(np.diff(trajectory, axis=0))
    accels = np.abs(np.diff(diffs, axis=0))  # Second-order (acceleration)

    # Visualize
    safe_name = model_name.replace(' ', '_').replace('/', '_')
    save_path = f"visualizations/{safe_name}_comparison.png"
    visualize_results(trajectory, save_path=save_path)
    print(f"\n✓ Visualization saved: {save_path}")

    results = {
        'model_name': model_name,
        'checkpoint_path': checkpoint_path,
        'epoch': checkpoint['epoch'],
        'train_loss': checkpoint.get('train_loss', None),
        'val_loss': checkpoint.get('val_loss', None),

        # Smoothness metrics (1st order)
        'mean_frame_change': diffs.mean(),
        'max_frame_change': diffs.max(),
        'std_frame_change': diffs.std(),
        'median_frame_change': np.median(diffs),

        # Acceleration metrics (2nd order - V2's focus)
        'mean_acceleration': accels.mean(),
        'max_acceleration': accels.max(),
        'std_acceleration': accels.std(),

        # Trajectory statistics
        'trajectory_mean': trajectory.mean(),
        'trajectory_std': trajectory.std(),
        'trajectory_min': trajectory.min(),
        'trajectory_max': trajectory.max(),
    }

    return results


def print_comparison(results_list):
    """Print detailed comparison of multiple models"""
    print("\n" + "="*70)
    print("DETAILED COMPARISON")
    print("="*70)

    for i, result in enumerate(results_list):
        print(f"\n[{i+1}] {result['model_name']} (Epoch {result['epoch']}):")
        print(f"    Path: {result['checkpoint_path']}")
        if result['train_loss']:
            print(f"    Train Loss: {result['train_loss']:.4f}")
        if result['val_loss']:
            print(f"    Val Loss:   {result['val_loss']:.4f}")

        print(f"\n    Smoothness (1st order):")
        print(f"      Mean frame change:   {result['mean_frame_change']:.6f}")
        print(f"      Max frame change:    {result['max_frame_change']:.6f}")
        print(f"      Std frame change:    {result['std_frame_change']:.6f}")
        print(f"      Median frame change: {result['median_frame_change']:.6f}")

        print(f"\n    Acceleration (2nd order):")
        print(f"      Mean acceleration:   {result['mean_acceleration']:.6f}")
        print(f"      Max acceleration:    {result['max_acceleration']:.6f}")
        print(f"      Std acceleration:    {result['std_acceleration']:.6f}")

        print(f"\n    Trajectory:")
        print(f"      Std:   {result['trajectory_std']:.3f}")
        print(f"      Range: [{result['trajectory_min']:.3f}, {result['trajectory_max']:.3f}]")

    # Pairwise comparisons
    if len(results_list) >= 2:
        print("\n" + "="*70)
        print("PAIRWISE IMPROVEMENTS")
        print("="*70)

        for i in range(len(results_list)):
            for j in range(i+1, len(results_list)):
                baseline = results_list[i]
                compare = results_list[j]

                print(f"\n{compare['model_name']} vs {baseline['model_name']}:")

                # Smoothness
                frame_imp = (baseline['mean_frame_change'] - compare['mean_frame_change']) / baseline['mean_frame_change'] * 100
                max_imp = (baseline['max_frame_change'] - compare['max_frame_change']) / baseline['max_frame_change'] * 100

                # Acceleration
                accel_imp = (baseline['mean_acceleration'] - compare['mean_acceleration']) / baseline['mean_acceleration'] * 100
                max_accel_imp = (baseline['max_acceleration'] - compare['max_acceleration']) / baseline['max_acceleration'] * 100

                print(f"  Smoothness:")
                print(f"    Mean frame change: {frame_imp:+.1f}%  {'✅' if frame_imp > 0 else '❌'}")
                print(f"    Max frame change:  {max_imp:+.1f}%  {'✅' if max_imp > 0 else '❌'}")

                print(f"  Acceleration:")
                print(f"    Mean acceleration: {accel_imp:+.1f}%  {'✅' if accel_imp > 0 else '❌'}")
                print(f"    Max acceleration:  {max_accel_imp:+.1f}%  {'✅' if max_accel_imp > 0 else '❌'}")


def main():
    parser = argparse.ArgumentParser(description='Compare multiple Flow Matching checkpoints')
    parser.add_argument('checkpoints', nargs='*', help='Checkpoint paths to compare')
    parser.add_argument('--data-path', default='src/sparse2dense/motion/20260210livingroom_forlab',
                        help='Path to motion data')

    args = parser.parse_args()

    data_path = args.data_path

    # Default checkpoints if none provided
    if not args.checkpoints:
        checkpoints = [
            ('checkpoints/checkpoint_epoch_250.pt', 'V1 @ 250 epochs'),
            ('checkpoints/v2/checkpoint_epoch_200.pt', 'V2 @ 200 epochs'),
        ]
        print("No checkpoints specified, using defaults:")
        for path, name in checkpoints:
            print(f"  - {path}")
    else:
        # Use provided checkpoints
        checkpoints = []
        for path in args.checkpoints:
            # Auto-generate name from path
            p = Path(path)
            if 'v2' in str(p):
                version = 'V2'
            else:
                version = 'V1'

            # Extract epoch from filename
            import re
            match = re.search(r'epoch_(\d+)', p.name)
            if match:
                epoch = match.group(1)
                name = f"{version} @ {epoch} epochs"
            else:
                name = p.stem

            checkpoints.append((path, name))

    print("="*70)
    print("Flow Matching Model Comparison")
    print("="*70)
    print(f"\nComparing {len(checkpoints)} checkpoint(s):")
    for path, name in checkpoints:
        print(f"  [{name}] {path}")

    # Evaluate all checkpoints
    results = []
    for checkpoint_path, model_name in checkpoints:
        if Path(checkpoint_path).exists():
            try:
                result = evaluate_model(checkpoint_path, model_name, data_path)
                results.append(result)
            except Exception as e:
                print(f"\n❌ Error evaluating {checkpoint_path}: {e}")
        else:
            print(f"\n❌ Checkpoint not found: {checkpoint_path}")

    # Print comparison
    if len(results) > 0:
        print_comparison(results)
    else:
        print("\n❌ No valid checkpoints to compare")


if __name__ == "__main__":
    main()

