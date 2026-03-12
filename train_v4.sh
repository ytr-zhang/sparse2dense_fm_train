#!/bin/bash
# Train Flow Matching V4 with OmniXtreme-inspired constraints
# Trains for 800 epochs, saves to checkpoints/v4/

echo "========================================================================"
echo "Flow Matching V4 Training"
echo "OmniXtreme-inspired Physical Constraints"
echo "========================================================================"
echo ""
echo "Improvements over V1:"
echo "  1. Beta(2,2) distribution for time sampling"
echo "  2. Power-Safety regularization (penalize excessive negative power)"
echo "  3. Velocity-aware acceleration constraints (physics-based)"
echo ""
echo "Training configuration:"
echo "  - Epochs: 800"
echo "  - Batch size: 512"
echo "  - Learning rate: 3e-4"
echo "  - Save path: checkpoints/v4/"
echo ""
echo "========================================================================"
echo ""

# Activate virtual environment
source .venv/bin/activate

# Run training
python -m src.sparse2dense.scripts.flow_matching_train_v4

echo ""
echo "========================================================================"
echo "Training completed!"
echo "Checkpoints saved to: checkpoints/v4/"
echo "========================================================================"
