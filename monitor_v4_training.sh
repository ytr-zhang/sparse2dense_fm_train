#!/bin/bash
# Monitor V4 training progress

echo "========================================================================"
echo "Flow Matching V4 Training Monitor"
echo "========================================================================"
echo ""

# Check if training is running
if ps aux | grep "flow_matching_train_v4" | grep -v grep > /dev/null; then
    echo "✅ Training process is RUNNING"
    ps aux | grep "flow_matching_train_v4" | grep -v grep | awk '{printf "   PID: %s CPU: %.1f%% MEM: %.1f%% TIME: %s\n", $2, $3, $4, $10}'
else
    echo "❌ Training process is NOT running"
fi

echo ""
echo "=== V4 Checkpoints ==="
if [ -d "checkpoints/v4" ]; then
    ls -lht checkpoints/v4/*.pt 2>/dev/null | head -5

    echo ""
    echo "=== Latest Checkpoint Info ==="
    latest=$(ls -t checkpoints/v4/checkpoint_epoch_*.pt 2>/dev/null | head -1)
    if [ -n "$latest" ]; then
        echo "Latest checkpoint: $latest"
        epoch=$(echo $latest | grep -oP 'epoch_\K[0-9]+')
        echo "Current epoch: $epoch / 800"
        progress=$((epoch * 100 / 800))
        echo "Progress: ~${progress}%"
    else
        echo "No checkpoints yet"
    fi
else
    echo "Checkpoint directory not created yet"
fi

echo ""
echo "=== Training Log (last 10 lines) ==="
if [ -f "training_v4.log" ]; then
    tail -10 training_v4.log
else
    echo "Log file not found"
fi

echo ""
echo "=== GPU Usage ==="
nvidia-smi --query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null || echo "nvidia-smi not available"

echo ""
echo "========================================================================"
