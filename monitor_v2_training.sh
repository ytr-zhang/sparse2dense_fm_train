#!/bin/bash
# Real-time monitoring of V2 training

echo "=== V2 Training Monitor ==="
echo ""

# Check process
PID=$(ps aux | grep "resume_flow_matching_train_v2" | grep -v grep | awk '{print $2}')

if [ -z "$PID" ]; then
    echo "❌ Training process NOT running"
    exit 1
fi

echo "✅ Training process RUNNING (PID: $PID)"
ps aux | grep $PID | grep -v grep | awk '{print "   CPU:", $3"%, MEM:", $4"%, TIME:", $10}'

echo ""
echo "=== Latest Checkpoints ==="
ls -lht checkpoints/v2/*.pt 2>/dev/null | head -5

echo ""
echo "=== Training Progress ==="

# Count checkpoints
NUM_CKPTS=$(ls checkpoints/v2/checkpoint_epoch_*.pt 2>/dev/null | wc -l)
echo "Checkpoints saved: $NUM_CKPTS / 24 (every 50 epochs)"

# Calculate progress
if [ $NUM_CKPTS -gt 0 ]; then
    LATEST_CKPT=$(ls -t checkpoints/v2/checkpoint_epoch_*.pt 2>/dev/null | head -1)
    LATEST_EPOCH=$(echo $LATEST_CKPT | grep -oP 'epoch_\K\d+')
    PROGRESS=$((LATEST_EPOCH * 100 / 1200))
    echo "Latest epoch: $LATEST_EPOCH / 1200 (${PROGRESS}%)"

    # Estimate time remaining
    ELAPSED_MIN=$(ps -p $PID -o etimes= | awk '{print int($1/60)}')
    if [ $LATEST_EPOCH -gt 200 ]; then
        EPOCHS_DONE=$((LATEST_EPOCH - 200))
        MIN_PER_EPOCH=$((ELAPSED_MIN / EPOCHS_DONE))
        EPOCHS_LEFT=$((1200 - LATEST_EPOCH))
        ETA_MIN=$((EPOCHS_LEFT * MIN_PER_EPOCH))
        ETA_HOURS=$((ETA_MIN / 60))
        echo "Estimated time remaining: ~${ETA_HOURS}h ${$((ETA_MIN % 60))}m"
    fi
fi

echo ""
echo "=== GPU Status ==="
nvidia-smi --query-gpu=index,name,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu --format=csv,noheader 2>/dev/null || echo "nvidia-smi not available"

echo ""
echo "=== Recent Training Output ==="
echo "(Checking for log files...)"

# Try to find log output
if [ -f "training_v2_resume.log" ] && [ -s "training_v2_resume.log" ]; then
    echo "From training_v2_resume.log:"
    tail -20 training_v2_resume.log
elif [ -f "nohup.out" ] && [ -s "nohup.out" ]; then
    echo "From nohup.out:"
    tail -20 nohup.out
else
    echo "No log output found (output may be buffered)"
    echo ""
    echo "To see live output, try:"
    echo "  tail -f /proc/$PID/fd/1  # stdout"
    echo "  tail -f /proc/$PID/fd/2  # stderr"
fi

echo ""
echo "=== Commands ==="
echo "  bash check_v2_training.sh     - Quick status check"
echo "  bash monitor_v2_training.sh   - This detailed monitor"
echo "  watch -n 30 bash check_v2_training.sh  - Auto-refresh every 30s"
