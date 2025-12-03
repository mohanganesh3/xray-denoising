#!/bin/bash
#
# DDPM Training Launcher with nohup
# Uses all 48 CPU cores for optimal performance
#

echo "=================================================================="
echo "🚀 Starting DDPM Training with nohup"
echo "=================================================================="
echo "Configuration:"
echo "  - CPU Cores: 48 (all cores)"
echo "  - Epochs: 15"
echo "  - Batch Size: 16"
echo "  - Image Size: 128x128"
echo "  - DataLoader Workers: 12"
echo "  - Timesteps: 1000"
echo "=================================================================="
echo ""

# Set CPU affinity and threading
export OMP_NUM_THREADS=48
export MKL_NUM_THREADS=48
export OPENBLAS_NUM_THREADS=48
export NUMEXPR_NUM_THREADS=48

# Create log directory
mkdir -p logs checkpoints

# Get timestamp
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="logs/training_${TIMESTAMP}.log"

echo "📝 Logs will be saved to: $LOG_FILE"
echo "📊 Training progress: training.log"
echo "💾 Checkpoints: ./checkpoints/"
echo ""
echo "🔄 Starting training in background..."
echo ""

# Run training with nohup (FORCE CPU usage - all 48 cores)
nohup python3 -u ddpm_xray.py \
    --force_cpu \
    --epochs 15 \
    --batch_size 16 \
    --image_size 128 \
    --timesteps 1000 \
    --num_workers 12 \
    --lr 2e-4 \
    --checkpoint_dir checkpoints \
    > "$LOG_FILE" 2>&1 &

# Get PID
PID=$!

echo "✅ Training started successfully!"
echo "   Process ID: $PID"
echo ""
echo "=================================================================="
echo "📊 Monitor Progress:"
echo "=================================================================="
echo "  1. Watch live progress:"
echo "     tail -f $LOG_FILE"
echo ""
echo "  2. Watch detailed training log:"
echo "     tail -f training.log"
echo ""
echo "  3. Check CPU usage:"
echo "     htop"
echo ""
echo "  4. Check process status:"
echo "     ps -p $PID"
echo ""
echo "  5. Kill training if needed:"
echo "     kill $PID"
echo "=================================================================="
echo ""
echo "⏳ Training will take approximately 3-6 hours on 48 CPU cores"
echo "🎯 After training, you'll get:"
echo "   - generated_samples.png (new X-rays from noise)"
echo "   - denoising_comparison.png (noisy → clean X-rays)"
echo "   - Model checkpoints in ./checkpoints/"
echo ""
echo "💡 The model will automatically:"
echo "   1. Generate new X-rays from random noise"
echo "   2. Demonstrate denoising capability (blurry → clean)"
echo "=================================================================="

# Save PID to file for later reference
echo $PID > training.pid
echo "📁 Process ID saved to: training.pid"
