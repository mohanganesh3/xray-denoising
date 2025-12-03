#!/usr/bin/env python3
"""
Optimized CPU Training Script for DDPM
- Uses all 48 CPU cores
- Comprehensive logging
- Progress tracking
- Saves checkpoints
- Generates both: new X-rays AND denoises blurry X-rays
"""

import torch
import torch.nn as nn
import os
import sys
import time
from datetime import datetime

# Set CPU threads to use all 48 cores
torch.set_num_threads(48)
torch.set_num_interop_threads(48)
os.environ['OMP_NUM_THREADS'] = '48'
os.environ['MKL_NUM_THREADS'] = '48'

print("="*70)
print(f"🚀 DDPM Training Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("="*70)
print(f"✅ CPU Cores configured: 48")
print(f"✅ PyTorch threads: {torch.get_num_threads()}")
print(f"✅ Device: CPU (all 48 cores)")
print("="*70)

# Import the main DDPM module
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Run with optimized settings
if __name__ == '__main__':
    import subprocess
    
    cmd = [
        'python3', 'ddpm_xray.py',
        '--epochs', '15',
        '--batch_size', '16',  # Larger batch for CPU
        '--image_size', '128',
        '--timesteps', '1000',
        '--num_workers', '12',  # Use 12 workers for data loading (48/4)
        '--lr', '2e-4',
        '--checkpoint_dir', 'checkpoints',
    ]
    
    print("\n🎯 Training Configuration:")
    print(f"   Epochs: 15")
    print(f"   Batch Size: 16")
    print(f"   Image Size: 128x128")
    print(f"   Diffusion Steps: 1000")
    print(f"   DataLoader Workers: 12")
    print(f"   Learning Rate: 2e-4")
    print(f"   Checkpoints: ./checkpoints/")
    print("="*70)
    print("\n🔄 Training in progress... (this will take several hours)")
    print("📊 Check training.log for detailed progress\n")
    
    # Run the training
    subprocess.run(cmd)
