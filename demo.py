"""
DDPM Denoising Demonstration
=============================

This script demonstrates the COMPLETE denoising process:
1. Load a clean chest X-ray
2. Add artificial noise to simulate degraded image
3. Use trained DDPM model to denoise it
4. Show side-by-side comparison

Usage:
    python demo.py

Requirements:
    - Trained model: diffusion_xray_model_final.pt
    - Test images in dataset
"""

import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import os
import sys
from tqdm import tqdm

# Import from main implementation
from ddpm_xray import (
    DiffusionProcess, 
    SimpleUNet, 
    ChestXRayDataset,
    find_dataset_path
)


def add_noise_to_image(image, noise_level=0.3):
    """
    Add Gaussian noise to simulate degraded X-ray
    
    Args:
        image: Clean image tensor [-1, 1]
        noise_level: Amount of noise to add (0.1 = mild, 0.5 = heavy)
    
    Returns:
        Noisy image
    """
    noise = torch.randn_like(image) * noise_level
    noisy = image + noise
    noisy = torch.clamp(noisy, -1, 1)  # Keep in valid range
    return noisy


def denoise_with_ddpm(model, diffusion, noisy_image, start_timestep=500, device='cpu'):
    """
    Denoise image using DDPM reverse process
    
    Args:
        model: Trained DDPM model
        diffusion: DiffusionProcess instance
        noisy_image: Degraded image [1, 1, H, W]
        start_timestep: How much denoising (higher = more denoising)
        device: 'cpu' or 'cuda'
    
    Returns:
        Denoised image
    """
    model.eval()
    noisy_image = noisy_image.to(device)
    
    print(f"\n{'='*60}")
    print(f"🔧 DENOISING PROCESS STARTING")
    print(f"{'='*60}")
    print(f"Starting timestep: {start_timestep}")
    print(f"Total reverse steps: {start_timestep}")
    print(f"This demonstrates: Learned Reverse Markov Chain")
    print(f"{'='*60}\n")
    
    # Step 1: Forward diffuse to start_timestep
    with torch.no_grad():
        t = torch.full((1,), start_timestep, device=device, dtype=torch.long)
        x_t = diffusion.q_sample(noisy_image, t)
        
        print(f"✓ Step 1: Applied forward diffusion to t={start_timestep}")
        print(f"  Formula: x_t = √(ᾱ_t)·x_noisy + √(1-ᾱ_t)·ε")
        print(f"  This is the Markov Chain forward process\n")
    
    # Step 2: Reverse process (denoising)
    print(f"✓ Step 2: Starting reverse diffusion (Markov Chain)")
    print(f"  Applying Langevin dynamics with neural network\n")
    
    intermediate_images = []
    save_points = [start_timestep, start_timestep//2, start_timestep//4, 0]
    
    with torch.no_grad():
        for t_step in tqdm(reversed(range(start_timestep)), 
                          desc='Denoising (Reverse Markov Chain)', 
                          ncols=80):
            t_batch = torch.full((1,), t_step, device=device, dtype=torch.long)
            
            # Predict noise with neural network
            predicted_noise = model(x_t, t_batch)
            
            # Extract coefficients for reverse transition
            alpha_t = diffusion._extract(diffusion.alphas, t_batch, x_t.shape)
            beta_t = diffusion._extract(diffusion.betas, t_batch, x_t.shape)
            sqrt_one_minus_alpha_t_cumprod = diffusion._extract(
                diffusion.sqrt_one_minus_alphas_cumprod, t_batch, x_t.shape
            )
            sqrt_recip_alpha_t = diffusion._extract(
                diffusion.sqrt_recip_alphas, t_batch, x_t.shape
            )
            
            # Compute reverse Markov chain transition mean
            model_mean = sqrt_recip_alpha_t * (
                x_t - beta_t * predicted_noise / sqrt_one_minus_alpha_t_cumprod
            )
            
            # Add stochastic noise (Langevin dynamics)
            if t_step > 0:
                noise = torch.randn_like(x_t)  # Brownian increment
                posterior_variance_t = diffusion._extract(
                    diffusion.posterior_variance, t_batch, x_t.shape
                )
                x_t = model_mean + torch.sqrt(posterior_variance_t) * noise
            else:
                x_t = model_mean  # Final step
            
            # Save intermediate results
            if t_step in save_points:
                intermediate_images.append((t_step, x_t.cpu().clone()))
    
    print(f"\n✓ Denoising complete!")
    print(f"  Applied {start_timestep} reverse Markov chain transitions")
    print(f"  Each step: x_{{t-1}} = μ_θ(x_t, t) + σ_t·z  (Langevin dynamics)")
    
    return x_t, intermediate_images


def visualize_complete_process(original, noisy, denoised, intermediate_images, 
                               save_path='demo_results.png'):
    """
    Create comprehensive visualization for professor demonstration
    """
    fig = plt.figure(figsize=(16, 10))
    
    # Main comparison (top row)
    ax1 = plt.subplot(2, 4, 1)
    ax1.imshow(original.squeeze().cpu().numpy(), cmap='gray')
    ax1.set_title('1. Original Clean X-Ray', fontsize=12, fontweight='bold')
    ax1.axis('off')
    
    ax2 = plt.subplot(2, 4, 2)
    ax2.imshow(noisy.squeeze().cpu().numpy(), cmap='gray')
    ax2.set_title('2. Noisy X-Ray (Input)\n+ Gaussian Noise Added', 
                  fontsize=12, fontweight='bold', color='red')
    ax2.axis('off')
    
    ax3 = plt.subplot(2, 4, 3)
    ax3.imshow(denoised.squeeze().cpu().numpy(), cmap='gray')
    ax3.set_title('3. DDPM Denoised (Output)\n✓ Restored Quality', 
                  fontsize=12, fontweight='bold', color='green')
    ax3.axis('off')
    
    # Difference map
    ax4 = plt.subplot(2, 4, 4)
    diff = torch.abs(noisy - denoised).squeeze().cpu().numpy()
    ax4.imshow(diff, cmap='hot')
    ax4.set_title('4. Noise Removed\n(Difference Map)', 
                  fontsize=12, fontweight='bold')
    ax4.axis('off')
    
    # Intermediate denoising steps (bottom row)
    for idx, (t_step, img) in enumerate(intermediate_images[:4]):
        ax = plt.subplot(2, 4, 5 + idx)
        ax.imshow(img.squeeze().cpu().numpy(), cmap='gray')
        if t_step == 0:
            ax.set_title(f'Final: t={t_step}\n(Clean Image)', fontsize=10)
        else:
            ax.set_title(f'Denoising: t={t_step}', fontsize=10)
        ax.axis('off')
    
    plt.suptitle('DDPM Denoising Demonstration - Markov Chain Reverse Process', 
                 fontsize=16, fontweight='bold', y=0.98)
    
    # Add explanatory text
    fig.text(0.5, 0.48, 
             'Top Row: Complete Process | Bottom Row: Intermediate Reverse Markov Chain Steps', 
             ha='center', fontsize=11, style='italic',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    print(f"\n💾 Saved visualization: {save_path}")
    plt.show()
    
    return fig


def print_stochastic_process_explanation():
    """Print educational explanation of stochastic processes"""
    print("\n" + "="*70)
    print("📚 STOCHASTIC PROCESSES DEMONSTRATED")
    print("="*70)
    
    print("\n1. MARKOV CHAIN (Forward Process):")
    print("   - Each noisy state x_t depends only on x_{t-1}")
    print("   - Formula: q(x_t | x_{t-1}) = N(x_t; √(1-β_t)·x_{t-1}, β_t·I)")
    print("   - Memoryless property: P(x_t | x_{t-1}, ..., x_0) = P(x_t | x_{t-1})")
    
    print("\n2. RANDOM WALK:")
    print("   - Progressive noise accumulation over T=1000 steps")
    print("   - Each step adds Gaussian noise: x_t = √(α_t)·x_{t-1} + √(1-α_t)·ε")
    print("   - After many steps, signal is destroyed → pure noise")
    
    print("\n3. BROWNIAN MOTION:")
    print("   - Gaussian noise ε ~ N(0,I) represents Brownian increments")
    print("   - Continuous limit: dx = -½β(t)x dt + √β(t) dW (SDE)")
    print("   - W(t) is Wiener process (continuous Brownian motion)")
    
    print("\n4. REVERSE MARKOV CHAIN (Denoising):")
    print("   - Neural network learns p_θ(x_{t-1} | x_t)")
    print("   - Each step removes predicted noise")
    print("   - Uses Langevin dynamics: x_{t-1} = μ_θ(x_t,t) + σ_t·z")
    
    print("\n5. LANGEVIN DYNAMICS:")
    print("   - Stochastic sampling method combining:")
    print("   - Gradient descent: move toward high probability")
    print("   - Random noise: explore the distribution")
    print("="*70 + "\n")


def main():
    """
    Main demonstration script for professor
    """
    print("\n" + "="*70)
    print("🎓 DDPM CHEST X-RAY DENOISING DEMONSTRATION")
    print("   Applied Stochastic Models Course Project")
    print("   Group 21: Mohan Ganesh & Sandeep Chakravarthy")
    print("="*70 + "\n")
    
    # Configuration - Force CPU to avoid GPU compatibility issues
    DEVICE = 'cpu'
    torch.set_num_threads(8)  # Use 8 threads for demo
    print(f"Device: {DEVICE} (forced for compatibility)")
    print(f"CPU Threads: {torch.get_num_threads()}")
    
    # Step 1: Load trained model
    print("\n📦 Step 1: Loading trained DDPM model...")
    model_path = 'diffusion_xray_model_final.pt'
    
    if not os.path.exists(model_path):
        # Try checkpoint
        checkpoint_path = 'checkpoints/model_epoch_15.pt'
        if os.path.exists(checkpoint_path):
            model_path = checkpoint_path
        else:
            print(f"❌ Error: Model not found!")
            print(f"   Expected: {model_path} or {checkpoint_path}")
            print(f"   Please train model first: python ddpm_xray.py")
            return
    
    # Initialize model and diffusion
    diffusion = DiffusionProcess(timesteps=1000)
    model = SimpleUNet(in_channels=1, base_channels=64)
    
    # Load weights
    checkpoint = torch.load(model_path, map_location=DEVICE)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model = model.to(DEVICE)
    model.eval()
    
    print(f"✓ Model loaded from: {model_path}")
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Step 2: Load test image
    print("\n📸 Step 2: Loading test chest X-ray...")
    
    dataset_path = find_dataset_path()
    if not dataset_path:
        print("❌ Error: Dataset not found!")
        print("   Please ensure chest X-ray dataset is available")
        return
    
    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])
    
    try:
        test_dataset = ChestXRayDataset(
            dataset_path, 
            split='test', 
            transform=transform, 
            max_samples=10
        )
        
        # Get a test image
        original_image = test_dataset[0].unsqueeze(0)  # [1, 1, 128, 128]
        print(f"✓ Loaded test image from dataset")
        print(f"  Shape: {original_image.shape}")
        print(f"  Value range: [{original_image.min():.2f}, {original_image.max():.2f}]")
        
    except Exception as e:
        print(f"❌ Error loading dataset: {e}")
        return
    
    # Step 3: Add noise (simulate degraded X-ray)
    print("\n🔊 Step 3: Adding artificial noise to simulate degraded X-ray...")
    print("  Simulating: Low-dose imaging / Equipment noise / Poor quality scan")
    
    noise_level = 0.35  # Moderate noise
    noisy_image = add_noise_to_image(original_image, noise_level=noise_level)
    
    print(f"✓ Added Gaussian noise (σ = {noise_level})")
    print(f"  This simulates realistic X-ray degradation")
    
    # Step 4: Denoise with DDPM
    print("\n🧠 Step 4: Denoising with DDPM neural network...")
    
    denoising_strength = 500  # Moderate denoising
    print(f"  Using denoising strength: t = {denoising_strength}")
    print(f"  (Lower t = mild, Higher t = aggressive denoising)")
    
    denoised_image, intermediate_images = denoise_with_ddpm(
        model, 
        diffusion, 
        noisy_image, 
        start_timestep=denoising_strength,
        device=DEVICE
    )
    
    # Step 5: Calculate metrics
    print("\n📊 Step 5: Calculating quality metrics...")
    
    with torch.no_grad():
        # Mean Squared Error
        mse_noisy = F.mse_loss(noisy_image, original_image).item()
        mse_denoised = F.mse_loss(denoised_image.cpu(), original_image).item()
        
        # Peak Signal-to-Noise Ratio
        def calculate_psnr(img1, img2):
            mse = F.mse_loss(img1, img2).item()
            if mse == 0:
                return 100
            return 20 * np.log10(2.0 / np.sqrt(mse))  # Range is [-1, 1]
        
        psnr_noisy = calculate_psnr(noisy_image, original_image)
        psnr_denoised = calculate_psnr(denoised_image.cpu(), original_image)
        
        improvement_mse = ((mse_noisy - mse_denoised) / mse_noisy) * 100
        improvement_psnr = psnr_denoised - psnr_noisy
    
    print(f"\n{'='*60}")
    print(f"📈 QUANTITATIVE RESULTS")
    print(f"{'='*60}")
    print(f"\nMean Squared Error (MSE):")
    print(f"  Noisy vs Original:    {mse_noisy:.6f}")
    print(f"  Denoised vs Original: {mse_denoised:.6f}")
    print(f"  → Improvement: {improvement_mse:.1f}%")
    
    print(f"\nPeak Signal-to-Noise Ratio (PSNR):")
    print(f"  Noisy:    {psnr_noisy:.2f} dB")
    print(f"  Denoised: {psnr_denoised:.2f} dB")
    print(f"  → Improvement: +{improvement_psnr:.2f} dB")
    
    if improvement_mse > 0:
        print(f"\n✅ DENOISING SUCCESSFUL!")
        print(f"   Quality improved by {improvement_mse:.1f}%")
    
    print(f"{'='*60}")
    
    # Step 6: Visualize results
    print("\n🎨 Step 6: Creating visualization...")
    
    visualize_complete_process(
        original_image,
        noisy_image,
        denoised_image.cpu(),
        intermediate_images,
        save_path='demo.png'
    )
    
    # Print educational explanation
    print_stochastic_process_explanation()
    
    # Final summary
    print("="*70)
    print("✅ DEMONSTRATION COMPLETE!")
    print("="*70)
    print("\nFiles created:")
    print("  📊 demo.png - Complete visualization")
    print("\nThis demonstration showed:")
    print("  1. ✓ Forward Markov chain (noise addition)")
    print("  2. ✓ Random walk (progressive degradation)")
    print("  3. ✓ Brownian motion (Gaussian noise increments)")
    print("  4. ✓ Reverse Markov chain (learned denoising)")
    print("  5. ✓ Langevin dynamics (stochastic sampling)")
    print("\nQuantitative improvement:")
    print(f"  • MSE reduced by: {improvement_mse:.1f}%")
    print(f"  • PSNR improved by: +{improvement_psnr:.2f} dB")
    print("="*70 + "\n")


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Demo interrupted by user")
    except Exception as e:
        print(f"\n\n❌ Error occurred: {e}")
        import traceback
        traceback.print_exc()
        print("\nPlease ensure:")
        print("  1. Trained model exists (diffusion_xray_model_final.pt)")
        print("  2. Dataset is available")
        print("  3. All dependencies installed (pip install -r requirements.txt)")
