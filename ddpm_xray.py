"""
Denoising Diffusion Probabilistic Model (DDPM) for Chest X-Ray Images
Based on: "Denoising Diffusion Probabilistic Models" (Ho et al., 2020)

This implementation demonstrates key stochastic processes:
1. Markov Chain Forward Process (adding noise)
2. Brownian Motion (continuous-time diffusion analogy)
3. Reverse Process (denoising with neural network)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import os
from tqdm import tqdm
import argparse
import logging
import sys
from datetime import datetime
import time

# ============================================================================
# PART 1: STOCHASTIC PROCESS FORMULAS (from DDPM paper)
# ============================================================================

class DiffusionProcess:
    """
    Implements the forward and reverse diffusion processes.
    
    Forward Process (Markov Chain):
        q(x_t | x_{t-1}) = N(x_t; √(1-β_t)·x_{t-1}, β_t·I)
    
    This is a discrete-time Markov chain that gradually adds Gaussian noise.
    In continuous time, this approximates Brownian motion.
    """
    
    def __init__(self, timesteps=1000, beta_start=1e-4, beta_end=0.02):
        """
        Args:
            timesteps: Number of diffusion steps T
            beta_start: β_1 (initial noise level)
            beta_end: β_T (final noise level)
        """
        self.timesteps = timesteps
        
        # Linear schedule for β_t (Equation from Section 4)
        self.betas = torch.linspace(beta_start, beta_end, timesteps)
        
        # Pre-compute important values (Section 2, Equation 4)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)  # ᾱ_t = ∏αs
        self.alphas_cumprod_prev = F.pad(self.alphas_cumprod[:-1], (1, 0), value=1.0)
        
        # Calculations for diffusion q(x_t | x_0) - Equation (4)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        
        # Calculations for posterior q(x_{t-1} | x_t, x_0) - Equation (6-7)
        self.posterior_variance = (
            self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        
        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas)
    
    def q_sample(self, x_0, t, noise=None):
        """
        Forward diffusion: Sample from q(x_t | x_0)
        
        Using the reparameterization (Equation 4):
            x_t = √(ᾱ_t)·x_0 + √(1-ᾱ_t)·ε, where ε ~ N(0, I)
        
        This allows sampling x_t directly without computing x_1, x_2, ..., x_{t-1}
        
        Args:
            x_0: Original image [B, C, H, W]
            t: Timestep [B]
            noise: Optional pre-sampled noise
        
        Returns:
            Noisy image x_t
        """
        if noise is None:
            noise = torch.randn_like(x_0)
        
        sqrt_alphas_cumprod_t = self._extract(self.sqrt_alphas_cumprod, t, x_0.shape)
        sqrt_one_minus_alphas_cumprod_t = self._extract(
            self.sqrt_one_minus_alphas_cumprod, t, x_0.shape
        )
        
        # The forward diffusion formula (Equation 4)
        return sqrt_alphas_cumprod_t * x_0 + sqrt_one_minus_alphas_cumprod_t * noise
    
    def _extract(self, a, t, x_shape):
        """Extract coefficients at specified timesteps, reshape for broadcasting"""
        batch_size = t.shape[0]
        out = a.gather(-1, t.cpu()).float()
        return out.reshape(batch_size, *((1,) * (len(x_shape) - 1))).to(t.device)


# ============================================================================
# PART 2: NEURAL NETWORK (Simple U-Net for denoising)
# ============================================================================

class TimeEmbedding(nn.Module):
    """Sinusoidal time embedding (Section 3.2 and Appendix B)"""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
    
    def forward(self, t):
        device = t.device
        half_dim = self.dim // 2
        embeddings = np.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = t[:, None] * embeddings[None, :]
        embeddings = torch.cat([torch.sin(embeddings), torch.cos(embeddings)], dim=-1)
        return embeddings


class ResidualBlock(nn.Module):
    """Residual block with time embedding (simplified - no normalization for stability)"""
    def __init__(self, in_channels, out_channels, time_emb_dim):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.time_mlp = nn.Linear(time_emb_dim, out_channels)
        
        if in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, 1)
        else:
            self.shortcut = nn.Identity()
    
    def forward(self, x, t_emb):
        h = F.relu(self.conv1(x))
        
        # Add time embedding
        h = h + self.time_mlp(F.relu(t_emb))[:, :, None, None]
        
        h = F.relu(self.conv2(h))
        return h + self.shortcut(x)


class SimpleUNet(nn.Module):
    """
    Simplified U-Net for predicting noise ε_θ(x_t, t)
    Based on Appendix B architecture description
    """
    def __init__(self, in_channels=1, base_channels=64, time_emb_dim=128):
        super().__init__()
        
        # Time embedding
        self.time_mlp = nn.Sequential(
            TimeEmbedding(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim),
            nn.ReLU()
        )
        
        # Encoder (downsampling)
        self.enc1 = ResidualBlock(in_channels, base_channels, time_emb_dim)
        self.enc2 = ResidualBlock(base_channels, base_channels * 2, time_emb_dim)
        self.enc3 = ResidualBlock(base_channels * 2, base_channels * 4, time_emb_dim)
        
        # Bottleneck
        self.bottleneck = ResidualBlock(base_channels * 4, base_channels * 4, time_emb_dim)
        
        # Decoder (upsampling)
        self.dec3 = ResidualBlock(base_channels * 8, base_channels * 2, time_emb_dim)
        self.dec2 = ResidualBlock(base_channels * 4, base_channels, time_emb_dim)
        self.dec1 = ResidualBlock(base_channels * 2, base_channels, time_emb_dim)
        
        # Output layer (predict noise)
        self.out = nn.Conv2d(base_channels, in_channels, 1)
        
        self.pool = nn.MaxPool2d(2)
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
    
    def forward(self, x, t):
        """
        Predict noise ε_θ(x_t, t)
        
        Args:
            x: Noisy image x_t [B, C, H, W]
            t: Timestep [B]
        
        Returns:
            Predicted noise ε_θ [B, C, H, W]
        """
        # Time embedding
        t_emb = self.time_mlp(t)
        
        # Encoder
        e1 = self.enc1(x, t_emb)
        e2 = self.enc2(self.pool(e1), t_emb)
        e3 = self.enc3(self.pool(e2), t_emb)
        
        # Bottleneck
        b = self.bottleneck(self.pool(e3), t_emb)
        
        # Decoder with skip connections
        d3 = self.dec3(torch.cat([self.upsample(b), e3], dim=1), t_emb)
        d2 = self.dec2(torch.cat([self.upsample(d3), e2], dim=1), t_emb)
        d1 = self.dec1(torch.cat([self.upsample(d2), e1], dim=1), t_emb)
        
        return self.out(d1)


# ============================================================================
# PART 3: DATASET
# ============================================================================

class ChestXRayDataset(Dataset):
    """Chest X-Ray Pneumonia Dataset"""
    def __init__(self, root_dir, split='train', transform=None, max_samples=None):
        self.root_dir = root_dir
        self.split = split
        self.transform = transform
        
        # Load image paths
        self.image_paths = []
        split_dir = os.path.join(root_dir, split)
        
        # Check if directory exists
        if not os.path.exists(split_dir):
            raise ValueError(f"Dataset directory not found: {split_dir}")
        
        for class_name in ['NORMAL', 'PNEUMONIA']:
            class_dir = os.path.join(split_dir, class_name)
            if os.path.exists(class_dir):
                for img_name in os.listdir(class_dir):
                    if img_name.lower().endswith(('.jpeg', '.jpg', '.png')):
                        self.image_paths.append(os.path.join(class_dir, img_name))
        
        if len(self.image_paths) == 0:
            raise ValueError(f"No images found in {split_dir}")
        
        if max_samples:
            self.image_paths = self.image_paths[:max_samples]
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('L')  # Grayscale
        
        if self.transform:
            image = self.transform(image)
        
        return image


# ============================================================================
# PART 4: TRAINING (Algorithm 1 from paper)
# ============================================================================

def setup_logging(log_file='training.log'):
    """Setup comprehensive logging to both file and console"""
    # Create logger
    logger = logging.getLogger('DDPM')
    logger.setLevel(logging.INFO)
    
    # Remove existing handlers
    logger.handlers = []
    
    # File handler - detailed logs
    fh = logging.FileHandler(log_file, mode='a')
    fh.setLevel(logging.INFO)
    fh_formatter = logging.Formatter(
        '%(asctime)s | %(levelname)s | %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    fh.setFormatter(fh_formatter)
    
    # Console handler - important info only
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch_formatter = logging.Formatter('%(message)s')
    ch.setFormatter(ch_formatter)
    
    logger.addHandler(fh)
    logger.addHandler(ch)
    
    return logger


def train_diffusion_model(
    model,
    diffusion,
    dataloader,
    epochs=10,
    device='cuda' if torch.cuda.is_available() else 'cpu',
    lr=2e-4,
    save_every=5,
    checkpoint_dir='checkpoints',
    log_file='training.log'
):
    """
    Training procedure following Algorithm 1 from the paper.
    
    Training Objective (Equation 14 - Simplified):
        L_simple(θ) = E_{t,x_0,ε}[||ε - ε_θ(√(ᾱ_t)·x_0 + √(1-ᾱ_t)·ε, t)||²]
    
    Where:
        - x_0: Original image
        - t: Random timestep
        - ε: Random Gaussian noise
        - ε_θ: Neural network prediction of noise
    """
    # Setup logging
    logger = setup_logging(log_file)
    
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    # Create checkpoint directory
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # Log training start
    logger.info("="*70)
    logger.info("🚀 TRAINING STARTED")
    logger.info("="*70)
    logger.info(f"Device: {device}")
    logger.info(f"Epochs: {epochs}")
    logger.info(f"Learning Rate: {lr}")
    logger.info(f"Batch Size: {dataloader.batch_size}")
    logger.info(f"Dataset Size: {len(dataloader.dataset)}")
    logger.info(f"Batches per Epoch: {len(dataloader)}")
    logger.info(f"Total Training Steps: {epochs * len(dataloader)}")
    if device == 'cpu':
        logger.info(f"CPU Threads: {torch.get_num_threads()}")
    logger.info("="*70)
    
    start_time = time.time()
    
    for epoch in range(epochs):
        epoch_start = time.time()
        model.train()
        epoch_loss = 0
        batch_times = []
        
        logger.info(f"\n📊 EPOCH {epoch+1}/{epochs} Started")
        
        pbar = tqdm(dataloader, desc=f'Epoch {epoch+1}/{epochs}', ncols=100)
        for batch_idx, x_0 in enumerate(pbar):
            batch_start = time.time()
            
            x_0 = x_0.to(device)
            batch_size = x_0.shape[0]
            
            # Algorithm 1, Line 3: Sample random timestep t ~ Uniform({1, ..., T})
            t = torch.randint(0, diffusion.timesteps, (batch_size,), device=device)
            
            # Algorithm 1, Line 4: Sample noise ε ~ N(0, I)
            noise = torch.randn_like(x_0)
            
            # Algorithm 1: Get noisy image x_t = √(ᾱ_t)·x_0 + √(1-ᾱ_t)·ε
            x_t = diffusion.q_sample(x_0, t, noise)
            
            # Algorithm 1, Line 5: Predict noise and compute loss
            predicted_noise = model(x_t, t)
            loss = F.mse_loss(predicted_noise, noise)
            
            # Gradient descent
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            batch_time = time.time() - batch_start
            batch_times.append(batch_time)
            
            # Update progress bar
            avg_batch_time = np.mean(batch_times[-10:])  # Last 10 batches
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'avg_loss': f'{epoch_loss/(batch_idx+1):.4f}',
                'batch_time': f'{avg_batch_time:.2f}s'
            })
            
            # Log every 50 batches
            if (batch_idx + 1) % 50 == 0:
                logger.info(
                    f"  Batch {batch_idx+1}/{len(dataloader)} | "
                    f"Loss: {loss.item():.4f} | "
                    f"Avg Loss: {epoch_loss/(batch_idx+1):.4f} | "
                    f"Batch Time: {avg_batch_time:.2f}s"
                )
        
        avg_loss = epoch_loss / len(dataloader)
        epoch_time = time.time() - epoch_start
        
        logger.info(f"\n✅ EPOCH {epoch+1} COMPLETED")
        logger.info(f"  Average Loss: {avg_loss:.4f}")
        logger.info(f"  Epoch Time: {epoch_time/60:.2f} minutes")
        logger.info(f"  Time per Batch: {np.mean(batch_times):.2f}s")
        logger.info(f"  Total Time Elapsed: {(time.time()-start_time)/60:.2f} minutes")
        
        # Save checkpoint
        if (epoch + 1) % save_every == 0 or (epoch + 1) == epochs:
            checkpoint_path = os.path.join(checkpoint_dir, f'model_epoch_{epoch+1}.pt')
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_loss,
                'time_elapsed': time.time() - start_time,
            }, checkpoint_path)
            logger.info(f"  💾 Checkpoint saved: {checkpoint_path}")
    
    total_time = time.time() - start_time
    logger.info("\n" + "="*70)
    logger.info("🎉 TRAINING COMPLETED")
    logger.info("="*70)
    logger.info(f"Total Training Time: {total_time/3600:.2f} hours")
    logger.info(f"Final Average Loss: {avg_loss:.4f}")
    logger.info("="*70)
    
    return model


# ============================================================================
# PART 5: SAMPLING (Algorithm 2 from paper - Reverse Process)
# ============================================================================

@torch.no_grad()
def denoise_image(model, diffusion, noisy_image, noise_level=500, device='cuda'):
    """
    Denoise a noisy/blurry X-ray image using the trained DDPM model.
    
    This is what you asked for! Takes a noisy X-ray and makes it clear.
    
    How it works:
    1. Take the noisy image and add DDPM noise to timestep t=noise_level
    2. Run the reverse diffusion process from t to 0
    3. Return the denoised image
    
    Args:
        model: Trained DDPM model
        diffusion: DiffusionProcess instance
        noisy_image: Input noisy X-ray [B, C, H, W] or [C, H, W]
        noise_level: How much DDPM process to apply (1-1000)
                    - Low (100-300): Mild denoising for slightly noisy images
                    - Medium (400-600): Moderate denoising for moderately noisy images  
                    - High (700-900): Strong denoising for very noisy images
        device: 'cuda' or 'cpu'
    
    Returns:
        Denoised X-ray image
    """
    model.eval()
    
    # Handle single image input
    if noisy_image.dim() == 3:
        noisy_image = noisy_image.unsqueeze(0)
    
    noisy_image = noisy_image.to(device)
    batch_size = noisy_image.shape[0]
    
    # Step 1: Add DDPM noise to the input image to timestep t=noise_level
    t = torch.full((batch_size,), noise_level, device=device, dtype=torch.long)
    x_t = diffusion.q_sample(noisy_image, t)
    
    print(f"Denoising from timestep {noise_level} to 0...")
    
    # Step 2: Run reverse diffusion from t=noise_level down to t=0
    for t_step in tqdm(reversed(range(noise_level)), desc='Denoising', total=noise_level):
        t_batch = torch.full((batch_size,), t_step, device=device, dtype=torch.long)
        
        # Predict noise
        predicted_noise = model(x_t, t_batch)
        
        # Extract coefficients
        alpha_t = diffusion._extract(diffusion.alphas, t_batch, x_t.shape)
        beta_t = diffusion._extract(diffusion.betas, t_batch, x_t.shape)
        sqrt_one_minus_alpha_t_cumprod = diffusion._extract(
            diffusion.sqrt_one_minus_alphas_cumprod, t_batch, x_t.shape
        )
        sqrt_recip_alpha_t = diffusion._extract(diffusion.sqrt_recip_alphas, t_batch, x_t.shape)
        
        # Compute mean
        model_mean = sqrt_recip_alpha_t * (
            x_t - beta_t * predicted_noise / sqrt_one_minus_alpha_t_cumprod
        )
        
        # Add noise if not final step
        if t_step > 0:
            noise = torch.randn_like(x_t)
            posterior_variance_t = diffusion._extract(diffusion.posterior_variance, t_batch, x_t.shape)
            x_t = model_mean + torch.sqrt(posterior_variance_t) * noise
        else:
            x_t = model_mean
    
    return x_t


@torch.no_grad()
def sample_from_model(model, diffusion, image_size=(128, 128), batch_size=4, device='cuda'):
    """
    Sampling procedure following Algorithm 2 from the paper.
    
    This implements the reverse Markov chain:
        p_θ(x_{t-1} | x_t) = N(x_{t-1}; μ_θ(x_t, t), σ_t²·I)
    
    Where:
        μ_θ(x_t, t) = 1/√(α_t) · (x_t - β_t/√(1-ᾱ_t)·ε_θ(x_t, t))
    """
    model.eval()
    
    # Algorithm 2, Line 1: Start from pure noise x_T ~ N(0, I)
    x_t = torch.randn(batch_size, 1, *image_size).to(device)
    
    images = [x_t.cpu()]
    
    # Algorithm 2, Line 2: Iterate from t=T down to t=1
    for t in tqdm(reversed(range(diffusion.timesteps)), desc='Sampling', total=diffusion.timesteps):
        t_batch = torch.full((batch_size,), t, device=device, dtype=torch.long)
        
        # Predict noise ε_θ(x_t, t)
        predicted_noise = model(x_t, t_batch)
        
        # Extract coefficients
        alpha_t = diffusion._extract(diffusion.alphas, t_batch, x_t.shape)
        alpha_t_cumprod = diffusion._extract(diffusion.alphas_cumprod, t_batch, x_t.shape)
        beta_t = diffusion._extract(diffusion.betas, t_batch, x_t.shape)
        sqrt_one_minus_alpha_t_cumprod = diffusion._extract(
            diffusion.sqrt_one_minus_alphas_cumprod, t_batch, x_t.shape
        )
        sqrt_recip_alpha_t = diffusion._extract(diffusion.sqrt_recip_alphas, t_batch, x_t.shape)
        
        # Algorithm 2, Line 4: Compute mean μ_θ(x_t, t)
        model_mean = sqrt_recip_alpha_t * (
            x_t - beta_t * predicted_noise / sqrt_one_minus_alpha_t_cumprod
        )
        
        # Algorithm 2, Line 3: Add noise if t > 0
        if t > 0:
            noise = torch.randn_like(x_t)
            posterior_variance_t = diffusion._extract(diffusion.posterior_variance, t_batch, x_t.shape)
            x_t = model_mean + torch.sqrt(posterior_variance_t) * noise
        else:
            x_t = model_mean
        
        # Save intermediate steps for visualization
        if t % 100 == 0:
            images.append(x_t.cpu())
    
    return x_t, images


# ============================================================================
# PART 6: VISUALIZATION
# ============================================================================

def visualize_diffusion_process(original_images, diffusion, num_steps=10, save_path='forward_diffusion.png'):
    """Visualize the forward diffusion process (Markov chain)"""
    fig, axes = plt.subplots(2, num_steps, figsize=(20, 4))
    timesteps = torch.linspace(0, diffusion.timesteps - 1, num_steps).long()
    
    for idx in range(2):
        x_0 = original_images[idx:idx+1]
        
        for i, t in enumerate(timesteps):
            t_batch = torch.full((1,), t, dtype=torch.long)
            x_t = diffusion.q_sample(x_0, t_batch)
            
            axes[idx, i].imshow(x_t.squeeze().cpu().numpy(), cmap='gray')
            axes[idx, i].axis('off')
            axes[idx, i].set_title(f't={t.item()}')
    
    plt.suptitle('Forward Diffusion Process (Markov Chain - Adding Noise)')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


def visualize_denoising_process(denoising_steps, save_path='reverse_denoising.png'):
    """Visualize the reverse process (denoising)"""
    num_steps = len(denoising_steps)
    fig, axes = plt.subplots(1, min(num_steps, 10), figsize=(20, 2))
    
    step_indices = np.linspace(0, num_steps - 1, min(num_steps, 10)).astype(int)
    
    for i, step_idx in enumerate(step_indices):
        img = denoising_steps[step_idx][0, 0].cpu().numpy()
        axes[i].imshow(img, cmap='gray')
        axes[i].axis('off')
        axes[i].set_title(f'Step {step_idx}')
    
    plt.suptitle('Reverse Process (Denoising)')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


def visualize_generated_samples(generated_images, save_path='generated_samples.png'):
    """Visualize final generated samples"""
    num_samples = generated_images.shape[0]
    fig, axes = plt.subplots(1, num_samples, figsize=(3*num_samples, 3))
    
    if num_samples == 1:
        axes = [axes]
    
    for i in range(num_samples):
        axes[i].imshow(generated_images[i, 0].cpu().numpy(), cmap='gray')
        axes[i].axis('off')
        axes[i].set_title(f'Generated {i+1}')
    
    plt.suptitle('Final Generated X-Ray Images')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


def visualize_denoising_comparison(original, noisy, denoised, save_path='denoising_comparison.png'):
    """
    Visualize comparison between original, noisy, and denoised X-rays.
    This shows the denoising capability you asked about!
    """
    num_samples = min(original.shape[0], 4)
    fig, axes = plt.subplots(num_samples, 3, figsize=(9, 3*num_samples))
    
    if num_samples == 1:
        axes = axes.reshape(1, -1)
    
    for i in range(num_samples):
        # Original
        axes[i, 0].imshow(original[i, 0].cpu().numpy(), cmap='gray')
        axes[i, 0].axis('off')
        axes[i, 0].set_title('Original (Clean)')
        
        # Noisy
        axes[i, 1].imshow(noisy[i, 0].cpu().numpy(), cmap='gray')
        axes[i, 1].axis('off')
        axes[i, 1].set_title('Noisy (Input)')
        
        # Denoised
        axes[i, 2].imshow(denoised[i, 0].cpu().numpy(), cmap='gray')
        axes[i, 2].axis('off')
        axes[i, 2].set_title('Denoised (Output)')
    
    plt.suptitle('DDPM Denoising: Noisy X-Ray → Clean X-Ray', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")



# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def find_dataset_path():
    """Auto-detect dataset path from common locations"""
    possible_paths = [
        './chest_xray',
        './data/chest_xray',
        os.path.expanduser('~/.cache/kagglehub/datasets/paultimothymooney/chest-xray-pneumonia/versions/2/chest_xray'),
        './chest_xray/chest_xray',  # Nested structure
    ]
    
    for path in possible_paths:
        if os.path.exists(path):
            # Check if it has the expected structure
            train_dir = os.path.join(path, 'train')
            if os.path.exists(train_dir):
                return path
    
    return None


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='Train DDPM on Chest X-Ray Images')
    parser.add_argument('--data_path', type=str, default=None, help='Path to chest_xray dataset')
    parser.add_argument('--image_size', type=int, default=128, help='Image size for training')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size')
    parser.add_argument('--epochs', type=int, default=10, help='Number of training epochs')
    parser.add_argument('--timesteps', type=int, default=1000, help='Number of diffusion timesteps')
    parser.add_argument('--lr', type=float, default=2e-4, help='Learning rate')
    parser.add_argument('--max_samples', type=int, default=None, help='Limit number of training samples')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints', help='Directory to save checkpoints')
    parser.add_argument('--num_workers', type=int, default=2, help='Number of dataloader workers')
    parser.add_argument('--generate_only', action='store_true', help='Only generate samples from existing model')
    parser.add_argument('--denoise_demo', action='store_true', help='Demo: denoise noisy X-rays (what you asked for!)')
    parser.add_argument('--noise_level', type=int, default=500, help='Noise level for denoising (100-900)')
    parser.add_argument('--model_path', type=str, default=None, help='Path to pretrained model')
    parser.add_argument('--force_cpu', action='store_true', help='Force CPU training (use all 48 cores)')
    
    args = parser.parse_args()
    
    # Device configuration - FORCE CPU if requested
    if args.force_cpu:
        DEVICE = 'cpu'
        # Set CPU threading for all 48 cores
        torch.set_num_threads(48)
        torch.set_num_interop_threads(48)
        os.environ['OMP_NUM_THREADS'] = '48'
        os.environ['MKL_NUM_THREADS'] = '48'
        print(f"✅ FORCED CPU MODE: Using all 48 cores")
        print(f"   PyTorch threads: {torch.get_num_threads()}")
    else:
        DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {DEVICE}")
    
    # Find dataset path
    if args.data_path is None:
        args.data_path = find_dataset_path()
        if args.data_path is None:
            print("ERROR: Dataset not found!")
            print("\nPlease specify dataset path with --data_path argument.")
            print("\nExpected structure:")
            print("  chest_xray/")
            print("  ├── train/")
            print("  │   ├── NORMAL/")
            print("  │   └── PNEUMONIA/")
            print("  ├── test/")
            print("  └── val/")
            print("\nIf you downloaded via kagglehub, the path might be:")
            print("  ~/.cache/kagglehub/datasets/paultimothymooney/chest-xray-pneumonia/versions/2/chest_xray")
            return
        else:
            print(f"Auto-detected dataset at: {args.data_path}")
    
    # Data preparation
    transform = transforms.Compose([
        transforms.Resize((args.image_size, args.image_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])  # Scale to [-1, 1]
    ])
    
    # Initialize diffusion process
    diffusion = DiffusionProcess(timesteps=args.timesteps)
    print(f"Initialized diffusion process with {args.timesteps} timesteps")
    
    # Initialize model
    model = SimpleUNet(in_channels=1, base_channels=64)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model initialized with {total_params:,} parameters")
    
    # Load pretrained model if provided
    if args.model_path:
        if os.path.exists(args.model_path):
            checkpoint = torch.load(args.model_path, map_location=DEVICE)
            if 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
                print(f"Loaded model from: {args.model_path}")
            else:
                model.load_state_dict(checkpoint)
                print(f"Loaded model weights from: {args.model_path}")
        else:
            print(f"Warning: Model file not found: {args.model_path}")
    
    if not args.generate_only:
        # Create dataset and dataloader
        try:
            dataset = ChestXRayDataset(
                args.data_path, 
                split='train', 
                transform=transform, 
                max_samples=args.max_samples
            )
            dataloader = DataLoader(
                dataset, 
                batch_size=args.batch_size, 
                shuffle=True, 
                num_workers=args.num_workers,
                pin_memory=True if DEVICE == 'cuda' else False
            )
            print(f"Loaded {len(dataset)} training images")
        except Exception as e:
            print(f"Error loading dataset: {e}")
            return
        
        # Visualize forward process
        print("\nVisualizing forward diffusion process...")
        sample_images = next(iter(dataloader))[:2]
        visualize_diffusion_process(sample_images, diffusion)
        
        # Train model
        print("\nStarting training...")
        model = train_diffusion_model(
            model, 
            diffusion, 
            dataloader, 
            epochs=args.epochs, 
            device=DEVICE,
            lr=args.lr,
            checkpoint_dir=args.checkpoint_dir,
            log_file='training.log'
        )
        
        # Save final model
        final_model_path = 'diffusion_xray_model_final.pt'
        torch.save({
            'model_state_dict': model.state_dict(),
            'config': {
                'image_size': args.image_size,
                'timesteps': args.timesteps,
            }
        }, final_model_path)
        print(f"\nFinal model saved to: {final_model_path}")
    
    # Demo: Denoising capability (what you asked for!)
    if args.denoise_demo or not args.generate_only:
        print("\n" + "="*60)
        print("DEMONSTRATING DENOISING CAPABILITY")
        print("(Making noisy X-rays clear - what you asked about!)")
        print("="*60)
        
        try:
            # Load some test images
            test_dataset = ChestXRayDataset(
                args.data_path, 
                split='test', 
                transform=transform, 
                max_samples=4
            )
            test_loader = DataLoader(test_dataset, batch_size=4, shuffle=False)
            test_images = next(iter(test_loader)).to(DEVICE)
            
            # Simulate noisy X-rays (add artificial noise)
            print("\nCreating artificially noisy X-rays...")
            noise = torch.randn_like(test_images) * 0.3  # Add Gaussian noise
            noisy_images = test_images + noise
            noisy_images = torch.clamp(noisy_images, -1, 1)  # Keep in valid range
            
            # Denoise using our trained model
            print(f"\nDenoising with DDPM (noise_level={args.noise_level})...")
            denoised_images = denoise_image(
                model, 
                diffusion, 
                noisy_images, 
                noise_level=args.noise_level,
                device=DEVICE
            )
            
            # Visualize comparison
            visualize_denoising_comparison(
                test_images, 
                noisy_images, 
                denoised_images,
                save_path='denoising_comparison.png'
            )
            
            print("\n✅ Denoising demo complete!")
            print("Check 'denoising_comparison.png' to see noisy → clean transformation!")
            
        except Exception as e:
            print(f"\nCouldn't run denoising demo: {e}")
            print("(This requires test dataset - run training first)")
    
    # Generate samples from scratch
    if not args.denoise_demo:
        print("\n" + "="*60)
        print("GENERATING NEW X-RAYS FROM RANDOM NOISE")
        print("="*60)
        print("\nGenerating samples from noise...")
        model = model.to(DEVICE)
        generated_images, denoising_steps = sample_from_model(
            model, 
            diffusion, 
            image_size=(args.image_size, args.image_size), 
            batch_size=4, 
            device=DEVICE
        )
        
        # Visualize results
        print("\nSaving visualizations...")
        visualize_denoising_process(denoising_steps)
        visualize_generated_samples(generated_images)

    
    print("\n" + "="*60)
    print("Project complete!")
    print("="*60)
    print("\nGenerated files:")
    print("  - forward_diffusion.png (if training)")
    print("  - reverse_denoising.png (generation process)")
    print("  - generated_samples.png (new X-rays from scratch)")
    if args.denoise_demo or not args.generate_only:
        print("  - denoising_comparison.png (noisy → clean X-rays) ⭐ THIS IS WHAT YOU ASKED FOR!")
    if not args.generate_only:
        print(f"  - {args.checkpoint_dir}/ (model checkpoints)")
        print("  - diffusion_xray_model_final.pt")
    
    print("\n" + "="*60)
    print("BOTH CAPABILITIES DEMONSTRATED:")
    print("="*60)
    print("1. ✅ Image Generation: Create new X-rays from random noise")
    print("2. ✅ Image Denoising: Make noisy X-rays clear (your question!)")
    print("\nThe same model can do BOTH tasks!")


if __name__ == '__main__':
    main()
