#!/usr/bin/env python3
"""
Test Script: Denoise a blurry X-ray using trained DDPM model

This script demonstrates the denoising capability you asked for:
Takes a noisy/blurry X-ray → Outputs a clean X-ray
"""

import torch
import torchvision.transforms as transforms
from PIL import Image
import matplotlib.pyplot as plt
import argparse
import os
import sys

# Import from main script
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ddpm_xray import SimpleUNet, DiffusionProcess, denoise_image

def load_model(model_path, device='cpu'):
    """Load trained DDPM model"""
    model = SimpleUNet(in_channels=1, base_channels=64)
    
    checkpoint = torch.load(model_path, map_location=device)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model.eval()
    return model

def denoise_xray_image(image_path, model_path, noise_level=500, output_path='denoised_output.png'):
    """
    Denoise a single X-ray image
    
    Args:
        image_path: Path to noisy X-ray image
        model_path: Path to trained DDPM model
        noise_level: Denoising strength (100-900)
        output_path: Where to save the denoised image
    """
    device = 'cpu'
    print(f"Using device: {device}")
    
    # Load model
    print(f"Loading model from: {model_path}")
    model = load_model(model_path, device)
    model = model.to(device)
    
    # Load diffusion process
    diffusion = DiffusionProcess(timesteps=1000)
    
    # Load and preprocess image
    print(f"Loading image: {image_path}")
    image = Image.open(image_path).convert('L')
    
    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])
    
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    # Denoise
    print(f"Denoising with noise_level={noise_level}...")
    denoised = denoise_image(model, diffusion, image_tensor, noise_level=noise_level, device=device)
    
    # Save result
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    
    # Original (noisy)
    axes[0].imshow(image_tensor.squeeze().cpu().numpy(), cmap='gray')
    axes[0].set_title('Input (Noisy/Blurry)')
    axes[0].axis('off')
    
    # Denoised
    axes[1].imshow(denoised.squeeze().cpu().numpy(), cmap='gray')
    axes[1].set_title('Output (Denoised/Clean)')
    axes[1].axis('off')
    
    plt.suptitle('DDPM Denoising Result', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"✅ Saved denoised result to: {output_path}")
    
    return denoised

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Denoise X-ray images using trained DDPM')
    parser.add_argument('--image', type=str, required=True, help='Path to noisy X-ray image')
    parser.add_argument('--model', type=str, default='diffusion_xray_model_final.pt', help='Path to trained model')
    parser.add_argument('--noise_level', type=int, default=500, help='Denoising strength (100-900)')
    parser.add_argument('--output', type=str, default='denoised_output.png', help='Output path')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.image):
        print(f"❌ Error: Image not found: {args.image}")
        sys.exit(1)
    
    if not os.path.exists(args.model):
        print(f"❌ Error: Model not found: {args.model}")
        print("Please train the model first using: ./start_training.sh")
        sys.exit(1)
    
    denoise_xray_image(args.image, args.model, args.noise_level, args.output)
    print("\n🎉 Denoising complete!")
