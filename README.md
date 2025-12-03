<p align="center">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/Medical_Imaging-00D4AA?style=for-the-badge&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCI+PHBhdGggZmlsbD0id2hpdGUiIGQ9Ik0xOSAzSDVjLTEuMSAwLTIgLjktMiAydjE0YzAgMS4xLjkgMiAyIDJoMTRjMS4xIDAgMi0uOSAyLTJWNWMwLTEuMS0uOS0yLTItMnptLTEgMTZINlY2aDEydjEzeiIvPjwvc3ZnPg==&logoColor=white" alt="Medical Imaging"/>
  <img src="https://img.shields.io/badge/Diffusion_Models-FF6F61?style=for-the-badge" alt="Diffusion Models"/>
</p>

<h1 align="center">🩻 DDPM X-Ray Denoising</h1>

<p align="center">
  <strong>Denoising Diffusion Probabilistic Models for Chest X-Ray Image Enhancement</strong>
</p>

<p align="center">
  <em>Transforming noisy medical images into crystal-clear diagnostic quality using stochastic processes</em>
</p>

<p align="center">
  <img src="https://img.shields.io/github/stars/mohanganesh3/xray-denoising?style=social" alt="Stars"/>
  <img src="https://img.shields.io/github/forks/mohanganesh3/xray-denoising?style=social" alt="Forks"/>
  <img src="https://img.shields.io/github/license/mohanganesh3/xray-denoising" alt="License"/>
</p>

---

<p align="center">
  <img src="denoising_comparison.png" alt="Denoising Results" width="800"/>
</p>

<h3 align="center">🔬 Noisy X-Ray → 🧠 DDPM Processing → ✨ Clean X-Ray</h3>

---

## 🌟 Highlights

<table>
<tr>
<td width="50%">

### 🎯 What It Does
- **Denoises** degraded chest X-ray images
- **Generates** synthetic X-rays from pure noise
- **Restores** diagnostic quality from corrupted scans
- **Preserves** critical anatomical details

</td>
<td width="50%">

### 🧮 Stochastic Processes
- **Markov Chains** - Forward diffusion process
- **Random Walk** - Gaussian noise accumulation  
- **Brownian Motion** - Continuous noise increments
- **Langevin Dynamics** - Reverse sampling

</td>
</tr>
</table>

---

## 🎬 Demo

```bash
python demo.py
```

<p align="center">
  <img src="demo_results.png" alt="Demo Results" width="700"/>
</p>

**Output:** Side-by-side comparison showing the complete denoising pipeline with quantitative metrics.

---

## 🏗️ Architecture

```
                    DDPM Framework
    ┌─────────────────────────────────────────┐
    │                                         │
    │   Clean X-Ray                           │
    │       │                                 │
    │       ▼ Forward Diffusion (T=1000)      │
    │   ┌───────────────────────────┐         │
    │   │  x_t = √ᾱ_t·x_0 + √(1-ᾱ_t)·ε      │
    │   │  (Markov Chain + Random Walk)       │
    │   └───────────────────────────┘         │
    │       │                                 │
    │       ▼                                 │
    │   Pure Noise ~ N(0,I)                   │
    │       │                                 │
    │       ▼ Reverse Process (Learned)       │
    │   ┌───────────────────────────┐         │
    │   │  U-Net predicts noise ε_θ          │
    │   │  Langevin dynamics sampling        │
    │   └───────────────────────────┘         │
    │       │                                 │
    │       ▼                                 │
    │   Denoised X-Ray ✨                     │
    │                                         │
    └─────────────────────────────────────────┘
```

---

## 📊 Results

| Metric | Noisy Image | Denoised Image | Improvement |
|--------|-------------|----------------|-------------|
| **MSE** | 0.0824 | 0.0453 | **↓ 45%** |
| **PSNR** | 20.84 dB | 23.43 dB | **↑ +2.6 dB** |
| **Visual Quality** | Degraded | Diagnostic | ✅ |

---

## 🚀 Quick Start

### 1️⃣ Clone Repository
```bash
git clone https://github.com/mohanganesh3/xray-denoising.git
cd xray-denoising
```

### 2️⃣ Install Dependencies
```bash
pip install -r requirements.txt
```

### 3️⃣ Download Dataset
```bash
python download_dataset.py
```

### 4️⃣ Train Model
```bash
python ddpm_xray.py --epochs 15 --batch_size 16
```

### 5️⃣ Run Demo
```bash
python demo.py
```

---

## 📁 Project Structure

```
xray-denoising/
│
├── 🧠 ddpm_xray.py          # Main DDPM implementation (900+ lines)
├── 🎬 demo.py               # Professor demonstration script
├── 🔧 denoise_xray.py       # Standalone denoising tool
├── 📥 download_dataset.py   # Dataset downloader
├── ⚙️ train_optimized.py    # CPU-optimized training
├── 🚀 start_training.sh     # Training launcher script
│
├── 📊 Results/
│   ├── forward_diffusion.png
│   ├── reverse_denoising.png
│   ├── generated_samples.png
│   └── denoising_comparison.png
│
├── 💾 checkpoints/          # Model checkpoints
├── 📝 requirements.txt      # Dependencies
└── 📖 README.md            # This file
```

---

## 🔬 Mathematical Foundation

### Forward Process (Markov Chain)
The forward diffusion gradually adds Gaussian noise:

$$q(\mathbf{x}_t | \mathbf{x}_{t-1}) = \mathcal{N}(\mathbf{x}_t; \sqrt{1-\beta_t}\mathbf{x}_{t-1}, \beta_t\mathbf{I})$$

### Reparameterization (Random Walk)
Direct sampling at any timestep:

$$\mathbf{x}_t = \sqrt{\bar{\alpha}_t}\mathbf{x}_0 + \sqrt{1-\bar{\alpha}_t}\boldsymbol{\epsilon}, \quad \boldsymbol{\epsilon} \sim \mathcal{N}(0, \mathbf{I})$$

### Reverse Process (Learned Markov Chain)
Neural network learns to denoise:

$$p_\theta(\mathbf{x}_{t-1} | \mathbf{x}_t) = \mathcal{N}(\mathbf{x}_{t-1}; \boldsymbol{\mu}_\theta(\mathbf{x}_t, t), \sigma_t^2\mathbf{I})$$

### Training Objective
Minimize noise prediction error:

$$\mathcal{L} = \mathbb{E}_{t, \mathbf{x}_0, \boldsymbol{\epsilon}}\left[\|\boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)\|^2\right]$$

---

## 🛠️ Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--epochs` | 15 | Training epochs |
| `--batch_size` | 16 | Batch size |
| `--timesteps` | 1000 | Diffusion steps |
| `--lr` | 2e-4 | Learning rate |
| `--image_size` | 128 | Image dimensions |

---

## 📈 Training Progress

```
Epoch 1/15  | Loss: 0.0245 | Time: 45min
Epoch 5/15  | Loss: 0.0156 | Time: 45min  ✓ Checkpoint saved
Epoch 10/15 | Loss: 0.0098 | Time: 45min  ✓ Checkpoint saved
Epoch 15/15 | Loss: 0.0067 | Time: 45min  ✓ Final model saved
```

---

## 🎓 Academic Context

This project was developed for the **Applied Stochastic Models** course, demonstrating:

| Concept | Implementation |
|---------|----------------|
| **Markov Chains** | `q_sample()` - Forward transitions |
| **Random Walk** | Training loop - Noise accumulation |
| **Brownian Motion** | `torch.randn()` - Gaussian increments |
| **Langevin Dynamics** | `sample_from_model()` - Reverse sampling |

---

## 📚 References

```bibtex
@article{ho2020denoising,
  title={Denoising Diffusion Probabilistic Models},
  author={Ho, Jonathan and Jain, Ajay and Abbeel, Pieter},
  journal={NeurIPS},
  year={2020}
}
```

- [DDPM Paper (arXiv:2006.11239)](https://arxiv.org/abs/2006.11239)
- [Chest X-Ray Dataset (Kaggle)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)

---

## 👨‍💻 Authors

<table>
<tr>
<td align="center">
<strong>Mohan Ganesh</strong><br/>
<sub>S20230010092</sub>
</td>
<td align="center">
<strong>Sandeep Chakravarthy</strong><br/>
<sub>S20230010091</sub>
</td>
</tr>
</table>

**Group 21** | Applied Stochastic Models | 2025

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

---

<p align="center">
  <strong>⭐ Star this repo if you found it helpful! ⭐</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Made%20with-❤️-red?style=for-the-badge" alt="Made with Love"/>
  <img src="https://img.shields.io/badge/Powered%20by-PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch"/>
</p>
