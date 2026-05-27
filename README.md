<p align="center">
  <h1 align="center">⚡ Anti Gravity</h1>
  <p align="center"><strong>AI Image Studio — Generate, Enhance, Transform</strong></p>
  <p align="center">
    A production-grade, fully local AI image generation and editing application.<br/>
    Powered by Stable Diffusion • Optimized for NVIDIA RTX • Unlimited & Offline
  </p>
</p>

![Anti Gravity UI Preview](./screenshots/preview1.png)

![Gallery View](./screenshots/preview2.png)

![Model Manager](./screenshots/preview3.png)

---

## ✨ Features

### 🎨 AI Image Generation
- **Text-to-Image** — Generate images from text prompts with full control over every parameter
- **Image-to-Image** — Transform existing images with AI-powered style transfer
- **Batch Generation** — Generate multiple variations simultaneously
- **Multiple Models** — Support for SD 1.5, SDXL, SDXL Lightning, and more

### 🔧 AI Photo Enhancement
- **Face Restoration** — GFPGAN & CodeFormer for photorealistic face recovery
- **Image Upscaling** — RealESRGAN 2x/4x super-resolution
- **Auto Enhancement** — One-click face restore + upscale pipeline

### 📦 Model Manager
- **One-Click Install** — Download models directly from HuggingFace
- **Model Switching** — Hot-swap between models without restarting
- **LoRA Support** — Load custom LoRA weights
- **VRAM Estimation** — See VRAM requirements before loading

### 🖥️ Professional UI
- **Dark Futuristic Theme** — Anti Gravity's signature weightless aesthetic
- **Resizable Panels** — Customize your workspace layout
- **Real-Time Preview** — Watch images generate step-by-step
- **VRAM Monitor** — Live GPU memory tracking
- **Image Gallery** — Browse, favorite, and manage generated images

### ⚡ Performance
- **4GB VRAM Optimized** — Runs on RTX 2050 and similar GPUs
- **Smart Memory Management** — Automatic CPU offloading and VRAM optimization
- **Async Pipeline** — Non-blocking generation with task queue
- **WebSocket Updates** — Real-time progress without polling

---

## 💻 System Requirements

### Minimum
| Component | Requirement |
|-----------|-------------|
| **OS** | Windows 10/11 (64-bit) |
| **GPU** | NVIDIA GPU with 4GB+ VRAM (RTX 2050 or better) |
| **RAM** | 16 GB |
| **Storage** | 20 GB free (base) + 2-7 GB per model |
| **CUDA** | CUDA 12.4 compatible driver |
| **Python** | Python 3.10+ |
| **Node.js** | Node.js 18+ |

### Recommended
| Component | Recommendation |
|-----------|----------------|
| **GPU** | NVIDIA RTX 3060+ (8GB+ VRAM) |
| **RAM** | 32 GB |
| **Storage** | 50+ GB free |
| **SSD** | NVMe SSD for fast model loading |

---

## 🚀 Quick Start

### Step 1: Clone the Repository
**Important Note on AI Models:** The model weight files (`.safetensors`, `.bin`, etc.) are **intentionally NOT included** in this GitHub repository. This is to save storage space and bandwidth, as AI models can be many gigabytes in size. 
Instead, the application features a built-in **Model Manager** that will automatically download the required models directly from HuggingFace into the `backend/ai_models/` directory the first time you try to use them in the UI.

To get the code, open your terminal and run:
```bash
git clone https://github.com/Akhil-V04/AI_Image-_Generator.git
cd AI_Image-_Generator
```

### Step 2: One-Click Setup (Recommended)
```bash
# Run the installer (you should already be in the downloaded folder)

# Run the installer
setup.bat
```

The installer will:
1. Check for NVIDIA GPU and CUDA support
2. Create a Python virtual environment
3. Install PyTorch with CUDA acceleration
4. Install all Python dependencies
5. Install Node.js frontend dependencies
6. Create necessary directories

### Option 2: Manual Setup

#### Backend Setup
```bash
cd backend

# Create virtual environment
python -m venv venv
venv\Scripts\activate

# Install PyTorch with CUDA 12.4
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# Install dependencies
pip install -r requirements.txt
```

#### Frontend Setup
```bash
cd frontend

# Install dependencies
npm install
```

### Launch
```bash
# Use the launch script
start.bat

# Or manually:
# Terminal 1: Backend
cd backend && venv\Scripts\activate && python -m uvicorn app.main:app --host 0.0.0.0 --port 8000

# Terminal 2: Frontend
cd frontend && npm run dev
```

Open **http://localhost:3000** in your browser.

---

## 📁 Project Structure

```
Ai_image_generator/
├── backend/                 # FastAPI Python backend
│   ├── app/
│   │   ├── main.py         # FastAPI application
│   │   ├── config.py       # Configuration
│   │   ├── routes/         # API endpoints
│   │   ├── engine/         # AI pipeline modules
│   │   └── utils/          # Utilities
│   ├── requirements.txt
│   └── venv/               # Python virtual environment
├── frontend/                # Next.js React frontend
│   ├── src/
│   │   ├── app/            # Next.js pages
│   │   ├── components/     # React components
│   │   ├── stores/         # Zustand state
│   │   ├── hooks/          # Custom hooks
│   │   └── lib/            # Utilities & constants
│   └── package.json
├── ai_models/               # Downloaded AI models
│   ├── checkpoints/        # Base model weights
│   ├── loras/              # LoRA weights
│   ├── vaes/               # VAE models
│   ├── controlnet/         # ControlNet models
│   ├── embeddings/         # Text embeddings
│   └── enhancement/        # GFPGAN, RealESRGAN, etc.
├── outputs/                 # Generated images
│   ├── txt2img/
│   ├── img2img/
│   └── enhanced/
├── workflows/               # Saved workflows
├── setup.bat               # Windows installer
├── start.bat               # Launch script
└── README.md               # This file
```

---

## 🎛️ VRAM Optimization Guide

Anti Gravity automatically detects your GPU and applies the optimal settings. Here's what happens on different VRAM levels:

### 4GB VRAM (RTX 2050, GTX 1650, etc.)
- **Model CPU Offloading** — Models move to system RAM when not in use
- **Attention Slicing** — Reduces peak VRAM during generation
- **VAE Tiling** — Decodes images in tiles to save memory
- **FP16 Precision** — All computations in half-precision
- **Default Resolution**: 768×768 (SDXL), 512×512 (SD 1.5)
- **Expected Speed**: 30-120 seconds per image

### 8GB VRAM (RTX 3060, RTX 4060, etc.)
- **Attention Slicing** + **VAE Tiling** only
- **Default Resolution**: 1024×1024
- **Expected Speed**: 10-30 seconds per image

### 12GB+ VRAM (RTX 3080, RTX 4080, etc.)
- **Minimal optimization** — Full speed generation
- **Default Resolution**: 1024×1024 and above
- **Expected Speed**: 5-15 seconds per image

### Tips for 4GB VRAM Users
1. **Use SDXL Lightning** — Only needs 4 steps vs 20+ for standard models
2. **Prefer SD 1.5 models** — Half the VRAM of SDXL
3. **Generate one image at a time** — Batch generation increases VRAM usage
4. **Close other GPU-intensive apps** — Browsers, games, etc.
5. **Use 768×768 or smaller** — Higher resolutions need more VRAM
6. **Enhance separately** — Don't run face restore during generation

---

## 🎨 Supported Models

### Generation Models
| Model | Type | Size | VRAM | Quality |
|-------|------|------|------|---------|
| SDXL Lightning | SDXL | ~6.5 GB | 3-4 GB | ⭐⭐⭐⭐ |
| Realistic Vision v5.1 | SD 1.5 | ~2 GB | 2-3 GB | ⭐⭐⭐⭐ |
| DreamShaper 8 | SD 1.5 | ~2 GB | 2-3 GB | ⭐⭐⭐⭐ |
| Juggernaut XL | SDXL | ~6.5 GB | 3-4 GB | ⭐⭐⭐⭐⭐ |
| DreamShaper XL | SDXL | ~6.5 GB | 3-4 GB | ⭐⭐⭐⭐ |
| Anything V5 | SD 1.5 | ~2 GB | 2-3 GB | ⭐⭐⭐⭐ |
| SDXL Base 1.0 | SDXL | ~6.5 GB | 3-4 GB | ⭐⭐⭐ |

### Enhancement Models
| Model | Purpose | Size |
|-------|---------|------|
| GFPGAN v1.4 | Face Restoration | ~350 MB |
| CodeFormer | Face Restoration | ~380 MB |
| RealESRGAN x4plus | 4x Upscaling | ~64 MB |
| RealESRGAN x4plus-anime | Anime Upscaling | ~64 MB |

---

## 🔑 Key Principles

- **🔒 Fully Local** — No cloud APIs, no telemetry, no accounts
- **♾️ Unlimited** — No generation limits, no subscriptions
- **🎯 Your Control** — Full control over models, settings, and outputs
- **⚡ Optimized** — Runs efficiently on consumer hardware
- **🔓 Open** — Built with open-source AI models

---

## 🐛 Troubleshooting

### "CUDA not available"
- Ensure you have an NVIDIA GPU
- Update to the latest NVIDIA drivers
- Verify CUDA installation: `nvidia-smi`

### "Out of Memory (OOM)"
- Reduce image resolution
- Use SD 1.5 models instead of SDXL
- Close other GPU-intensive applications
- Click "Clear VRAM" in the status bar
- Enable Low VRAM mode in settings

### Backend won't start
- Ensure Python 3.10+ is installed
- Activate the virtual environment: `backend\venv\Scripts\activate`
- Check all dependencies: `pip install -r requirements.txt`

### Frontend won't start
- Ensure Node.js 18+ is installed
- Install dependencies: `cd frontend && npm install`
- Check for port conflicts on 3000

---

## 📝 License

This project is for personal use. AI models have their own licenses — check each model's page on HuggingFace for details.

---

<p align="center">
  Built with ⚡ by <strong>Anti Gravity</strong>
</p>
