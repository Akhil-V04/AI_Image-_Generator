"""
Anti Gravity - Model Downloader
Download AI models from HuggingFace Hub.
"""

import os
import logging
from typing import Optional, Callable
from pathlib import Path

logger = logging.getLogger("anti_gravity.downloader")

# Registry of supported models
MODEL_REGISTRY: dict[str, dict] = {
    # SD 1.5 Models
    "realistic-vision-v51": {
        "name": "Realistic Vision v5.1",
        "repo_id": "SG161222/Realistic_Vision_V5.1_noVAE",
        "type": "checkpoint",
        "model_type": "sd15",
        "size_gb": 2.0,
        "vram_estimate_gb": 3.0,
        "category": "Photorealistic",
        "description": "Best photorealistic SD 1.5 model. Great for portraits and realistic images.",
    },
    "dreamshaper-8": {
        "name": "DreamShaper 8",
        "repo_id": "Lykon/DreamShaper",
        "type": "checkpoint",
        "model_type": "sd15",
        "size_gb": 2.0,
        "vram_estimate_gb": 3.0,
        "category": "General",
        "description": "Versatile model for creative and realistic images.",
    },
    "anything-v5": {
        "name": "Anything V5",
        "repo_id": "stablediffusionapi/anything-v5",
        "type": "checkpoint",
        "model_type": "sd15",
        "size_gb": 2.0,
        "vram_estimate_gb": 3.0,
        "category": "Anime",
        "description": "Popular anime and illustration model.",
    },
    # SDXL Models
    "sdxl-base": {
        "name": "SDXL Base 1.0",
        "repo_id": "stabilityai/stable-diffusion-xl-base-1.0",
        "type": "checkpoint",
        "model_type": "sdxl",
        "size_gb": 6.5,
        "vram_estimate_gb": 4.0,
        "category": "General",
        "description": "Official SDXL base model. High quality, needs CPU offloading on 4GB.",
    },
    "sdxl-lightning": {
        "name": "SDXL Lightning (4-step)",
        "repo_id": "ByteDance/SDXL-Lightning",
        "type": "checkpoint",
        "model_type": "sdxl",
        "size_gb": 6.5,
        "vram_estimate_gb": 4.0,
        "category": "Fast",
        "description": "Ultra-fast SDXL. Only needs 4 steps! Best for 4GB VRAM.",
    },
    "juggernaut-xl": {
        "name": "Juggernaut XL v9",
        "repo_id": "RunDiffusion/Juggernaut-XL-v9",
        "type": "checkpoint",
        "model_type": "sdxl",
        "size_gb": 6.5,
        "vram_estimate_gb": 4.0,
        "category": "Photorealistic",
        "description": "Top-tier photorealistic SDXL model.",
    },
    "dreamshaper-xl": {
        "name": "DreamShaper XL",
        "repo_id": "Lykon/DreamShaper-xl-v2-turbo",
        "type": "checkpoint",
        "model_type": "sdxl",
        "size_gb": 6.5,
        "vram_estimate_gb": 4.0,
        "category": "General",
        "description": "Versatile SDXL model with turbo speed.",
    },
    # Enhancement Models
    "gfpgan-v14": {
        "name": "GFPGAN v1.4",
        "repo_id": "TencentARC/GFPGAN",
        "filename": "GFPGANv1.4.pth",
        "url": "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.4/GFPGANv1.4.pth",
        "type": "enhancement",
        "model_type": "enhancement",
        "size_gb": 0.35,
        "vram_estimate_gb": 0.5,
        "category": "Enhancement",
        "description": "Face restoration model. Fixes blurry/damaged faces.",
    },
    "realesrgan-x4": {
        "name": "RealESRGAN x4plus",
        "repo_id": "sberbank-ai/Real-ESRGAN",
        "filename": "RealESRGAN_x4plus.pth",
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
        "type": "enhancement",
        "model_type": "enhancement",
        "size_gb": 0.064,
        "vram_estimate_gb": 0.5,
        "category": "Enhancement",
        "description": "4x image upscaling. Restores detail and sharpness.",
    },
    "realesrgan-anime": {
        "name": "RealESRGAN x4 Anime",
        "repo_id": "sberbank-ai/Real-ESRGAN",
        "filename": "RealESRGAN_x4plus_anime_6B.pth",
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
        "type": "enhancement",
        "model_type": "enhancement",
        "size_gb": 0.064,
        "vram_estimate_gb": 0.5,
        "category": "Enhancement",
        "description": "4x upscaling optimized for anime/illustration.",
    },
}


class ModelDownloader:
    """Download and manage AI models."""

    def __init__(self, base_dir: str = "ai_models"):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def get_model_dir(self, model_type: str) -> Path:
        """Get the directory for a model type."""
        type_dirs = {
            "checkpoint": self.base_dir / "checkpoints",
            "lora": self.base_dir / "loras",
            "vae": self.base_dir / "vaes",
            "controlnet": self.base_dir / "controlnet",
            "embedding": self.base_dir / "embeddings",
            "enhancement": self.base_dir / "enhancement",
        }
        d = type_dirs.get(model_type, self.base_dir / model_type)
        d.mkdir(parents=True, exist_ok=True)
        return d

    def check_model_exists(self, model_id: str) -> bool:
        """Check if a model is already downloaded."""
        info = MODEL_REGISTRY.get(model_id)
        if not info:
            return False

        model_dir = self.get_model_dir(info["type"])

        # For HF models, check if the directory exists
        if info["type"] == "checkpoint":
            repo_name = info["repo_id"].replace("/", "_")
            return (model_dir / repo_name).exists()
        elif "filename" in info:
            return (model_dir / info["filename"]).exists()

        return False

    def list_installed_models(self) -> list[dict]:
        """List all installed models."""
        installed = []
        for model_id, info in MODEL_REGISTRY.items():
            if self.check_model_exists(model_id):
                installed.append({
                    "id": model_id,
                    **info,
                    "installed": True,
                })
        # Also scan for custom models
        for subdir in ["checkpoints", "loras", "vaes"]:
            scan_dir = self.base_dir / subdir
            if scan_dir.exists():
                for item in scan_dir.iterdir():
                    if item.suffix in (".safetensors", ".ckpt", ".pth"):
                        if not any(m.get("filename") == item.name for m in installed):
                            installed.append({
                                "id": f"custom_{item.stem}",
                                "name": item.stem,
                                "type": subdir.rstrip("s"),
                                "model_type": "sd15",
                                "size_gb": round(item.stat().st_size / (1024**3), 2),
                                "category": "Custom",
                                "description": f"Custom model: {item.name}",
                                "installed": True,
                                "path": str(item),
                            })
        return installed

    def get_model_path(self, model_id: str) -> Optional[str]:
        """Get the local path for an installed model."""
        info = MODEL_REGISTRY.get(model_id)
        if not info:
            return None

        model_dir = self.get_model_dir(info["type"])

        if info["type"] == "checkpoint":
            repo_name = info["repo_id"].replace("/", "_")
            candidate = model_dir / repo_name
            if candidate.exists():
                return str(candidate)
            # Also try the repo_id directly (huggingface_hub cache)
            return info["repo_id"]

        if "filename" in info:
            return str(model_dir / info["filename"])

        return None

    async def download_model(
        self,
        model_id: str,
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ) -> str:
        """
        Download a model from HuggingFace.

        Args:
            model_id: Registry key
            progress_callback: Called with (progress_pct, status_message)

        Returns:
            Local path to downloaded model
        """
        import asyncio

        info = MODEL_REGISTRY.get(model_id)
        if not info:
            raise ValueError(f"Unknown model: {model_id}")

        model_dir = self.get_model_dir(info["type"])

        if progress_callback:
            progress_callback(0.0, f"Starting download: {info['name']}")

        if info["type"] == "checkpoint":
            path = await asyncio.to_thread(
                self._download_hf_model, info, model_dir, progress_callback
            )
        elif "url" in info:
            path = await asyncio.to_thread(
                self._download_url, info, model_dir, progress_callback
            )
        else:
            path = await asyncio.to_thread(
                self._download_hf_file, info, model_dir, progress_callback
            )

        if progress_callback:
            progress_callback(100.0, f"Download complete: {info['name']}")

        logger.info(f"Model downloaded: {info['name']} -> {path}")
        return str(path)

    def _download_hf_model(
        self, info: dict, model_dir: Path, callback: Optional[Callable]
    ) -> Path:
        """Download a full HuggingFace model repo."""
        from huggingface_hub import snapshot_download

        repo_name = info["repo_id"].replace("/", "_")
        dest = model_dir / repo_name

        if callback:
            callback(10.0, f"Downloading {info['name']} from HuggingFace...")

        snapshot_download(
            repo_id=info["repo_id"],
            local_dir=str(dest),
            ignore_patterns=["*.bin", "*.msgpack", "*.h5", "*.ot"],  # Only safetensors
        )

        return dest

    def _download_url(
        self, info: dict, model_dir: Path, callback: Optional[Callable]
    ) -> Path:
        """Download from a direct URL."""
        import urllib.request

        filename = info.get("filename", info["url"].split("/")[-1])
        dest = model_dir / filename

        if dest.exists():
            return dest

        if callback:
            callback(10.0, f"Downloading {filename}...")

        urllib.request.urlretrieve(info["url"], str(dest))
        return dest

    def _download_hf_file(
        self, info: dict, model_dir: Path, callback: Optional[Callable]
    ) -> Path:
        """Download a single file from HuggingFace."""
        from huggingface_hub import hf_hub_download

        filename = info.get("filename", "model.safetensors")

        if callback:
            callback(10.0, f"Downloading {filename}...")

        path = hf_hub_download(
            repo_id=info["repo_id"],
            filename=filename,
            local_dir=str(model_dir),
        )
        return Path(path)

    def delete_model(self, model_id: str) -> bool:
        """Delete a downloaded model."""
        import shutil

        path = self.get_model_path(model_id)
        if not path or not os.path.exists(path):
            return False

        if os.path.isdir(path):
            shutil.rmtree(path)
        else:
            os.remove(path)

        logger.info(f"Deleted model: {model_id} at {path}")
        return True

    @staticmethod
    def get_registry() -> list[dict]:
        """Return the full model registry."""
        return [
            {"id": k, **v}
            for k, v in MODEL_REGISTRY.items()
        ]
