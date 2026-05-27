"""
Anti Gravity AI Image Studio - Application Configuration
=========================================================
Pydantic BaseSettings with environment variable support, auto VRAM detection,
model/output path management, and generation parameter defaults.
"""

from __future__ import annotations

import os
from enum import Enum
from pathlib import Path
from typing import List, Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings


# ---------------------------------------------------------------------------
# Project root is two levels above this file: backend/app/config.py
# ---------------------------------------------------------------------------
_FILE_DIR = Path(__file__).resolve().parent            # backend/app/
_BACKEND_DIR = _FILE_DIR.parent                        # backend/
_PROJECT_ROOT = _BACKEND_DIR.parent                    # Ai_image_generator/


class VRAMMode(str, Enum):
    """GPU VRAM optimisation level."""
    AUTO = "auto"
    LOW = "low"        # <=4 GB  – maximum memory savings
    MEDIUM = "medium"  # 4‑8 GB  – balanced
    HIGH = "high"      # >8 GB   – minimal optimization


class Settings(BaseSettings):
    """Global application settings.

    Values are read from environment variables (upper-case, prefixed with
    ``AG_``) or ``.env`` file, falling back to the defaults below.
    """

    # ------------------------------------------------------------------
    # Paths
    # ------------------------------------------------------------------
    project_root: Path = Field(default=_PROJECT_ROOT)
    ai_models_dir: Path = Field(default=_PROJECT_ROOT / "ai_models")
    checkpoints_dir: Path = Field(default=_PROJECT_ROOT / "ai_models" / "checkpoints")
    loras_dir: Path = Field(default=_PROJECT_ROOT / "ai_models" / "loras")
    vaes_dir: Path = Field(default=_PROJECT_ROOT / "ai_models" / "vaes")
    embeddings_dir: Path = Field(default=_PROJECT_ROOT / "ai_models" / "embeddings")
    controlnet_dir: Path = Field(default=_PROJECT_ROOT / "ai_models" / "controlnet")
    enhancement_dir: Path = Field(default=_PROJECT_ROOT / "ai_models" / "enhancement")

    outputs_dir: Path = Field(default=_PROJECT_ROOT / "outputs")
    txt2img_dir: Path = Field(default=_PROJECT_ROOT / "outputs" / "txt2img")
    img2img_dir: Path = Field(default=_PROJECT_ROOT / "outputs" / "img2img")
    enhanced_dir: Path = Field(default=_PROJECT_ROOT / "outputs" / "enhanced")
    workflows_dir: Path = Field(default=_PROJECT_ROOT / "outputs" / "workflows")
    thumbnails_dir: Path = Field(default=_PROJECT_ROOT / "outputs" / "thumbnails")

    # ------------------------------------------------------------------
    # Generation defaults
    # ------------------------------------------------------------------
    default_steps: int = Field(default=20, ge=1, le=150)
    default_cfg_scale: float = Field(default=7.0, ge=1.0, le=30.0)
    default_width: int = Field(default=768, ge=64, le=2048)
    default_height: int = Field(default=768, ge=64, le=2048)
    default_sampler: str = Field(default="euler_a")
    default_scheduler: str = Field(default="EulerAncestralDiscreteScheduler")
    default_batch_size: int = Field(default=1, ge=1, le=4)
    max_batch_size: int = Field(default=4)

    # ------------------------------------------------------------------
    # VRAM / CUDA
    # ------------------------------------------------------------------
    vram_mode: VRAMMode = Field(default=VRAMMode.AUTO)
    cuda_device: str = Field(default="cuda:0")
    enable_xformers: bool = Field(default=True)
    enable_model_cpu_offload: bool = Field(default=True)
    enable_attention_slicing: bool = Field(default=True)
    enable_vae_tiling: bool = Field(default=True)
    enable_vae_slicing: bool = Field(default=True)
    torch_dtype: str = Field(default="float16")

    # ------------------------------------------------------------------
    # Server
    # ------------------------------------------------------------------
    host: str = Field(default="0.0.0.0")
    port: int = Field(default=8000)
    cors_origins: List[str] = Field(
        default=["http://localhost:3000", "http://127.0.0.1:3000"]
    )
    debug: bool = Field(default=False)

    # ------------------------------------------------------------------
    # Misc
    # ------------------------------------------------------------------
    max_upload_size_mb: int = Field(default=50)
    gallery_page_size: int = Field(default=24)
    thumbnail_size: int = Field(default=256)

    model_config = {
        "env_prefix": "AG_",
        "env_file": str(_BACKEND_DIR / ".env"),
        "env_file_encoding": "utf-8",
        "case_sensitive": False,
    }

    # ------------------------------------------------------------------
    # Validators
    # ------------------------------------------------------------------
    @field_validator("default_width", "default_height", mode="before")
    @classmethod
    def _round_to_8(cls, v: int) -> int:
        """Dimensions must be divisible by 8 for the latent space."""
        v = int(v)
        return (v // 8) * 8

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def ensure_directories(self) -> None:
        """Create all required directories if they don't exist."""
        dirs = [
            self.ai_models_dir,
            self.checkpoints_dir,
            self.loras_dir,
            self.vaes_dir,
            self.embeddings_dir,
            self.controlnet_dir,
            self.enhancement_dir,
            self.outputs_dir,
            self.txt2img_dir,
            self.img2img_dir,
            self.enhanced_dir,
            self.workflows_dir,
            self.thumbnails_dir,
        ]
        for d in dirs:
            d.mkdir(parents=True, exist_ok=True)

    def resolve_vram_mode(self) -> VRAMMode:
        """Return the effective VRAM mode, auto-detecting if necessary."""
        if self.vram_mode != VRAMMode.AUTO:
            return self.vram_mode

        try:
            import torch as _torch

            if not _torch.cuda.is_available():
                return VRAMMode.LOW

            total_vram_gb = _torch.cuda.get_device_properties(0).total_mem / (1024 ** 3)
            if total_vram_gb <= 4.5:
                return VRAMMode.LOW
            elif total_vram_gb <= 8.5:
                return VRAMMode.MEDIUM
            else:
                return VRAMMode.HIGH
        except Exception:
            return VRAMMode.LOW

    @property
    def torch_dtype_resolved(self):
        """Return the actual ``torch.dtype`` object."""
        import torch as _torch

        _map = {
            "float16": _torch.float16,
            "float32": _torch.float32,
            "bfloat16": _torch.bfloat16,
        }
        return _map.get(self.torch_dtype, _torch.float16)


# ---------------------------------------------------------------------------
# Singleton accessor
# ---------------------------------------------------------------------------
_settings: Optional[Settings] = None


def get_settings() -> Settings:
    """Return the global ``Settings`` singleton (created on first call)."""
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings
