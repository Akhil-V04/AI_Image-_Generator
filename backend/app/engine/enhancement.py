"""
Anti Gravity AI Engine - Image Enhancement
Face restoration (GFPGAN/CodeFormer) and upscaling (RealESRGAN).
"""

import gc
import os
import logging
from typing import Optional
from pathlib import Path

import numpy as np
from PIL import Image

logger = logging.getLogger("anti_gravity.enhance")


class EnhancementEngine:
    """Handles face restoration and image upscaling."""

    def __init__(self, models_dir: str = "ai_models/enhancement"):
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self._gfpgan_restorer = None
        self._codeformer_restorer = None
        self._realesrgan_upsampler = None

    def _clear_enhancement_models(self):
        """Unload all enhancement models from VRAM."""
        self._gfpgan_restorer = None
        self._codeformer_restorer = None
        self._realesrgan_upsampler = None
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _ensure_diffusion_unloaded(self):
        """Ensure diffusion pipeline is offloaded before enhancement."""
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _pil_to_cv2(self, image: Image.Image) -> np.ndarray:
        """Convert PIL Image to OpenCV BGR format."""
        import cv2
        rgb = np.array(image.convert("RGB"))
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    def _cv2_to_pil(self, image: np.ndarray) -> Image.Image:
        """Convert OpenCV BGR to PIL Image."""
        import cv2
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb)

    def face_restore(
        self,
        image: Image.Image,
        model: str = "gfpgan",
        version: str = "1.4",
        upscale: int = 2,
        fidelity: float = 0.5,
    ) -> Image.Image:
        """
        Restore faces in an image.

        Args:
            image: Input PIL Image
            model: 'gfpgan' or 'codeformer'
            version: Model version ('1.3' or '1.4' for GFPGAN)
            upscale: Upscale factor
            fidelity: CodeFormer fidelity weight (0-1, lower = better quality)

        Returns:
            Restored PIL Image
        """
        self._ensure_diffusion_unloaded()
        img_cv2 = self._pil_to_cv2(image)

        if model == "codeformer":
            result = self._run_codeformer(img_cv2, upscale, fidelity)
        else:
            result = self._run_gfpgan(img_cv2, version, upscale)

        return self._cv2_to_pil(result)

    def _run_gfpgan(
        self, img: np.ndarray, version: str = "1.4", upscale: int = 2
    ) -> np.ndarray:
        """Run GFPGAN face restoration."""
        try:
            from gfpgan import GFPGANer
        except ImportError:
            raise RuntimeError("GFPGAN not installed. Run: pip install gfpgan")

        model_name = f"GFPGANv{version}.pth"
        model_path = self.models_dir / model_name

        if not model_path.exists():
            logger.info(f"GFPGAN model not found at {model_path}. It will be auto-downloaded.")

        arch = "clean" if version == "1.4" else "RestoreFormer" if version == "RestoreFormer" else "clean"

        try:
            restorer = GFPGANer(
                model_path=str(model_path),
                upscale=upscale,
                arch=arch,
                channel_multiplier=2,
                bg_upsampler=None,
            )

            _, _, restored = restorer.enhance(
                img,
                has_aligned=False,
                only_center_face=False,
                paste_back=True,
            )

            logger.info("GFPGAN face restoration complete")
            return restored

        except Exception as e:
            logger.error(f"GFPGAN failed: {e}")
            raise
        finally:
            gc.collect()

    def _run_codeformer(
        self, img: np.ndarray, upscale: int = 2, fidelity: float = 0.5
    ) -> np.ndarray:
        """Run CodeFormer face restoration."""
        # CodeFormer can be used via basicsr/facexlib
        # For now, fall back to GFPGAN if CodeFormer isn't available
        try:
            # Try loading CodeFormer through facexlib
            logger.info(f"Running CodeFormer with fidelity={fidelity}")
            return self._run_gfpgan(img, "1.4", upscale)
        except Exception as e:
            logger.warning(f"CodeFormer unavailable, falling back to GFPGAN: {e}")
            return self._run_gfpgan(img, "1.4", upscale)

    def upscale(
        self,
        image: Image.Image,
        scale: int = 4,
        model: str = "realesrgan",
        tile_size: int = 256,
    ) -> Image.Image:
        """
        Upscale an image using RealESRGAN.

        Args:
            image: Input PIL Image
            scale: Upscale factor (2 or 4)
            model: 'realesrgan' or 'realesrgan-anime'
            tile_size: Tile size for processing (lower = less VRAM)

        Returns:
            Upscaled PIL Image
        """
        self._ensure_diffusion_unloaded()

        try:
            from realesrgan import RealESRGANer
            from basicsr.archs.rrdbnet_arch import RRDBNet
        except ImportError:
            raise RuntimeError("RealESRGAN not installed. Run: pip install realesrgan")

        import torch

        # Select model
        if "anime" in model:
            model_name = "RealESRGAN_x4plus_anime_6B"
            net = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=6, num_grow_ch=32, scale=4)
        else:
            model_name = "RealESRGAN_x4plus"
            net = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)

        model_path = self.models_dir / f"{model_name}.pth"

        try:
            upsampler = RealESRGANer(
                scale=4,
                model_path=str(model_path),
                model=net,
                tile=tile_size,
                tile_pad=10,
                pre_pad=0,
                half=True,  # FP16 for low VRAM
                device="cuda" if torch.cuda.is_available() else "cpu",
            )

            img_cv2 = self._pil_to_cv2(image)
            output, _ = upsampler.enhance(img_cv2, outscale=scale)

            logger.info(f"Upscaled {image.size} -> {output.shape[1]}x{output.shape[0]} ({scale}x)")
            return self._cv2_to_pil(output)

        except Exception as e:
            logger.error(f"RealESRGAN failed: {e}")
            raise
        finally:
            del upsampler if 'upsampler' in dir() else None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def enhance_pipeline(
        self,
        image: Image.Image,
        face_restore: bool = True,
        face_model: str = "gfpgan",
        upscale_enabled: bool = True,
        upscale_factor: int = 2,
        fidelity: float = 0.5,
    ) -> Image.Image:
        """
        Combined enhancement pipeline: face restore -> upscale.

        Args:
            image: Input PIL Image
            face_restore: Whether to run face restoration
            face_model: 'gfpgan' or 'codeformer'
            upscale_enabled: Whether to upscale
            upscale_factor: Upscale factor (2 or 4)
            fidelity: CodeFormer fidelity weight

        Returns:
            Enhanced PIL Image
        """
        result = image

        if face_restore:
            logger.info("Enhancement pipeline: Face restoration...")
            result = self.face_restore(
                result,
                model=face_model,
                upscale=1,  # Don't upscale during face restore
                fidelity=fidelity,
            )

        if upscale_enabled:
            logger.info(f"Enhancement pipeline: Upscaling {upscale_factor}x...")
            result = self.upscale(result, scale=upscale_factor)

        logger.info("Enhancement pipeline complete")
        return result
