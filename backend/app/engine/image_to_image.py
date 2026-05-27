"""
Anti Gravity AI Engine - Image-to-Image Generation
"""

import logging
import time
from dataclasses import dataclass
from typing import Optional, Callable, Any

from PIL import Image

logger = logging.getLogger("anti_gravity.img2img")


@dataclass
class Img2ImgParams:
    """Parameters for image-to-image transformation."""
    prompt: str
    negative_prompt: str = ""
    strength: float = 0.75
    steps: int = 20
    cfg_scale: float = 7.0
    seed: int = -1
    scheduler: str = "euler"
    style: str = "none"
    enhance_prompt: bool = False


class ImageToImageGenerator:
    """Handles image-to-image generation using diffusers pipelines."""

    def __init__(self):
        from app.engine.pipeline_manager import PipelineManager
        self.pipeline_manager = PipelineManager()

    def _preprocess_image(self, image: Image.Image, max_dim: int = 1024) -> Image.Image:
        """Resize image to be compatible with the model while maintaining aspect ratio."""
        w, h = image.size

        # Ensure dimensions are multiples of 8
        if w > max_dim or h > max_dim:
            ratio = min(max_dim / w, max_dim / h)
            w = int(w * ratio)
            h = int(h * ratio)

        w = (w // 8) * 8
        h = (h // 8) * 8

        if (w, h) != image.size:
            image = image.resize((w, h), Image.Resampling.LANCZOS)

        return image.convert("RGB")

    def transform(
        self,
        image: Image.Image,
        params: Img2ImgParams,
        progress_callback: Optional[Callable[[int, int, Optional[Any]], None]] = None,
    ) -> list[dict]:
        """
        Transform an image based on text prompt.

        Args:
            image: Input PIL Image
            params: Transformation parameters
            progress_callback: Called with (step, total_steps, latent_preview)

        Returns:
            List of dicts with 'image' (PIL.Image) and metadata
        """
        import torch
        from app.engine.prompt_engine import PromptEngine

        if not self.pipeline_manager.is_loaded:
            raise RuntimeError("No model loaded. Please load a model first.")

        # Get img2img pipeline
        pipe = self.pipeline_manager.get_pipeline_for_img2img()

        # Preprocess input image
        model_type = self.pipeline_manager.current_model_type
        max_dim = 1024 if model_type == "sdxl" else 768
        image = self._preprocess_image(image, max_dim)

        # Enhance prompt if requested
        prompt = params.prompt
        negative = params.negative_prompt
        if params.enhance_prompt:
            prompt = PromptEngine.enhance_prompt(prompt, params.style)
        if not negative:
            negative = PromptEngine.get_negative_prompt(params.style)

        # Seed handling
        seed = params.seed if params.seed >= 0 else torch.randint(0, 2**32 - 1, (1,)).item()
        generator = torch.Generator(device="cpu").manual_seed(seed)

        # Progress callback wrapper
        def step_callback(pipe_obj, step_idx, timestep, callback_kwargs):
            total = int(params.steps * params.strength)
            if progress_callback:
                try:
                    progress_callback(step_idx + 1, total, None)
                except Exception:
                    pass
            return callback_kwargs

        logger.info(
            f"Img2Img: prompt='{prompt[:60]}...', "
            f"strength={params.strength}, steps={params.steps}, seed={seed}"
        )

        start_time = time.time()

        try:
            kwargs: dict[str, Any] = {
                "prompt": prompt,
                "negative_prompt": negative,
                "image": image,
                "strength": params.strength,
                "num_inference_steps": params.steps,
                "guidance_scale": params.cfg_scale,
                "generator": generator,
                "callback_on_step_end": step_callback,
            }

            if model_type == "flux":
                kwargs.pop("negative_prompt", None)
                kwargs["guidance_scale"] = 0.0

            result = pipe(**kwargs)
            elapsed = time.time() - start_time

            results = []
            for i, img in enumerate(result.images):
                results.append({
                    "image": img,
                    "seed": seed,
                    "prompt": prompt,
                    "negative_prompt": negative,
                    "strength": params.strength,
                    "steps": params.steps,
                    "cfg_scale": params.cfg_scale,
                    "sampler": params.scheduler,
                    "model": self.pipeline_manager.current_model_path,
                    "generation_time": round(elapsed, 2),
                    "width": img.width,
                    "height": img.height,
                })

            logger.info(f"Img2Img complete in {elapsed:.1f}s")
            return results

        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                logger.error("CUDA OOM during img2img!")
                from app.engine.vram_manager import VRAMManager
                VRAMManager().clear_vram()
                raise RuntimeError(
                    "Out of GPU memory. Try: reduce image size, lower strength, "
                    "or switch to SD 1.5 model."
                ) from e
            raise
        finally:
            # Clean up img2img pipeline (it shares components with txt2img)
            del pipe
            import gc
            gc.collect()
