"""
Anti Gravity AI Engine - Text-to-Image Generation
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Optional, Callable, Any

logger = logging.getLogger("anti_gravity.txt2img")


@dataclass
class GenerationParams:
    """Parameters for text-to-image generation."""
    prompt: str
    negative_prompt: str = ""
    width: int = 768
    height: int = 768
    steps: int = 20
    cfg_scale: float = 7.0
    seed: int = -1
    sampler: str = "euler"
    scheduler: str = "euler"
    batch_size: int = 1
    model_path: Optional[str] = None
    style: str = "none"
    enhance_prompt: bool = False
    clip_skip: int = 1


class TextToImageGenerator:
    """Handles text-to-image generation using diffusers pipelines."""

    def __init__(self):
        from app.engine.pipeline_manager import PipelineManager
        self.pipeline_manager = PipelineManager()

    def generate(
        self,
        params: GenerationParams,
        progress_callback: Optional[Callable[[int, int, Optional[Any]], None]] = None,
    ) -> list[dict]:
        """
        Generate images from text prompt.

        Args:
            params: Generation parameters
            progress_callback: Called with (step, total_steps, latent_preview)

        Returns:
            List of dicts with 'image' (PIL.Image) and 'seed' (int)
        """
        import torch
        from app.engine.prompt_engine import PromptEngine

        if not self.pipeline_manager.is_loaded:
            raise RuntimeError("No model loaded. Please load a model first.")

        pipe = self.pipeline_manager.pipeline

        # Enhance prompt if requested
        prompt = params.prompt
        negative = params.negative_prompt
        if params.enhance_prompt:
            prompt = PromptEngine.enhance_prompt(prompt, params.style)
        if not negative:
            negative = PromptEngine.get_negative_prompt(params.style)

        # Switch scheduler if different
        if params.scheduler != self.pipeline_manager.current_scheduler_name:
            self.pipeline_manager.switch_scheduler(params.scheduler)

        # Seed handling
        seed = params.seed if params.seed >= 0 else torch.randint(0, 2**32 - 1, (1,)).item()
        generator = torch.Generator(device="cpu").manual_seed(seed)

        # Progress callback wrapper
        def step_callback(pipe_obj, step_idx, timestep, callback_kwargs):
            if progress_callback:
                try:
                    latents = callback_kwargs.get("latents")
                    progress_callback(step_idx + 1, params.steps, latents)
                except Exception:
                    progress_callback(step_idx + 1, params.steps, None)
            return callback_kwargs

        logger.info(
            f"Generating: prompt='{prompt[:80]}...', "
            f"size={params.width}x{params.height}, steps={params.steps}, "
            f"cfg={params.cfg_scale}, seed={seed}"
        )

        start_time = time.time()

        try:
            # Determine model-specific args
            kwargs: dict[str, Any] = {
                "prompt": prompt,
                "negative_prompt": negative,
                "width": params.width,
                "height": params.height,
                "num_inference_steps": params.steps,
                "guidance_scale": params.cfg_scale,
                "generator": generator,
                "num_images_per_prompt": params.batch_size,
                "callback_on_step_end": step_callback,
            }

            # SDXL Lightning / Turbo need fewer steps and low CFG
            model_type = self.pipeline_manager.current_model_type
            model_path = (self.pipeline_manager.current_model_path or "").lower()

            if "lightning" in model_path or "turbo" in model_path:
                if params.steps > 8:
                    kwargs["num_inference_steps"] = min(params.steps, 8)
                if params.cfg_scale > 2.0:
                    kwargs["guidance_scale"] = min(params.cfg_scale, 2.0)

            # FLUX doesn't use negative prompts the same way
            if model_type == "flux":
                kwargs.pop("negative_prompt", None)
                kwargs["guidance_scale"] = 0.0  # FLUX schnell

            result = pipe(**kwargs)
            elapsed = time.time() - start_time

            images = result.images
            results = []
            for i, img in enumerate(images):
                img_seed = seed + i if params.batch_size > 1 else seed
                results.append({
                    "image": img,
                    "seed": img_seed,
                    "prompt": prompt,
                    "negative_prompt": negative,
                    "width": params.width,
                    "height": params.height,
                    "steps": kwargs["num_inference_steps"],
                    "cfg_scale": kwargs["guidance_scale"],
                    "sampler": params.scheduler,
                    "model": self.pipeline_manager.current_model_path,
                    "generation_time": round(elapsed, 2),
                })

            logger.info(f"Generation complete: {len(images)} images in {elapsed:.1f}s")
            return results

        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                logger.error("CUDA Out of Memory! Clearing VRAM...")
                from app.engine.vram_manager import VRAMManager
                VRAMManager().clear_vram()
                raise RuntimeError(
                    "Out of GPU memory. Try: reduce resolution, use fewer steps, "
                    "or switch to a smaller model (SD 1.5)."
                ) from e
            raise
