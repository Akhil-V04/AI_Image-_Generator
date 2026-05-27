"""
Anti Gravity AI Engine - Pipeline Manager
Central lifecycle manager for loading/unloading diffusion pipelines.
"""

import gc
import os
import logging
from typing import Optional, Any
from pathlib import Path

logger = logging.getLogger("anti_gravity.pipeline")


# Scheduler name -> class mapping
SCHEDULER_MAP = {
    "euler": "EulerDiscreteScheduler",
    "euler_a": "EulerAncestralDiscreteScheduler",
    "dpm++_2m_karras": "DPMSolverMultistepScheduler",
    "dpm++_sde_karras": "DPMSolverSDEScheduler",
    "ddim": "DDIMScheduler",
    "lms": "LMSDiscreteScheduler",
    "pndm": "PNDMScheduler",
    "unipc": "UniPCMultistepScheduler",
}


def _get_scheduler_class(name: str):
    """Dynamically import and return a scheduler class."""
    import diffusers
    class_name = SCHEDULER_MAP.get(name, "EulerDiscreteScheduler")
    return getattr(diffusers, class_name)


def _detect_model_type(model_path: str) -> str:
    """Detect whether a model is SD 1.5, SDXL, or FLUX."""
    model_path = str(model_path)
    lower = model_path.lower()

    if "flux" in lower:
        return "flux"
    if any(k in lower for k in ["sdxl", "xl", "juggernaut", "dreamshaper-xl"]):
        return "sdxl"
    # Check for model_index.json if it's a directory
    index_path = os.path.join(model_path, "model_index.json")
    if os.path.exists(index_path):
        import json
        with open(index_path, "r") as f:
            config = json.load(f)
        pipeline_class = config.get("_class_name", "")
        if "XL" in pipeline_class:
            return "sdxl"
        if "Flux" in pipeline_class:
            return "flux"
    return "sd15"


class PipelineManager:
    """
    Singleton manager for diffusion pipeline lifecycle.
    Handles loading, unloading, model switching, and optimization.
    """

    _instance: Optional["PipelineManager"] = None

    def __new__(cls) -> "PipelineManager":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._initialized = True
        self.pipeline: Any = None
        self.current_model_path: Optional[str] = None
        self.current_model_type: Optional[str] = None
        self.current_scheduler_name: str = "euler"
        self.loaded_loras: list[str] = []
        self._device = "cuda"
        logger.info("PipelineManager initialized")

    @property
    def is_loaded(self) -> bool:
        return self.pipeline is not None

    def get_current_model_info(self) -> dict:
        """Return info about the currently loaded model."""
        return {
            "loaded": self.is_loaded,
            "model_path": self.current_model_path,
            "model_type": self.current_model_type,
            "scheduler": self.current_scheduler_name,
            "loras": self.loaded_loras.copy(),
        }

    def load_pipeline(
        self,
        model_path: str,
        pipeline_type: Optional[str] = None,
        scheduler: str = "euler",
        vram_mode: str = "low",
    ) -> Any:
        """
        Load a diffusion pipeline from a model path or HuggingFace repo ID.

        Args:
            model_path: Local path or HF repo id
            pipeline_type: 'sd15', 'sdxl', 'flux', or None for auto-detect
            scheduler: Scheduler name
            vram_mode: 'low', 'medium', or 'high'
        """
        import torch
        from app.engine.vram_manager import VRAMManager

        # Unload existing pipeline first
        if self.is_loaded:
            self.unload_pipeline()

        model_type = pipeline_type or _detect_model_type(model_path)
        logger.info(f"Loading pipeline: {model_path} (type={model_type}, vram_mode={vram_mode})")

        try:
            if model_type == "flux":
                pipe = self._load_flux(model_path)
            elif model_type == "sdxl":
                pipe = self._load_sdxl(model_path)
            else:
                pipe = self._load_sd15(model_path)

            # Set scheduler
            self._set_scheduler(pipe, scheduler)

            # Apply VRAM optimizations
            vram_mgr = VRAMManager()
            vram_mgr.optimize_pipeline(pipe, vram_mode)

            self.pipeline = pipe
            self.current_model_path = model_path
            self.current_model_type = model_type
            self.current_scheduler_name = scheduler
            self.loaded_loras = []

            logger.info(f"Pipeline loaded successfully: {model_path}")
            return pipe

        except Exception as e:
            logger.error(f"Failed to load pipeline: {e}")
            self.unload_pipeline()
            raise

    def _load_sd15(self, model_path: str):
        """Load a Stable Diffusion 1.5 pipeline."""
        import torch
        from diffusers import StableDiffusionPipeline

        # Check if it's a single safetensors file
        if model_path.endswith((".safetensors", ".ckpt")):
            pipe = StableDiffusionPipeline.from_single_file(
                model_path,
                torch_dtype=torch.float16,
                use_safetensors=model_path.endswith(".safetensors"),
            )
        else:
            pipe = StableDiffusionPipeline.from_pretrained(
                model_path,
                torch_dtype=torch.float16,
                use_safetensors=True,
                safety_checker=None,
                requires_safety_checker=False,
            )
        return pipe

    def _load_sdxl(self, model_path: str):
        """Load a Stable Diffusion XL pipeline."""
        import torch
        from diffusers import StableDiffusionXLPipeline

        if model_path.endswith((".safetensors", ".ckpt")):
            pipe = StableDiffusionXLPipeline.from_single_file(
                model_path,
                torch_dtype=torch.float16,
                use_safetensors=model_path.endswith(".safetensors"),
            )
        else:
            pipe = StableDiffusionXLPipeline.from_pretrained(
                model_path,
                torch_dtype=torch.float16,
                use_safetensors=True,
                variant="fp16",
            )
        return pipe

    def _load_flux(self, model_path: str):
        """Load a FLUX pipeline with quantization for low VRAM."""
        import torch
        from diffusers import FluxPipeline

        logger.warning("FLUX models require significant VRAM. Using aggressive optimization.")
        pipe = FluxPipeline.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
        )
        return pipe

    def _set_scheduler(self, pipe: Any, scheduler_name: str) -> None:
        """Set the scheduler on a pipeline."""
        try:
            sched_cls = _get_scheduler_class(scheduler_name)
            config = pipe.scheduler.config
            # Handle karras sigma for DPM++ schedulers
            kwargs = {}
            if "karras" in scheduler_name:
                kwargs["use_karras_sigmas"] = True
            pipe.scheduler = sched_cls.from_config(config, **kwargs)
            self.current_scheduler_name = scheduler_name
            logger.info(f"Scheduler set to: {scheduler_name}")
        except Exception as e:
            logger.warning(f"Failed to set scheduler {scheduler_name}: {e}, keeping default")

    def switch_scheduler(self, scheduler_name: str) -> None:
        """Switch scheduler on the current pipeline."""
        if not self.is_loaded:
            raise RuntimeError("No pipeline loaded")
        self._set_scheduler(self.pipeline, scheduler_name)

    def load_lora(self, lora_path: str, weight: float = 1.0) -> None:
        """Load a LoRA weight onto the current pipeline."""
        if not self.is_loaded:
            raise RuntimeError("No pipeline loaded")

        try:
            lora_name = Path(lora_path).stem
            self.pipeline.load_lora_weights(lora_path, adapter_name=lora_name)
            self.pipeline.set_adapters([lora_name], adapter_weights=[weight])
            self.loaded_loras.append(lora_name)
            logger.info(f"LoRA loaded: {lora_name} (weight={weight})")
        except Exception as e:
            logger.error(f"Failed to load LoRA: {e}")
            raise

    def unload_lora(self, lora_name: Optional[str] = None) -> None:
        """Unload LoRA weights."""
        if not self.is_loaded:
            return

        try:
            if lora_name:
                self.pipeline.delete_adapters([lora_name])
                if lora_name in self.loaded_loras:
                    self.loaded_loras.remove(lora_name)
            else:
                self.pipeline.unload_lora_weights()
                self.loaded_loras.clear()
            logger.info(f"LoRA unloaded: {lora_name or 'all'}")
        except Exception as e:
            logger.warning(f"Error unloading LoRA: {e}")

    def unload_pipeline(self) -> None:
        """Unload the current pipeline and free VRAM."""
        if self.pipeline is not None:
            logger.info(f"Unloading pipeline: {self.current_model_path}")
            del self.pipeline
            self.pipeline = None
            self.current_model_path = None
            self.current_model_type = None
            self.loaded_loras.clear()

        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
        except Exception:
            pass

        logger.info("Pipeline unloaded, VRAM cleared")

    def switch_model(self, new_model_path: str, **kwargs) -> Any:
        """Switch to a different model (unloads current, loads new)."""
        logger.info(f"Switching model to: {new_model_path}")
        self.unload_pipeline()
        return self.load_pipeline(new_model_path, **kwargs)

    def get_pipeline_for_img2img(self):
        """Get or create an img2img pipeline from the current model."""
        if not self.is_loaded:
            raise RuntimeError("No pipeline loaded")

        import torch
        from app.engine.vram_manager import VRAMManager

        if self.current_model_type == "sdxl":
            from diffusers import StableDiffusionXLImg2ImgPipeline
            pipe = StableDiffusionXLImg2ImgPipeline(
                vae=self.pipeline.vae,
                text_encoder=self.pipeline.text_encoder,
                text_encoder_2=self.pipeline.text_encoder_2,
                tokenizer=self.pipeline.tokenizer,
                tokenizer_2=self.pipeline.tokenizer_2,
                unet=self.pipeline.unet,
                scheduler=self.pipeline.scheduler,
            )
        else:
            from diffusers import StableDiffusionImg2ImgPipeline
            pipe = StableDiffusionImg2ImgPipeline(
                vae=self.pipeline.vae,
                text_encoder=self.pipeline.text_encoder,
                tokenizer=self.pipeline.tokenizer,
                unet=self.pipeline.unet,
                scheduler=self.pipeline.scheduler,
                safety_checker=None,
                feature_extractor=None,
                requires_safety_checker=False,
            )

        vram_mgr = VRAMManager()
        vram_mgr.optimize_pipeline(pipe, "low")
        return pipe
