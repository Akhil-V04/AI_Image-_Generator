"""
Anti Gravity API - Image Generation Routes
"""

import asyncio
import uuid
import logging
from typing import Optional

from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from pydantic import BaseModel, Field

logger = logging.getLogger("anti_gravity.routes.gen")
router = APIRouter(prefix="/api/generate", tags=["Generation"])


class TextToImageRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=5000)
    negative_prompt: str = Field(default="", max_length=5000)
    width: int = Field(default=768, ge=256, le=2048)
    height: int = Field(default=768, ge=256, le=2048)
    steps: int = Field(default=20, ge=1, le=150)
    cfg_scale: float = Field(default=7.0, ge=1.0, le=30.0)
    seed: int = Field(default=-1)
    sampler: str = Field(default="euler")
    scheduler: str = Field(default="euler")
    batch_size: int = Field(default=1, ge=1, le=4)
    style: str = Field(default="none")
    enhance_prompt: bool = Field(default=False)


class GenerationResponse(BaseModel):
    task_id: str
    status: str = "queued"
    message: str = "Generation task submitted"


@router.post("/text-to-image", response_model=GenerationResponse)
async def text_to_image(request: TextToImageRequest):
    """Submit a text-to-image generation task."""
    from app.engine.task_queue import TaskQueue
    from app.engine.text_to_image import TextToImageGenerator, GenerationParams
    from app.engine.pipeline_manager import PipelineManager
    from app.utils.image_utils import save_image, image_to_base64
    from app.routes.websocket import broadcast_progress, broadcast_complete, broadcast_error

    pm = PipelineManager()
    if not pm.is_loaded:
        raise HTTPException(status_code=400, detail="No model loaded. Please load a model first.")

    async def run_generation(**kwargs):
        task_id = kwargs.get("task").id
        generator = TextToImageGenerator()
        params = GenerationParams(
            prompt=request.prompt,
            negative_prompt=request.negative_prompt,
            width=request.width,
            height=request.height,
            steps=request.steps,
            cfg_scale=request.cfg_scale,
            seed=request.seed,
            sampler=request.sampler,
            scheduler=request.scheduler,
            batch_size=request.batch_size,
            style=request.style,
            enhance_prompt=request.enhance_prompt,
        )

        loop = asyncio.get_event_loop()

        def progress_cb(step, total, latents):
            preview_b64 = None
            asyncio.run_coroutine_threadsafe(
                broadcast_progress(task_id, step, total, preview_b64), loop
            )

        try:
            results = await loop.run_in_executor(
                None, lambda: generator.generate(params, progress_callback=progress_cb)
            )

            saved_images = []
            for result in results:
                path = save_image(
                    result["image"],
                    "outputs/txt2img",
                    prefix="txt2img",
                    metadata={
                        "prompt": result["prompt"],
                        "negative_prompt": result["negative_prompt"],
                        "seed": result["seed"],
                        "steps": result["steps"],
                        "cfg_scale": result["cfg_scale"],
                        "sampler": result["sampler"],
                        "model": result["model"],
                        "width": result["width"],
                        "height": result["height"],
                        "generation_time": result["generation_time"],
                    }
                )
                saved_images.append({
                    "path": path,
                    "url": f"/outputs/txt2img/{path.split(chr(92))[-1].split('/')[-1]}",
                    "seed": result["seed"],
                    "width": result["width"],
                    "height": result["height"],
                    "generation_time": result["generation_time"],
                    "thumbnail": image_to_base64(result["image"].copy().resize((256, 256))),
                })

            await broadcast_complete(task_id, saved_images)
            return saved_images

        except Exception as e:
            await broadcast_error(task_id, str(e))
            raise

    queue = TaskQueue.get_instance()
    task_id = await queue.submit_task(run_generation, "text-to-image")

    return GenerationResponse(task_id=task_id)


@router.post("/image-to-image", response_model=GenerationResponse)
async def image_to_image(
    image: UploadFile = File(...),
    prompt: str = Form(...),
    negative_prompt: str = Form(default=""),
    strength: float = Form(default=0.75),
    steps: int = Form(default=20),
    cfg_scale: float = Form(default=7.0),
    seed: int = Form(default=-1),
    scheduler: str = Form(default="euler"),
    style: str = Form(default="none"),
    enhance_prompt: bool = Form(default=False),
):
    """Submit an image-to-image transformation task."""
    from app.engine.task_queue import TaskQueue
    from app.engine.image_to_image import ImageToImageGenerator, Img2ImgParams
    from app.engine.pipeline_manager import PipelineManager
    from app.utils.image_utils import load_image, save_image, image_to_base64
    from app.routes.websocket import broadcast_progress, broadcast_complete, broadcast_error

    pm = PipelineManager()
    if not pm.is_loaded:
        raise HTTPException(status_code=400, detail="No model loaded.")

    image_bytes = await image.read()

    async def run_img2img(**kwargs):
        task_id = kwargs.get("task").id
        generator = ImageToImageGenerator()
        input_image = load_image(image_bytes)
        params = Img2ImgParams(
            prompt=prompt,
            negative_prompt=negative_prompt,
            strength=strength,
            steps=steps,
            cfg_scale=cfg_scale,
            seed=seed,
            scheduler=scheduler,
            style=style,
            enhance_prompt=enhance_prompt,
        )

        loop = asyncio.get_event_loop()

        def progress_cb(step, total, latents):
            asyncio.run_coroutine_threadsafe(
                broadcast_progress(task_id, step, total, None), loop
            )

        try:
            results = await loop.run_in_executor(
                None, lambda: generator.transform(input_image, params, progress_callback=progress_cb)
            )

            saved_images = []
            for result in results:
                path = save_image(
                    result["image"],
                    "outputs/img2img",
                    prefix="img2img",
                    metadata={
                        "prompt": result["prompt"],
                        "seed": result["seed"],
                        "strength": result["strength"],
                        "steps": result["steps"],
                        "cfg_scale": result["cfg_scale"],
                    }
                )
                saved_images.append({
                    "path": path,
                    "url": f"/outputs/img2img/{path.split(chr(92))[-1].split('/')[-1]}",
                    "seed": result["seed"],
                    "generation_time": result["generation_time"],
                    "thumbnail": image_to_base64(result["image"].copy().resize((256, 256))),
                })

            await broadcast_complete(task_id, saved_images)
            return saved_images

        except Exception as e:
            await broadcast_error(task_id, str(e))
            raise

    queue = TaskQueue.get_instance()
    task_id = await queue.submit_task(run_img2img, "image-to-image")

    return GenerationResponse(task_id=task_id)


@router.get("/samplers")
async def list_samplers():
    """List available samplers."""
    return {
        "samplers": [
            {"id": "euler", "name": "Euler"},
            {"id": "euler_a", "name": "Euler Ancestral"},
            {"id": "dpm++_2m_karras", "name": "DPM++ 2M Karras"},
            {"id": "dpm++_sde_karras", "name": "DPM++ SDE Karras"},
            {"id": "ddim", "name": "DDIM"},
            {"id": "lms", "name": "LMS"},
            {"id": "pndm", "name": "PNDM"},
            {"id": "unipc", "name": "UniPC"},
        ]
    }


@router.get("/schedulers")
async def list_schedulers():
    """List available schedulers (same as samplers in diffusers)."""
    return await list_samplers()
