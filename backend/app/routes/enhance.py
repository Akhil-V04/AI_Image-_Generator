"""
Anti Gravity API - Enhancement Routes
"""

import asyncio
import uuid
import logging

from fastapi import APIRouter, UploadFile, File, Form, HTTPException

logger = logging.getLogger("anti_gravity.routes.enhance")
router = APIRouter(prefix="/api/enhance", tags=["Enhancement"])


@router.post("/face-restore")
async def face_restore(
    image: UploadFile = File(...),
    model: str = Form(default="gfpgan"),
    version: str = Form(default="1.4"),
    upscale: int = Form(default=2),
    fidelity: float = Form(default=0.5),
):
    """Restore faces in an image using GFPGAN or CodeFormer."""
    from app.engine.task_queue import TaskQueue
    from app.engine.enhancement import EnhancementEngine
    from app.utils.image_utils import load_image, save_image, image_to_base64
    from app.routes.websocket import broadcast_complete, broadcast_error

    task_id = str(uuid.uuid4())
    image_bytes = await image.read()

    async def run_restore():
        try:
            engine = EnhancementEngine()
            input_img = load_image(image_bytes)
            loop = asyncio.get_event_loop()

            result = await loop.run_in_executor(
                None,
                lambda: engine.face_restore(input_img, model, version, upscale, fidelity)
            )

            path = save_image(result, "outputs/enhanced", prefix="face_restore")

            images = [{
                "path": path,
                "url": f"/outputs/enhanced/{path.split(chr(92))[-1].split('/')[-1]}",
                "width": result.width,
                "height": result.height,
                "thumbnail": image_to_base64(result.copy().resize((256, 256))),
            }]
            await broadcast_complete(task_id, images)
            return images

        except Exception as e:
            await broadcast_error(task_id, str(e))
            raise

    queue = TaskQueue()
    await queue.submit_task(run_restore, "face-restore", task_id)

    return {"task_id": task_id, "status": "queued", "message": "Face restoration queued"}


@router.post("/upscale")
async def upscale_image(
    image: UploadFile = File(...),
    scale: int = Form(default=4),
    model: str = Form(default="realesrgan"),
    tile_size: int = Form(default=256),
):
    """Upscale an image using RealESRGAN."""
    from app.engine.task_queue import TaskQueue
    from app.engine.enhancement import EnhancementEngine
    from app.utils.image_utils import load_image, save_image, image_to_base64
    from app.routes.websocket import broadcast_complete, broadcast_error

    task_id = str(uuid.uuid4())
    image_bytes = await image.read()

    async def run_upscale():
        try:
            engine = EnhancementEngine()
            input_img = load_image(image_bytes)
            loop = asyncio.get_event_loop()

            result = await loop.run_in_executor(
                None,
                lambda: engine.upscale(input_img, scale, model, tile_size)
            )

            path = save_image(result, "outputs/enhanced", prefix=f"upscale_{scale}x")

            images = [{
                "path": path,
                "url": f"/outputs/enhanced/{path.split(chr(92))[-1].split('/')[-1]}",
                "width": result.width,
                "height": result.height,
                "thumbnail": image_to_base64(result.copy().resize((256, 256))),
            }]
            await broadcast_complete(task_id, images)
            return images

        except Exception as e:
            await broadcast_error(task_id, str(e))
            raise

    queue = TaskQueue()
    await queue.submit_task(run_upscale, "upscale", task_id)

    return {"task_id": task_id, "status": "queued", "message": "Upscaling queued"}


@router.post("/auto")
async def auto_enhance(
    image: UploadFile = File(...),
    face_restore: bool = Form(default=True),
    face_model: str = Form(default="gfpgan"),
    upscale_enabled: bool = Form(default=True),
    upscale_factor: int = Form(default=2),
    fidelity: float = Form(default=0.5),
):
    """Auto enhancement pipeline: face restore + upscale."""
    from app.engine.task_queue import TaskQueue
    from app.engine.enhancement import EnhancementEngine
    from app.utils.image_utils import load_image, save_image, image_to_base64
    from app.routes.websocket import broadcast_complete, broadcast_error

    task_id = str(uuid.uuid4())
    image_bytes = await image.read()

    async def run_auto():
        try:
            engine = EnhancementEngine()
            input_img = load_image(image_bytes)
            loop = asyncio.get_event_loop()

            result = await loop.run_in_executor(
                None,
                lambda: engine.enhance_pipeline(
                    input_img, face_restore, face_model,
                    upscale_enabled, upscale_factor, fidelity
                )
            )

            path = save_image(result, "outputs/enhanced", prefix="auto_enhance")

            images = [{
                "path": path,
                "url": f"/outputs/enhanced/{path.split(chr(92))[-1].split('/')[-1]}",
                "width": result.width,
                "height": result.height,
                "thumbnail": image_to_base64(result.copy().resize((256, 256))),
            }]
            await broadcast_complete(task_id, images)
            return images

        except Exception as e:
            await broadcast_error(task_id, str(e))
            raise

    queue = TaskQueue()
    await queue.submit_task(run_auto, "auto-enhance", task_id)

    return {"task_id": task_id, "status": "queued", "message": "Auto enhancement queued"}
