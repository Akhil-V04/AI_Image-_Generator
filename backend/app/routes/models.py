"""
Anti Gravity API - Model Management Routes
"""

import asyncio
import logging

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

logger = logging.getLogger("anti_gravity.routes.models")
router = APIRouter(prefix="/api/models", tags=["Models"])


class LoadModelRequest(BaseModel):
    model_id: str = Field(..., description="Model registry ID or path")
    vram_mode: str = Field(default="low", description="VRAM mode: low, medium, high")
    scheduler: str = Field(default="euler")


class DownloadModelRequest(BaseModel):
    model_id: str = Field(..., description="Model registry ID to download")


@router.get("")
async def list_models():
    """List all installed models."""
    from app.utils.model_downloader import ModelDownloader
    downloader = ModelDownloader()
    installed = downloader.list_installed_models()
    return {"models": installed, "count": len(installed)}


@router.get("/active")
async def get_active_model():
    """Get the currently loaded model info."""
    from app.engine.pipeline_manager import PipelineManager
    pm = PipelineManager()
    return pm.get_current_model_info()


@router.post("/load")
async def load_model(request: LoadModelRequest):
    """Load or switch to a model."""
    from app.engine.pipeline_manager import PipelineManager
    from app.utils.model_downloader import ModelDownloader
    from app.routes.websocket import broadcast_vram_update

    pm = PipelineManager()
    downloader = ModelDownloader()

    # Resolve model path
    model_path = downloader.get_model_path(request.model_id)
    if not model_path:
        # Try as direct path
        model_path = request.model_id

    loop = asyncio.get_event_loop()

    try:
        await loop.run_in_executor(
            None,
            lambda: pm.load_pipeline(
                model_path,
                scheduler=request.scheduler,
                vram_mode=request.vram_mode,
            )
        )
        await broadcast_vram_update()

        return {
            "status": "loaded",
            "model": pm.get_current_model_info(),
            "message": f"Model loaded successfully",
        }
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/download")
async def download_model(request: DownloadModelRequest):
    """Start downloading a model from HuggingFace."""
    from app.utils.model_downloader import ModelDownloader, MODEL_REGISTRY
    from app.routes.websocket import broadcast_download_progress

    if request.model_id not in MODEL_REGISTRY:
        raise HTTPException(status_code=404, detail=f"Unknown model: {request.model_id}")

    downloader = ModelDownloader()

    if downloader.check_model_exists(request.model_id):
        return {"status": "exists", "message": "Model already downloaded"}

    async def progress_cb(pct, status):
        await broadcast_download_progress(request.model_id, pct, status)

    try:
        path = await downloader.download_model(request.model_id, progress_callback=progress_cb)
        return {
            "status": "downloaded",
            "path": str(path),
            "message": f"Model downloaded successfully",
        }
    except Exception as e:
        logger.error(f"Download failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/{model_id}")
async def delete_model(model_id: str):
    """Delete a downloaded model."""
    from app.utils.model_downloader import ModelDownloader

    downloader = ModelDownloader()

    if not downloader.check_model_exists(model_id):
        raise HTTPException(status_code=404, detail="Model not found")

    success = downloader.delete_model(model_id)
    if success:
        return {"status": "deleted", "message": f"Model {model_id} deleted"}
    raise HTTPException(status_code=500, detail="Failed to delete model")


@router.get("/registry")
async def get_registry():
    """Get all available models for download."""
    from app.utils.model_downloader import ModelDownloader
    downloader = ModelDownloader()
    registry = ModelDownloader.get_registry()

    # Mark installed models
    for model in registry:
        model["installed"] = downloader.check_model_exists(model["id"])

    return {"models": registry}
