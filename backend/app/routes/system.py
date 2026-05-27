"""
Anti Gravity API - System Status Routes
"""

import platform
import psutil
import logging

from fastapi import APIRouter

logger = logging.getLogger("anti_gravity.routes.system")
router = APIRouter(prefix="/api/system", tags=["System"])


@router.get("/status")
async def system_status():
    """Get full system status."""
    from app.engine.vram_manager import VRAMManager
    from app.engine.task_queue import TaskQueue
    from app.engine.pipeline_manager import PipelineManager

    vram = VRAMManager()
    queue = TaskQueue()
    pm = PipelineManager()

    gpu_info = vram.get_gpu_info()
    queue_status = queue.get_status()
    model_info = pm.get_current_model_info()

    return {
        "gpu": gpu_info,
        "queue": queue_status,
        "model": model_info,
        "system": {
            "platform": platform.system(),
            "python_version": platform.python_version(),
            "cpu_count": psutil.cpu_count(),
            "cpu_percent": psutil.cpu_percent(),
            "ram_total_gb": round(psutil.virtual_memory().total / (1024**3), 1),
            "ram_used_gb": round(psutil.virtual_memory().used / (1024**3), 1),
            "ram_percent": psutil.virtual_memory().percent,
        }
    }


@router.get("/gpu")
async def gpu_info():
    """Get detailed GPU information."""
    from app.engine.vram_manager import VRAMManager
    vram = VRAMManager()
    return vram.get_gpu_info()


@router.post("/clear-vram")
async def clear_vram():
    """Force VRAM cleanup."""
    from app.engine.vram_manager import VRAMManager
    from app.routes.websocket import broadcast_vram_update

    vram = VRAMManager()
    vram.clear_vram()
    await broadcast_vram_update()

    return {
        "status": "cleared",
        "vram": vram.get_gpu_info(),
        "message": "VRAM cache cleared",
    }


@router.get("/queue")
async def queue_status():
    """Get task queue status."""
    from app.engine.task_queue import TaskQueue
    queue = TaskQueue()
    return queue.get_status()
