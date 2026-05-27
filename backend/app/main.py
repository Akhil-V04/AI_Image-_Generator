"""
Anti Gravity - AI Image Studio Backend
Main FastAPI Application
"""

import os
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)-30s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("anti_gravity")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup and shutdown lifecycle."""
    # === STARTUP ===
    logger.info("=" * 60)
    logger.info("  ⚡ Anti Gravity - AI Image Studio")
    logger.info("=" * 60)

    # Ensure output directories exist
    for d in ["outputs/txt2img", "outputs/img2img", "outputs/enhanced",
              "outputs/workflows", "ai_models/checkpoints", "ai_models/loras",
              "ai_models/vaes", "ai_models/enhancement"]:
        os.makedirs(d, exist_ok=True)

    # Detect GPU
    try:
        from app.engine.vram_manager import VRAMManager
        vram = VRAMManager()
        info = vram.get_gpu_info()
        logger.info(f"  GPU: {info.get('gpu_name', 'Unknown')}")
        logger.info(f"  VRAM: {info.get('vram_total_mb', 0)}MB total")
        logger.info(f"  CUDA: {info.get('cuda_version', 'N/A')}")
        logger.info(f"  VRAM Mode: {info.get('vram_mode', 'N/A')}")
    except Exception as e:
        logger.warning(f"  GPU detection failed: {e}")
        logger.warning("  Running in CPU-only mode (very slow)")

    # Set PyTorch memory optimization
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")

    logger.info("=" * 60)
    logger.info("  Backend ready at http://localhost:8000")
    logger.info("  API docs at http://localhost:8000/docs")
    logger.info("=" * 60)

    yield

    # === SHUTDOWN ===
    logger.info("Shutting down Anti Gravity...")
    try:
        from app.engine.pipeline_manager import PipelineManager
        pm = PipelineManager()
        pm.unload_pipeline()
    except Exception:
        pass

    try:
        from app.engine.vram_manager import VRAMManager
        VRAMManager().clear_vram()
    except Exception:
        pass

    logger.info("Anti Gravity shut down cleanly.")


# Create FastAPI app
app = FastAPI(
    title="Anti Gravity API",
    description="AI Image Studio - Local GPU-Accelerated Image Generation & Enhancement",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS for Next.js frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000", "http://localhost:4000", "http://127.0.0.1:4000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files for output images
if os.path.exists("outputs"):
    app.mount("/outputs", StaticFiles(directory="outputs"), name="outputs")

# Import and include routers
from app.routes.generation import router as generation_router
from app.routes.enhance import router as enhance_router
from app.routes.models import router as models_router
from app.routes.system import router as system_router
from app.routes.gallery import router as gallery_router
from app.routes.websocket import router as websocket_router

app.include_router(generation_router)
app.include_router(enhance_router)
app.include_router(models_router)
app.include_router(system_router)
app.include_router(gallery_router)
app.include_router(websocket_router)


# Health check
@app.get("/api/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "app": "Anti Gravity",
        "version": "1.0.0",
    }


# Global exception handler
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Handle uncaught exceptions."""
    logger.error(f"Unhandled error: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "detail": str(exc),
        },
    )
