"""
Anti Gravity AI Image Studio - VRAM Manager
============================================
GPU memory monitoring, automatic optimization selection, and pipeline
optimization helpers for low-VRAM environments (RTX 2050 / 4 GB).
"""

from __future__ import annotations

import asyncio
import gc
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional

logger = logging.getLogger("antigravity.vram")


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------
@dataclass
class GPUInfo:
    """Snapshot of GPU hardware and memory state."""
    name: str = "N/A"
    total_vram_mb: float = 0.0
    used_vram_mb: float = 0.0
    free_vram_mb: float = 0.0
    cuda_version: str = "N/A"
    driver_version: str = "N/A"
    compute_capability: str = "N/A"
    is_available: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "total_vram_mb": round(self.total_vram_mb, 1),
            "used_vram_mb": round(self.used_vram_mb, 1),
            "free_vram_mb": round(self.free_vram_mb, 1),
            "cuda_version": self.cuda_version,
            "driver_version": self.driver_version,
            "compute_capability": self.compute_capability,
            "is_available": self.is_available,
        }


@dataclass
class VRAMUsage:
    """Current VRAM utilisation stats."""
    allocated_mb: float = 0.0
    reserved_mb: float = 0.0
    free_mb: float = 0.0
    total_mb: float = 0.0
    utilisation_pct: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "allocated_mb": round(self.allocated_mb, 1),
            "reserved_mb": round(self.reserved_mb, 1),
            "free_mb": round(self.free_mb, 1),
            "total_mb": round(self.total_mb, 1),
            "utilisation_pct": round(self.utilisation_pct, 1),
        }


# ---------------------------------------------------------------------------
# Core functions
# ---------------------------------------------------------------------------

def get_gpu_info(device_index: int = 0) -> GPUInfo:
    """Collect GPU hardware and memory information.

    Returns a populated :class:`GPUInfo` or a stub with ``is_available=False``
    when CUDA is not available.
    """
    try:
        import torch

        if not torch.cuda.is_available():
            return GPUInfo()

        props = torch.cuda.get_device_properties(device_index)
        mem_total = props.total_mem / (1024 ** 2)
        mem_alloc = torch.cuda.memory_allocated(device_index) / (1024 ** 2)
        mem_free = mem_total - mem_alloc

        return GPUInfo(
            name=props.name,
            total_vram_mb=mem_total,
            used_vram_mb=mem_alloc,
            free_vram_mb=mem_free,
            cuda_version=torch.version.cuda or "N/A",
            driver_version=str(torch.cuda.get_device_capability(device_index)),
            compute_capability=f"{props.major}.{props.minor}",
            is_available=True,
        )
    except Exception as exc:
        logger.warning("Failed to query GPU info: %s", exc)
        return GPUInfo()


def get_vram_mode(total_vram_mb: Optional[float] = None) -> str:
    """Auto-detect the appropriate VRAM optimisation mode.

    Returns one of ``"low"``, ``"medium"``, ``"high"``.
    """
    if total_vram_mb is None:
        info = get_gpu_info()
        total_vram_mb = info.total_vram_mb

    if total_vram_mb <= 0:
        return "low"
    total_gb = total_vram_mb / 1024
    if total_gb <= 4.5:
        return "low"
    elif total_gb <= 8.5:
        return "medium"
    return "high"


def optimize_pipeline(pipe: Any, mode: Optional[str] = None) -> Any:
    """Apply VRAM optimisations to a diffusers pipeline **in-place**.

    Parameters
    ----------
    pipe:
        A Hugging Face ``DiffusionPipeline`` instance.
    mode:
        ``"low"`` / ``"medium"`` / ``"high"``. Auto-detected when *None*.

    Returns
    -------
    pipe
        The same pipeline object with optimisations applied.
    """
    if mode is None:
        mode = get_vram_mode()

    logger.info("Applying VRAM optimisations – mode=%s", mode)

    # ---- xFormers (all modes) ---- #
    try:
        pipe.enable_xformers_memory_efficient_attention()
        logger.info("  ✓ xFormers memory-efficient attention enabled")
    except Exception as exc:
        logger.debug("  ✗ xFormers not available: %s", exc)

    if mode == "low":
        # Maximum memory savings for <=4 GB GPUs
        try:
            pipe.enable_model_cpu_offload()
            logger.info("  ✓ model_cpu_offload enabled")
        except Exception as exc:
            logger.debug("  ✗ model_cpu_offload failed: %s", exc)

        try:
            pipe.enable_attention_slicing("max")
            logger.info("  ✓ attention_slicing(max) enabled")
        except Exception as exc:
            logger.debug("  ✗ attention_slicing failed: %s", exc)

        try:
            pipe.enable_vae_tiling()
            logger.info("  ✓ VAE tiling enabled")
        except Exception as exc:
            logger.debug("  ✗ VAE tiling failed: %s", exc)

        try:
            pipe.enable_vae_slicing()
            logger.info("  ✓ VAE slicing enabled")
        except Exception as exc:
            logger.debug("  ✗ VAE slicing failed: %s", exc)

    elif mode == "medium":
        # Balanced for 4-8 GB GPUs
        try:
            pipe.enable_attention_slicing(1)
            logger.info("  ✓ attention_slicing enabled")
        except Exception:
            pass

        try:
            pipe.enable_vae_tiling()
            logger.info("  ✓ VAE tiling enabled")
        except Exception:
            pass

    # "high" mode: only xFormers (already applied above)

    return pipe


def clear_vram() -> None:
    """Aggressively free GPU memory and Python garbage."""
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass
    gc.collect()
    logger.info("VRAM cleared (cache emptied + gc.collect)")


def get_vram_usage(device_index: int = 0) -> VRAMUsage:
    """Return current VRAM usage statistics."""
    try:
        import torch

        if not torch.cuda.is_available():
            return VRAMUsage()

        allocated = torch.cuda.memory_allocated(device_index) / (1024 ** 2)
        reserved = torch.cuda.memory_reserved(device_index) / (1024 ** 2)
        total = torch.cuda.get_device_properties(device_index).total_mem / (1024 ** 2)
        free = total - allocated
        pct = (allocated / total * 100) if total > 0 else 0.0

        return VRAMUsage(
            allocated_mb=allocated,
            reserved_mb=reserved,
            free_mb=free,
            total_mb=total,
            utilisation_pct=pct,
        )
    except Exception:
        return VRAMUsage()


# ---------------------------------------------------------------------------
# VRAM Monitor (async background task)
# ---------------------------------------------------------------------------

class VRAMMonitor:
    """Periodically reports VRAM usage via a callback.

    Usage::

        monitor = VRAMMonitor(interval_sec=5, callback=my_ws_broadcast)
        await monitor.start()
        ...
        await monitor.stop()
    """

    def __init__(
        self,
        interval_sec: float = 5.0,
        callback: Optional[Callable[[VRAMUsage], Any]] = None,
    ) -> None:
        self.interval = interval_sec
        self.callback = callback
        self._task: Optional[asyncio.Task] = None
        self._running = False

    async def start(self) -> None:
        """Start the monitoring loop in the background."""
        if self._running:
            return
        self._running = True
        self._task = asyncio.create_task(self._loop())
        logger.info("VRAMMonitor started (every %.1fs)", self.interval)

    async def stop(self) -> None:
        """Stop the monitoring loop."""
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        logger.info("VRAMMonitor stopped")

    async def _loop(self) -> None:
        while self._running:
            try:
                usage = get_vram_usage()
                if self.callback:
                    result = self.callback(usage)
                    if asyncio.iscoroutine(result):
                        await result
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.error("VRAMMonitor error: %s", exc)
            await asyncio.sleep(self.interval)

# ---------------------------------------------------------------------------
# VRAMManager (Backward compatibility wrapper)
# ---------------------------------------------------------------------------

class VRAMManager:
    """Wrapper class to provide the interface expected by other modules."""
    
    def get_gpu_info(self) -> Dict[str, Any]:
        info = get_gpu_info()
        return {
            "gpu_name": info.name,
            "vram_total_mb": round(info.total_vram_mb, 1),
            "vram_used_mb": round(info.used_vram_mb, 1),
            "vram_free_mb": round(info.free_vram_mb, 1),
            "cuda_version": info.cuda_version,
            "driver_version": info.driver_version,
            "compute_capability": info.compute_capability,
            "vram_mode": get_vram_mode(info.total_vram_mb),
            "is_available": info.is_available,
        }

    def clear_vram(self) -> None:
        clear_vram()

    def get_vram_usage(self) -> Dict[str, Any]:
        return get_vram_usage().to_dict()
        
    def optimize_pipeline(self, pipe: Any, mode: Optional[str] = None) -> Any:
        return optimize_pipeline(pipe, mode)

