"""
Anti Gravity API - WebSocket endpoint for real-time updates.
"""

import json
import asyncio
import logging
from typing import Optional

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

logger = logging.getLogger("anti_gravity.ws")
router = APIRouter()


class ConnectionManager:
    """Manage WebSocket connections and broadcasting."""

    def __init__(self):
        self.active_connections: list[WebSocket] = []
        self._lock = asyncio.Lock()

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        async with self._lock:
            self.active_connections.append(websocket)
        logger.info(f"WebSocket connected. Total: {len(self.active_connections)}")

    async def disconnect(self, websocket: WebSocket):
        async with self._lock:
            if websocket in self.active_connections:
                self.active_connections.remove(websocket)
        logger.info(f"WebSocket disconnected. Total: {len(self.active_connections)}")

    async def broadcast(self, message: dict):
        """Send a message to all connected clients."""
        data = json.dumps(message)
        disconnected = []
        for connection in self.active_connections:
            try:
                await connection.send_text(data)
            except Exception:
                disconnected.append(connection)

        for conn in disconnected:
            async with self._lock:
                if conn in self.active_connections:
                    self.active_connections.remove(conn)

    async def send_to(self, websocket: WebSocket, message: dict):
        """Send a message to a specific client."""
        try:
            await websocket.send_text(json.dumps(message))
        except Exception:
            pass


# Global connection manager
manager = ConnectionManager()


def get_connection_manager() -> ConnectionManager:
    """Get the global connection manager."""
    return manager


@router.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """
    WebSocket endpoint for real-time updates.

    Message types (client -> server):
        - subscribe: Subscribe to updates for a task
        - cancel: Cancel a running task

    Event types (server -> client):
        - generation_progress: Step-by-step generation progress
        - generation_complete: Generation finished
        - generation_error: Generation failed
        - vram_update: VRAM usage update
        - queue_update: Task queue status
        - download_progress: Model download progress
        - system_status: System status update
    """
    await manager.connect(websocket)

    try:
        while True:
            data = await websocket.receive_text()
            try:
                message = json.loads(data)
                msg_type = message.get("type", "")

                if msg_type == "cancel":
                    task_id = message.get("task_id")
                    if task_id:
                        from app.engine.task_queue import TaskQueue
                        queue = TaskQueue()
                        queue.cancel_task(task_id)
                        await manager.send_to(websocket, {
                            "type": "task_cancelled",
                            "task_id": task_id,
                        })

                elif msg_type == "ping":
                    await manager.send_to(websocket, {"type": "pong"})

                elif msg_type == "get_vram":
                    try:
                        from app.engine.vram_manager import VRAMManager
                        vram = VRAMManager()
                        info = vram.get_gpu_info()
                        await manager.send_to(websocket, {
                            "type": "vram_update",
                            **info,
                        })
                    except Exception:
                        pass

            except json.JSONDecodeError:
                logger.warning(f"Invalid WebSocket message: {data}")

    except WebSocketDisconnect:
        await manager.disconnect(websocket)
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
        await manager.disconnect(websocket)


async def broadcast_progress(task_id: str, step: int, total: int, preview_b64: Optional[str] = None):
    """Broadcast generation progress to all clients."""
    await manager.broadcast({
        "type": "generation_progress",
        "task_id": task_id,
        "step": step,
        "total": total,
        "percentage": round((step / total) * 100, 1) if total > 0 else 0,
        "preview": preview_b64,
    })


async def broadcast_complete(task_id: str, images: list[dict]):
    """Broadcast generation completion."""
    await manager.broadcast({
        "type": "generation_complete",
        "task_id": task_id,
        "images": images,
    })


async def broadcast_error(task_id: str, error: str):
    """Broadcast generation error."""
    await manager.broadcast({
        "type": "generation_error",
        "task_id": task_id,
        "error": error,
    })


async def broadcast_vram_update():
    """Broadcast current VRAM usage."""
    try:
        from app.engine.vram_manager import VRAMManager
        vram = VRAMManager()
        info = vram.get_gpu_info()
        await manager.broadcast({
            "type": "vram_update",
            **info,
        })
    except Exception:
        pass


async def broadcast_download_progress(model_id: str, progress: float, status: str):
    """Broadcast model download progress."""
    await manager.broadcast({
        "type": "download_progress",
        "model_id": model_id,
        "progress": progress,
        "status": status,
    })
