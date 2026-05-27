"""
Anti Gravity AI Image Studio - Async Task Queue
=================================================
Ensures only **one** GPU-intensive task runs at a time while tracking
progress and providing cancellation support.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Coroutine, Dict, List, Optional

logger = logging.getLogger("antigravity.queue")


# ---------------------------------------------------------------------------
# Task status enum
# ---------------------------------------------------------------------------
class TaskStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


# ---------------------------------------------------------------------------
# Task dataclass
# ---------------------------------------------------------------------------
@dataclass
class Task:
    """Represents a single queued task."""

    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    task_type: str = ""
    status: TaskStatus = TaskStatus.PENDING
    progress: float = 0.0          # 0..100
    progress_message: str = ""
    result: Any = None
    error: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    completed_at: Optional[float] = None
    _cancel_event: asyncio.Event = field(
        default_factory=asyncio.Event, repr=False
    )

    # -- helpers --------------------------------------------------------- #

    @property
    def elapsed(self) -> Optional[float]:
        if self.started_at is None:
            return None
        end = self.completed_at or time.time()
        return round(end - self.started_at, 2)

    @property
    def is_cancelled(self) -> bool:
        return self._cancel_event.is_set()

    def request_cancel(self) -> None:
        self._cancel_event.set()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "task_type": self.task_type,
            "status": self.status.value,
            "progress": round(self.progress, 1),
            "progress_message": self.progress_message,
            "error": self.error,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "elapsed": self.elapsed,
        }


# ---------------------------------------------------------------------------
# Progress callback type
# ---------------------------------------------------------------------------
ProgressCallback = Callable[[float, str], Any]


# ---------------------------------------------------------------------------
# TaskQueue singleton
# ---------------------------------------------------------------------------
class TaskQueue:
    """Async task queue that runs **at most one GPU task** concurrently.

    Usage::

        queue = TaskQueue.get_instance()
        task_id = await queue.submit_task(my_coroutine, "txt2img")
        task = queue.get_task(task_id)
    """

    _instance: Optional["TaskQueue"] = None

    def __init__(self, max_history: int = 100) -> None:
        self._semaphore = asyncio.Semaphore(1)
        self._tasks: Dict[str, Task] = {}
        self._max_history = max_history
        self._progress_callbacks: List[Callable[[Task], Any]] = []
        logger.info("TaskQueue initialised (max concurrent GPU tasks = 1)")

    @classmethod
    def get_instance(cls) -> "TaskQueue":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    # -- public API ------------------------------------------------------ #

    async def submit_task(
        self,
        task_fn: Callable[..., Coroutine],
        task_type: str = "generation",
        **kwargs: Any,
    ) -> str:
        """Submit an async callable for execution.

        ``task_fn`` will receive ``task`` and ``progress_callback`` as keyword
        arguments in addition to any extra *kwargs*.

        Returns the task ID immediately.
        """
        task = Task(task_type=task_type)
        self._tasks[task.id] = task
        self._prune_history()

        logger.info("Task %s (%s) submitted", task.id, task_type)
        asyncio.create_task(self._run(task, task_fn, kwargs))
        return task.id

    def get_task(self, task_id: str) -> Optional[Task]:
        return self._tasks.get(task_id)

    def cancel_task(self, task_id: str) -> bool:
        task = self._tasks.get(task_id)
        if task is None:
            return False
        if task.status in (TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED):
            return False
        task.request_cancel()
        task.status = TaskStatus.CANCELLED
        task.completed_at = time.time()
        logger.info("Task %s cancelled", task_id)
        self._notify_progress(task)
        return True

    def get_queue_status(self) -> Dict[str, Any]:
        pending = [t for t in self._tasks.values() if t.status == TaskStatus.PENDING]
        running = [t for t in self._tasks.values() if t.status == TaskStatus.RUNNING]
        return {
            "pending": len(pending),
            "running": len(running),
            "total": len(self._tasks),
            "tasks": [t.to_dict() for t in self._tasks.values()],
        }

    def add_progress_listener(self, callback: Callable[[Task], Any]) -> None:
        """Register a callback invoked on every progress update."""
        self._progress_callbacks.append(callback)

    def remove_progress_listener(self, callback: Callable[[Task], Any]) -> None:
        self._progress_callbacks = [c for c in self._progress_callbacks if c is not callback]

    # -- internals ------------------------------------------------------- #

    async def _run(
        self,
        task: Task,
        task_fn: Callable[..., Coroutine],
        extra_kwargs: Dict[str, Any],
    ) -> None:
        # Wait for the semaphore (only 1 GPU task at a time)
        await self._semaphore.acquire()
        if task.is_cancelled:
            self._semaphore.release()
            return

        task.status = TaskStatus.RUNNING
        task.started_at = time.time()
        self._notify_progress(task)

        def _progress(pct: float, msg: str = "") -> None:
            task.progress = pct
            task.progress_message = msg
            self._notify_progress(task)

        try:
            result = await task_fn(
                task=task,
                progress_callback=_progress,
                **extra_kwargs,
            )
            if task.is_cancelled:
                task.status = TaskStatus.CANCELLED
            else:
                task.status = TaskStatus.COMPLETED
                task.progress = 100.0
                task.result = result
        except Exception as exc:
            task.status = TaskStatus.FAILED
            task.error = str(exc)
            logger.exception("Task %s failed: %s", task.id, exc)
        finally:
            task.completed_at = time.time()
            self._semaphore.release()
            self._notify_progress(task)
            logger.info(
                "Task %s finished – status=%s elapsed=%.1fs",
                task.id,
                task.status.value,
                task.elapsed or 0,
            )

    def _notify_progress(self, task: Task) -> None:
        for cb in self._progress_callbacks:
            try:
                result = cb(task)
                if asyncio.iscoroutine(result):
                    asyncio.ensure_future(result)
            except Exception as exc:
                logger.debug("Progress callback error: %s", exc)

    def _prune_history(self) -> None:
        """Remove oldest completed/failed tasks when history exceeds the cap."""
        finished = [
            t
            for t in self._tasks.values()
            if t.status in (TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED)
        ]
        if len(finished) > self._max_history:
            finished.sort(key=lambda t: t.completed_at or 0)
            for t in finished[: len(finished) - self._max_history]:
                self._tasks.pop(t.id, None)
