"""Async background job manager for non-blocking ASGI batch/long-running tasks."""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from .exceptions import JobNotFoundError
from .service import IDValidatorService


class JobStatus(str, Enum):
    """Lifecycle states of an asynchronous processing job."""

    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class JobRecord:
    """In-memory state for a submitted async job."""

    job_id: str
    status: JobStatus = JobStatus.PENDING
    total_items: int = 0
    completed_items: int = 0
    failed_items: int = 0
    created_at: str = field(default_factory=_utc_iso)
    started_at: str | None = None
    completed_at: str | None = None
    results: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None
    _created_ts: float = field(default_factory=time.monotonic)
    _finished_ts: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "status": self.status.value,
            "total_items": self.total_items,
            "completed_items": self.completed_items,
            "failed_items": self.failed_items,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "results": self.results,
            "error": self.error,
        }


class JobManager:
    """Coordinates background ASGI asyncio tasks with TTL-based cleanup."""

    def __init__(self, service: IDValidatorService) -> None:
        self.service = service
        self.settings = service.settings
        self._jobs: dict[str, JobRecord] = {}
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._semaphore = asyncio.Semaphore(self.settings.max_concurrent_jobs)

    def _evict_expired(self) -> None:
        now = time.monotonic()
        ttl = self.settings.job_ttl_seconds
        expired = [
            jid
            for jid, job in self._jobs.items()
            if job._finished_ts is not None and (now - job._finished_ts) > ttl
        ]
        for jid in expired:
            self._jobs.pop(jid, None)

        while len(self._jobs) >= self.settings.max_jobs:
            removable = next(
                (
                    jid
                    for jid, job in self._jobs.items()
                    if job.status in {JobStatus.COMPLETED, JobStatus.FAILED}
                ),
                None,
            )
            if removable is None:
                break
            self._jobs.pop(removable, None)

    def submit_process_job(
        self,
        items: list[tuple[str, bytes]],
        *,
        model_name: str | None = None,
        conf_threshold: float | None = None,
        preprocess: bool = True,
        validate_fields: bool = True,
        include_boxes: bool = True,
        include_annotated_image: bool = False,
    ) -> JobRecord:
        """Schedule a background async task to process one or more images."""
        self._evict_expired()
        job_id = str(uuid.uuid4())
        record = JobRecord(job_id=job_id, total_items=len(items))
        self._jobs[job_id] = record

        async def _runner() -> None:
            record.status = JobStatus.PROCESSING
            record.started_at = _utc_iso()
            try:
                async def _process_one(filename: str, payload: bytes) -> dict[str, Any]:
                    async with self._semaphore:
                        try:
                            out = await self.service.process(
                                payload,
                                model_name=model_name,
                                conf_threshold=conf_threshold,
                                preprocess=preprocess,
                                validate_fields=validate_fields,
                                include_boxes=include_boxes,
                                include_annotated_image=include_annotated_image,
                            )
                            record.completed_items += 1
                            return {
                                "filename": filename,
                                "status": "success",
                                "result": out,
                                "error": None,
                            }
                        except Exception as exc:
                            record.failed_items += 1
                            return {
                                "filename": filename,
                                "status": "failed",
                                "result": None,
                                "error": str(exc),
                            }

                record.results = await asyncio.gather(
                    *(_process_one(fname, data) for fname, data in items)
                )
                record.status = (
                    JobStatus.FAILED
                    if record.failed_items == record.total_items and record.total_items > 0
                    else JobStatus.COMPLETED
                )
            except asyncio.CancelledError:
                record.status = JobStatus.FAILED
                record.error = "Job cancelled during service shutdown."
                raise
            except Exception as exc:
                record.status = JobStatus.FAILED
                record.error = str(exc)
            finally:
                record.completed_at = _utc_iso()
                record._finished_ts = time.monotonic()
                self._tasks.pop(job_id, None)

        task = asyncio.create_task(_runner(), name=f"id-job-{job_id}")
        self._tasks[job_id] = task
        return record

    def get_job(self, job_id: str) -> JobRecord:
        self._evict_expired()
        if job_id not in self._jobs:
            raise JobNotFoundError(f"Job '{job_id}' not found or expired.")
        return self._jobs[job_id]

    def list_jobs(self) -> list[JobRecord]:
        self._evict_expired()
        return list(self._jobs.values())

    def delete_job(self, job_id: str) -> None:
        if job_id not in self._jobs:
            raise JobNotFoundError(f"Job '{job_id}' not found.")
        task = self._tasks.pop(job_id, None)
        if task is not None and not task.done():
            task.cancel()
        self._jobs.pop(job_id, None)

    async def shutdown(self) -> None:
        """Cancel any active background tasks cleanly on ASGI shutdown."""
        active = list(self._tasks.values())
        for task in active:
            if not task.done():
                task.cancel()
        if active:
            await asyncio.gather(*active, return_exceptions=True)
        self._tasks.clear()
