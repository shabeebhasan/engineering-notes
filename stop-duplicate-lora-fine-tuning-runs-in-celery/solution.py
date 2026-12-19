import hashlib
import json
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Dict, Optional, Tuple


class JobStatus(Enum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


ACTIVE_STATES = {JobStatus.QUEUED, JobStatus.RUNNING}


def compute_job_key(config: dict) -> str:
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass
class Job:
    job_id: str
    key: str
    status: JobStatus = JobStatus.QUEUED


class JobRegistry:
    """Tracks active LoRA fine-tuning jobs keyed by training config."""

    def __init__(self) -> None:
        self._jobs_by_id: Dict[str, Job] = {}
        self._active_by_key: Dict[str, str] = {}

    def submit(self, config: dict, make_id: Callable[[], str]) -> Tuple[str, bool]:
        key = compute_job_key(config)
        existing_id = self._active_by_key.get(key)
        if existing_id is not None:
            existing = self._jobs_by_id[existing_id]
            if existing.status in ACTIVE_STATES:
                return existing_id, False
        job_id = make_id()
        self._jobs_by_id[job_id] = Job(job_id=job_id, key=key, status=JobStatus.QUEUED)
        self._active_by_key[key] = job_id
        return job_id, True

    def mark_running(self, job_id: str) -> None:
        job = self._jobs_by_id[job_id]
        job.status = JobStatus.RUNNING

    def mark_done(self, job_id: str, succeeded: bool) -> None:
        job = self._jobs_by_id[job_id]
        job.status = JobStatus.SUCCEEDED if succeeded else JobStatus.FAILED
        if self._active_by_key.get(job.key) == job_id:
            del self._active_by_key[job.key]

    def get_status(self, job_id: str) -> Optional[JobStatus]:
        job = self._jobs_by_id.get(job_id)
        return job.status if job else None

    def active_job_count(self) -> int:
        return len(self._active_by_key)
