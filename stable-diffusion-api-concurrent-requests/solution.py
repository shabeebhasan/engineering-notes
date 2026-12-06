class Scheduler:
    """Bound active and waiting jobs for a single model worker."""

    def __init__(self, max_active, max_queued):
        if max_active < 1:
            raise ValueError("max_active must be positive")
        if max_queued < 0:
            raise ValueError("max_queued cannot be negative")
        self.max_active = max_active
        self.max_queued = max_queued
        self.active = set()
        self.waiting = []

    def submit(self, job_id):
        if job_id in self.active or job_id in self.waiting:
            return "duplicate"
        if len(self.active) < self.max_active:
            self.active.add(job_id)
            return "started"
        if len(self.waiting) >= self.max_queued:
            return "full"
        self.waiting.append(job_id)
        return "queued"

    def _promote(self):
        if self.waiting and len(self.active) < self.max_active:
            job_id = self.waiting.pop(0)
            self.active.add(job_id)
            return job_id
        return None

    def finish(self, job_id):
        if job_id not in self.active:
            raise KeyError(job_id)
        self.active.remove(job_id)
        return self._promote()

    def cancel(self, job_id):
        if job_id in self.waiting:
            self.waiting.remove(job_id)
            return "cancelled"
        if job_id in self.active:
            self.active.remove(job_id)
            self._promote()
            return "cancelled"
        return "missing"
