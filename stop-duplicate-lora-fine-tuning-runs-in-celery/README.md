# Stop Duplicate LoRA Fine-Tuning Runs in a Celery Queue

> Full article: https://shabeeb.baydot.net/blog/stop-duplicate-lora-fine-tuning-runs-in-celery/

## The problem

At a German software firm I worked on LoRA fine-tuning runs queued on Celery behind a FastAPI control plane, next to an Expo (React Native) app with an emotion detection model served on FastAPI. This post is about one problem that any setup of that shape can run into.

Picture the simplest version of the control plane: one endpoint, `POST /jobs`, takes a training config (base model, dataset path, LoRA rank, learning rate) and calls `celery_task.delay(config)`.

That sounds simple until the client hits submit twice. A slow network, a retried HTTP request, a user double tapping a button on the Expo app, or a frontend that retries on timeout, and the same training config gets queued twice. Celery happily accepts both. Now you have two workers pulling the same base model onto the GPU, writing LoRA adapter weights to the same output directory, and fighting over VRAM. Best case you burn compute for nothing. Worst case the two runs interleave checkpoint writes and corrupt the output adapter.

The fix has nothing to do with Celery's retry settings or GPU scheduling. It is a missing idempotency check in the control plane, before the task ever reaches the queue.

## Why it happens

Celery's `delay()` and `apply_async()` are fire-and-forget by design. They do not know or care whether an equivalent task is already running. Deduplication is the caller's job, and in a FastAPI control plane the natural place to do it is the endpoint handler, before the task is dispatched.

The mistake is treating "job submitted" as the unit you track, when the unit that actually matters is "training config currently active." Two different job submissions with the same config are not two jobs, they are one job submitted twice. If your registry keys on job ID (which is unique per submission) instead of on the training config, every duplicate looks like a brand new job because, by definition, it has a new ID.

The second trap is tracking state only in memory inside the Celery worker process. If the control plane and the worker do not share a single source of truth for "is this config already queued or running," a second API request can slip through in the gap between the first request's `/jobs` call and the worker actually starting.

## The fix

The fix is a small registry that sits in the FastAPI control plane, in front of Celery:

1. Compute a stable key from the training config itself, not from a job ID.
2. Before dispatching to Celery, check if a job with that key is already queued or running.
3. If yes, return the existing job ID and do not dispatch a new task.
4. If no, create a new job, dispatch it, and record it as active under that key.
5. When the job finishes (success or failure), clear the key so the same config can be submitted again later.

In production this registry should live in a shared store such as Redis (which you may already run as Celery's broker), using `SET` with `NX` and an expiry for the atomic check-and-set. The core logic, independent of where the state lives, is what `solution.py` isolates below so it can be tested without Redis, Celery, or a GPU.

## Walkthrough of the code

`compute_job_key` turns a training config into a deterministic hash by serializing it with sorted keys first:

```python
def compute_job_key(config: dict) -> str:
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
```

Sorting the keys before hashing matters. Without it, `{"rank": 8, "lr": 0.0001}` and `{"lr": 0.0001, "rank": 8}` would hash differently even though they describe the same training run, and the dedupe check would silently fail to catch the duplicate.

`JobRegistry.submit` is the part that replaces the naive `celery_task.delay(config)` call:

```python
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
```

It returns a tuple of `(job_id, created)`. The FastAPI handler uses `created` to decide the HTTP status: `201` if a new Celery task was actually dispatched, `200` if the client just got back the ID of the run that was already in flight. The caller gets a usable job ID either way.

`ACTIVE_STATES` is the set `{QUEUED, RUNNING}`. A job in `SUCCEEDED` or `FAILED` is no longer active, so `mark_done` clears its key from `_active_by_key`:

```python
def mark_done(self, job_id: str, succeeded: bool) -> None:
    job = self._jobs_by_id[job_id]
    job.status = JobStatus.SUCCEEDED if succeeded else JobStatus.FAILED
    if self._active_by_key.get(job.key) == job_id:
        del self._active_by_key[job.key]
```

That last check matters: you only clear the key if it still points at *this* job ID. Without it, a stale completion callback firing after a newer job has already taken the same key could wipe out tracking for the job that is actually running right now.

To wire this into a real control plane, call `mark_running` from Celery's `task_prerun` signal and `mark_done` from `task_success` and `task_failure`. Those signals fire in the worker process, so the registry has to sit in a store both sides can reach, such as Redis. The dict version here is only the logic, kept small so you can test it without any of that infrastructure.

## How to check it works

`test_solution.py` covers the behavior that matters:

- `compute_job_key` returns the same hash regardless of key order in the input dict, and a different hash for a different config.
- Submitting the same config twice while the first job is still active returns the same job ID both times, with `created=False` on the second call.
- After `mark_done`, resubmitting the same config returns a new job ID with `created=True`, because the previous run is no longer active.
- Two different configs are tracked as independent jobs.
- A late completion callback from an old job does not clear a newer job with the same config.

Run it with:

```
python -m unittest test_solution.py -v
```

All six tests run in well under a second since there is no I/O, no sleeping, and no real Celery or Redis involved. They do not cover two requests arriving at the same instant. Once you move the registry to Redis, test that separately: send two `POST /jobs` requests with the same config at once and check that only one Celery task is created.

## When this approach is the wrong choice

If your training configs are never supposed to repeat, such as a one-off experiment with a unique timestamp baked into every config, deduplication by config hash buys you nothing and just adds a lookup on every request. It is also not a substitute for idempotency at the Celery task level itself. If a worker crashes mid-run and Celery's own retry mechanism redelivers the task, that is a different problem than the one this registry solves, and you still need your training step to handle a partial checkpoint safely on resume.

Finally, keeping the registry in a single Python dict only works for a single-process control plane. The moment you run more than one FastAPI instance behind a load balancer, the dict has to move to Redis or a database, with the check-and-set done atomically on that shared store, or you are back to the same race condition at a different layer.

More write-ups like this are on https://shabeeb.baydot.net, and the runnable code for this one is in https://github.com/shabeebhasan/engineering-notes.

## Run it

```bash
python3 -m unittest -v
```
