# How to Handle Concurrent Requests in a Stable Diffusion API

> Full article: https://shabeeb.baydot.net/blog/stable-diffusion-api-concurrent-requests/

## The problem

A Stable Diffusion image generation call is not like a quick database lookup. It can occupy a GPU for long enough that several incoming API requests compete for the same limited resource. If the API starts every generation immediately, requests may pile up in memory, contend for the GPU, or fail unpredictably.

On a client project, I built a Linux backend that generated images using the client’s LoRAs and Stable Diffusion settings, exposed through an API that handled concurrent requests. A useful way to reason about this kind of service is to put a small admission layer in front of the expensive generation call. It should cap active work, queue a bounded amount of additional work, and reject new work when the queue is full.

This post focuses on that admission layer. The example is deliberately independent of a particular web framework or Stable Diffusion library, so it can be tested with Python’s standard library.

## Why it happens

An HTTP server can accept more requests than a single GPU can usefully process at once. Request concurrency and generation concurrency are different limits. The server may handle many open connections, while the model should run only a small number of generations at a time.

A common mistake is to treat a request handler as the scheduler. If each handler directly invokes generation, every request effectively gets permission to compete for the model. Another mistake is to add an unbounded queue. That avoids immediate rejection, but turns overload into growing latency and memory use.

The service needs an explicit policy. This example uses a fixed maximum for active jobs and a separate maximum for waiting jobs. It does not perform image generation itself. The worker that consumes the admitted job can call the installed pipeline with the requested prompt, LoRA, and settings.

## The fix

Represent admission as a small state machine. Track active job IDs and queued job IDs. When a request arrives, reject duplicate IDs, admit immediately if there is capacity, otherwise queue if there is room, and reject if neither option is available.

When active work finishes, promote the next queued job. Cancellation removes a queued job without affecting active work. If an active job is cancelled, the scheduler releases its slot and promotes the next job. The actual generation worker must honor that cancellation separately if the underlying pipeline supports interruption.

The implementation uses a list for a readable queue. For very large queues, a deque would make removing a queued item more efficient, but a bounded queue should generally stay small.

## Walk through the code

The reusable core is in `solution.py`. The constructor validates limits and initializes the scheduler state:

```python
class Scheduler:
    def __init__(self, max_active, max_queued):
        self.max_active = max_active
        self.max_queued = max_queued
        self.active = set()
        self.waiting = []
```

A submit operation returns a simple status string. That makes the core easy to connect to an HTTP response: accepted active work can receive a job identifier, queued work can receive a queued response, and saturated work can map to a service-busy response.

```python
if len(self.active) < self.max_active:
    self.active.add(job_id)
    return "started"
```

If active capacity is occupied, the scheduler checks the waiting limit before appending. The queue is bounded, so the API can apply backpressure instead of accumulating arbitrary work.

Completion releases the slot and promotes one waiting job:

```python
self.active.remove(job_id)
return self._promote()
```

This core purposely leaves HTTP details, authentication, GPU setup, model loading, and prompt validation to the application. In a real API, validate inputs before submitting, associate each job with its request or owner, and keep generation execution in the worker layer.

## How to check it works

Save the code blocks as `solution.py` and `test_solution.py`, then run:

```text
python -m unittest -v
```

The tests cover immediate admission, queue promotion, queue saturation, duplicate identifiers, and cancellation. They use no GPU, network access, sleeps, or external packages. This checks the scheduling rules, not whether a particular Stable Diffusion installation or LoRA loads correctly.

When wiring this into an API, also check the boundary behavior in the web framework: map a full queue to a clear retryable response, return job IDs consistently, and ensure exceptions from generation always trigger completion or failure cleanup. A `try/finally` around the worker call is a simple way to guarantee slot release.

## When this approach is the wrong choice

This in-memory scheduler is suitable only when one process owns the model and losing queued jobs during a process restart is acceptable. It does not coordinate multiple API processes, persist jobs, or recover work after a crash. If multiple servers share a GPU pool, use a shared queue or a dedicated job system with explicit worker ownership.

It is also the wrong tool when users need durable job history, priorities, retries, or cancellation acknowledgements from the generation engine. Those requirements call for a fuller job system. The small scheduler is useful when the concrete problem is controlling how much work reaches one model process.

I write about engineering systems at [Shabeeb Hasan’s site](https://shabeeb.baydot.net). The runnable example belongs with the code notes at [engineering-notes](https://github.com/shabeebhasan/engineering-notes).

## Run it

```bash
python3 -m unittest -v
```
