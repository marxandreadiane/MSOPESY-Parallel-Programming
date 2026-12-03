"""Master-side task state: pending, in progress, completed."""

from __future__ import annotations

import threading
import time
from collections import deque
from pathlib import Path


class TaskTracker:
    # Every image gets a task id: its position in the list (0, 1, 2, ...)
    def __init__(self, images: list[Path], timeout_s: float) -> None:
        self._images = list(images)
        self._timeout_s = timeout_s
        self._pending: deque[int] = deque(range(len(self._images)))
        # task id -> (worker that has it, time when it times out)
        self._in_progress: dict[int, tuple[str, float]] = {}
        self._done: set[int] = set()
        
        self.reassigned = 0 # How many times an image had to be taken back from a worker

        self.started_at: float | None = None # first image handed out
        self.finished_at: float | None = None # last image completed

        self._lock = threading.Lock()

    # Returns (task id, image path), or None if nothing is pending
    def next_task(self, worker_id: str) -> tuple[int, Path] | None:
        with self._lock:
            self._requeue_expired()

            if not self._pending:
                return None

            task_id = self._pending.popleft()
            self._in_progress[task_id] = (worker_id, time.monotonic() + self._timeout_s)

            # Start the clock on the very first image handed out
            if self.started_at is None:
                self.started_at = time.perf_counter()

            return task_id, self._images[task_id]

    # Called when a worker sends back the result for a task
    def complete(self, task_id: int) -> bool:
        with self._lock:
            if task_id in self._done:
                return False # the image was already done ( duplicate so ignore it)
            
            self._in_progress.pop(task_id, None)

            # in case a worker finishes after its image was put back in the queue
            if task_id in self._pending:
                self._pending.remove(task_id)

            self._done.add(task_id)

            # Stop the clock the moment the last image is completed.
            if len(self._done) == len(self._images):
                self.finished_at = time.perf_counter()
            return True # this is the first result for that image (write it to the CSV)

    # True if all images are done
    def all_done(self) -> bool:
        with self._lock:
            return len(self._done) == len(self._images)

    # Progress counts for display
    def counts(self) -> tuple[int, int, int]:
        with self._lock:
            return len(self._pending), len(self._in_progress), len(self._done)

    # Puts unfinised (expired) tasks back into the pending queue
    def _requeue_expired(self) -> None:
        now = time.monotonic()
        # list(...) makes a copy so we can delete from the dict while looping
        for task_id, (worker_id, deadline) in list(self._in_progress.items()):
            if now >= deadline:
                del self._in_progress[task_id]

                self._pending.appendleft(task_id) # append at the front
                self.reassigned += 1
                print(
                    f"[master] {self._images[task_id].name} timed out on "
                    f"{worker_id}; reassigning"
                )
