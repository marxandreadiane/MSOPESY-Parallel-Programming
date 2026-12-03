"""Master node: hands out images over Pyro5 and writes the results CSV."""

from __future__ import annotations

import threading
import time
from pathlib import Path
import Pyro5.server

from ocr_pipeline.pipeline import list_images
from ocr_pipeline.results import Result, ResultWriter

from .config import MasterConfig
from .protocol import QUEUE_OBJECT_ID, STATUS_STOP, STATUS_TASK, STATUS_WAIT
from .task_tracker import TaskTracker

TIMEOUT_SECONDS = 3.0
SHUTDOWN_GRACE_S = 3.0

@Pyro5.server.expose
class ImageQueue:
    def __init__(self, tracker: TaskTracker, writer: ResultWriter) -> None:
        self._tracker = tracker
        self._writer = writer

        self._write_lock = threading.Lock() # since our prev writer is not safe for multiple threads

        self._workers: set[str] = set() # ids of registered workers
        self._workers_lock = threading.Lock()

    # Called when a worker starts
    def register(self, worker_id: str) -> None:
        with self._workers_lock:
            self._workers.add(worker_id)
        print(f"[master] worker joined: {worker_id}")

    # Called when a worker stops
    def unregister(self, worker_id: str) -> None:
        with self._workers_lock:
            self._workers.discard(worker_id)
        print(f"[master] worker left: {worker_id}")

    # How many workers have not stopped yet
    def active_workers(self) -> int:
        with self._workers_lock:
            return len(self._workers)

    def get_task(self, worker_id: str) -> dict:
        if self._tracker.all_done():
            return {"status": STATUS_STOP}

        task = self._tracker.next_task(worker_id)
        if task is None:
            return {"status": STATUS_WAIT}
        task_id, path = task

        return {
            "status": STATUS_TASK,
            "task_id": task_id,
            "filename": path.name,
            "image": path.read_bytes(),
        }

    def submit_result(
        self, task_id: int, filename: str, text: str, processing_ms: float
    ) -> None:
        if not self._tracker.complete(task_id):
            print(f"[master] ignored late duplicate result for {filename}")
            return

        with self._write_lock:
            self._writer.write(Result(filename, text, processing_ms))


def run_master(
    config: MasterConfig, output_path: str | Path, timeout_s: float = TIMEOUT_SECONDS
) -> float:
    # Find all images in the folder
    images = list_images(config.image_dir)
    if not images:
        raise ValueError(f"No images found in {config.image_dir}")

    # One tracker for all images
    tracker = TaskTracker(images, timeout_s)

    # "with" closes the CSV file when it is done writing
    with ResultWriter(output_path) as writer:
        image_queue = ImageQueue(tracker, writer)

        with Pyro5.server.Daemon(host="0.0.0.0", port=config.port) as daemon:
            daemon.register(image_queue, objectId=QUEUE_OBJECT_ID)
            print(f"master listening on port {config.port} with {len(images)} images")

            done_at: float | None = None

            def keep_serving() -> bool:
                nonlocal done_at
                if not tracker.all_done():
                    return True
                
                if done_at is None:
                    done_at = time.perf_counter()
                    print("[master] all images done")

                return ( # loop until no more active workers or past the "grace" period na
                    image_queue.active_workers() > 0
                    and time.perf_counter() - done_at < SHUTDOWN_GRACE_S
                )

            daemon.requestLoop(loopCondition=keep_serving)

    elapsed = tracker.finished_at - tracker.started_at
    print(f"[master] images reassigned after a worker failure: {tracker.reassigned}")
    if image_queue.active_workers():
        print(f"[master] stopped without a goodbye from {image_queue.active_workers()} worker(s)")
    return elapsed
