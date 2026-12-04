"""Master node: hands out images over Pyro5 and writes the results CSV."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path
import Pyro5.server

from ocr_pipeline.pipeline import list_images
from ocr_pipeline.results import Result, ResultWriter

from .config import MasterConfig
from .protocol import QUEUE_OBJECT_ID, STATUS_STOP, STATUS_TASK, STATUS_WAIT
from .task_tracker import TaskTracker

TIMEOUT_SECONDS = 3.0        # an image handed out must come back within this
SHUTDOWN_GRACE_S = 3.0       # after the last image, how long to wait for workers to leave
WORKER_DEAD_AFTER_S = 10.0   # a worker we have not heard from this long counts as dead
NO_WORKER_PATIENCE_S = 60.0  # unfinished run + no live worker for this long -> give up
WATCH_INTERVAL_S = 0.1       # how often the watcher thread checks on the run


@dataclass(frozen=True)
class RunSummary:
    done: int
    total: int
    elapsed: float | None  # first handout -> last completion; None if the run did not finish
    reassigned: int
    reason: str | None     # why the run ended early; None if every image finished

    @property
    def complete(self) -> bool:
        return self.done == self.total


@Pyro5.server.expose
class ImageQueue:
    def __init__(
        self, tracker: TaskTracker, writer: ResultWriter, wait_for: int = 0
    ) -> None:
        self._tracker = tracker
        self._writer = writer

        # Benchmark aid: hold every task until this many worker processes have
        # registered, so the timer does not start before all nodes are ready.
        self._wait_for = wait_for
        self._released = wait_for <= 0

        self._write_lock = threading.Lock()  # the CSV writer is not safe for multiple threads
        self._rows_written = 0               # protected by _write_lock

        # worker id -> last time we heard from it (time.monotonic()).
        # Every get_task call counts as a heartbeat, so a worker that is killed
        # without unregistering stops looking alive after WORKER_DEAD_AFTER_S.
        self._workers: dict[str, float] = {}
        self._workers_lock = threading.Lock()

    def _touch(self, worker_id: str) -> None:
        with self._workers_lock:
            self._workers[worker_id] = time.monotonic()

    # Called when a worker starts
    def register(self, worker_id: str) -> None:
        self._touch(worker_id)
        print(f"[master] worker joined: {worker_id}")

    # Called when a worker stops
    def unregister(self, worker_id: str) -> None:
        with self._workers_lock:
            self._workers.pop(worker_id, None)
        print(f"[master] worker left: {worker_id}")

    # Workers heard from recently (a killed worker drops out after WORKER_DEAD_AFTER_S)
    def live_workers(self) -> int:
        now = time.monotonic()
        with self._workers_lock:
            return sum(
                1 for seen in self._workers.values() if now - seen < WORKER_DEAD_AFTER_S
            )

    # Workers that never said goodbye
    def unclean_workers(self) -> list[str]:
        with self._workers_lock:
            return sorted(self._workers)

    # Rows actually written to the CSV so far
    def rows_written(self) -> int:
        with self._write_lock:
            return self._rows_written

    def get_task(self, worker_id: str) -> dict:
        self._touch(worker_id)

        if self._tracker.all_done():
            return {"status": STATUS_STOP}

        if not self._released:
            if self.live_workers() < self._wait_for:
                return {"status": STATUS_WAIT}
            self._released = True
            print(f"[master] {self._wait_for} workers ready; handing out images")

        task = self._tracker.next_task(worker_id)
        if task is None:
            return {"status": STATUS_WAIT}
        task_id, path = task

        try:
            data = path.read_bytes()
        except OSError as exc:
            # A bad file must not crash the worker that asked for it (the error
            # would be re-raised on its side). Record the image as failed so the
            # run can still finish with one row per image.
            print(f"[master] cannot read {path.name}: {exc}; recording it as failed")
            self._finish(task_id, path.name, "", 0.0)
            return {"status": STATUS_WAIT}

        return {
            "status": STATUS_TASK,
            "task_id": task_id,
            "filename": path.name,
            "image": data,
        }

    def submit_result(
        self, task_id: int, filename: str, text: str, processing_ms: float
    ) -> None:
        self._finish(task_id, filename, text, processing_ms)

    def _finish(self, task_id: int, filename: str, text: str, processing_ms: float) -> None:
        if not self._tracker.complete(task_id):
            print(f"[master] ignored late duplicate result for {filename}")
            return

        with self._write_lock:
            self._writer.write(Result(filename, text, processing_ms))
            self._rows_written += 1


def _watch(
    daemon: Pyro5.server.Daemon,
    tracker: TaskTracker,
    image_queue: ImageQueue,
    total: int,
    stop: threading.Event,
    reason: list[str],
) -> None:
    """Decide when the run is over, then stop the daemon's request loop.

    Runs in its own thread so the decision does not depend on how often Pyro
    wakes up its loop.
    """
    done_at: float | None = None
    no_worker_since: float | None = time.monotonic()  # nobody has joined yet

    while not stop.wait(WATCH_INTERVAL_S):
        now = time.monotonic()
        live = image_queue.live_workers()

        if tracker.all_done():
            if done_at is None:
                done_at = now
                print("[master] all images done")
            # Leave once every worker has gone and every row is on disk, or
            # after the grace period if some worker never will.
            everyone_left = live == 0 and image_queue.rows_written() == total
            if everyone_left or now - done_at >= SHUTDOWN_GRACE_S:
                break
            continue

        # Not finished: keep going as long as somebody can still do the work.
        if live:
            no_worker_since = None
        elif no_worker_since is None:
            no_worker_since = now
            print("[master] no live workers; waiting for one to (re)join")
        elif now - no_worker_since >= NO_WORKER_PATIENCE_S:
            reason.append(f"no live workers for {NO_WORKER_PATIENCE_S:.0f} s")
            print(f"[master] giving up: {reason[0]}")
            break
    else:
        return  # the main thread already left the loop (e.g. Ctrl-C)

    try:
        daemon.shutdown()
    except Exception as exc:  # the daemon may already be closed
        print(f"[master] shutdown note: {type(exc).__name__}: {exc}")


def run_master(
    config: MasterConfig,
    output_path: str | Path,
    timeout_s: float = TIMEOUT_SECONDS,
    wait_for: int = 0,
) -> RunSummary:
    # Find all images in the folder
    images = list_images(config.image_dir)
    if not images:
        raise ValueError(f"No images found in {config.image_dir}")
    total = len(images)

    # One tracker for all images
    tracker = TaskTracker(images, timeout_s)
    stop_watch = threading.Event()
    reason: list[str] = []  # filled in when the run ends early

    # "with" closes the CSV file when it is done writing
    with ResultWriter(output_path) as writer:
        image_queue = ImageQueue(tracker, writer, wait_for)

        with Pyro5.server.Daemon(host="0.0.0.0", port=config.port) as daemon:
            daemon.register(image_queue, objectId=QUEUE_OBJECT_ID)
            print(f"master listening on port {config.port} with {total} images")
            if wait_for > 0:
                print(f"[master] waiting for {wait_for} worker processes before starting")

            watcher = threading.Thread(
                target=_watch,
                args=(daemon, tracker, image_queue, total, stop_watch, reason),
                name="master-watch",
                daemon=True,
            )
            watcher.start()
            try:
                daemon.requestLoop()
            except KeyboardInterrupt:
                reason.append("interrupted (Ctrl-C)")
                print("[master] interrupted; closing with what we have")
            finally:
                stop_watch.set()
                watcher.join(timeout=5)

    _, _, done = tracker.counts()
    elapsed = None
    if done == total and tracker.started_at is not None and tracker.finished_at is not None:
        elapsed = tracker.finished_at - tracker.started_at

    print(f"[master] images reassigned after a worker failure: {tracker.reassigned}")
    leftover = image_queue.unclean_workers()
    if leftover:
        print(
            f"[master] {len(leftover)} worker(s) never unregistered "
            f"(presumed dead): {', '.join(leftover)}"
        )
    return RunSummary(done, total, elapsed, tracker.reassigned, reason[0] if reason else None)
