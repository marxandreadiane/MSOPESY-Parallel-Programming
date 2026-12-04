"""Worker node: runs n_workers processes that each talk to the master."""

from __future__ import annotations

import multiprocessing as mp
import os
import socket
import time
import Pyro5.api
import Pyro5.errors

# MP1 code
from ocr_pipeline.ocr import OcrError, check_tesseract, extract_text
from ocr_pipeline.postprocess import clean_text
from ocr_pipeline.preprocess import load_image_bytes, preprocess_image

from .config import WorkerConfig
from .protocol import STATUS_STOP, STATUS_WAIT, make_queue_uri, to_bytes

RETRY_WAIT_S = 0.3          # idle wait when the master has no task for us
CALL_TIMEOUT_S = 10.0       # one remote call must be answered within this
MAX_OUTAGE_S = 20.0         # keep retrying this long when the master is unreachable
RECONNECT_WAIT_S = 1.0      # pause between retries during an outage
MAX_CONSECUTIVE_ERRORS = 5  # master keeps answering get_task with errors -> stop


def _call(queue, method: str, *args):
    """Call a remote method. On network trouble, reconnect and retry for MAX_OUTAGE_S.

    Retrying is safe: submit_result is idempotent on the master (duplicates are
    ignored), and a lost get_task reply just means the image times out and is
    reassigned.
    """
    first_failure = None
    while True:
        try:
            return getattr(queue, method)(*args)
        except Pyro5.errors.CommunicationError:
            now = time.monotonic()
            if first_failure is None:
                first_failure = now
            if now - first_failure >= MAX_OUTAGE_S:
                raise
            queue._pyroRelease()  # drop the broken connection; the next call reconnects
            time.sleep(RECONNECT_WAIT_S)


def _leave(queue, worker_id: str) -> None:
    # Best effort: if the master is already gone there is nobody to tell.
    try:
        queue.unregister(worker_id)
    except (Pyro5.errors.PyroError, OSError):
        pass


def _work_loop(queue, worker_id: str) -> None:
    errors = 0
    while True:
        try:
            task = _call(queue, "get_task", worker_id)
        except Pyro5.errors.CommunicationError:
            raise  # master unreachable for too long: handled by the caller
        except Exception as exc:  # an error raised on the master's side
            errors += 1
            print(f"[{worker_id}] get_task failed ({errors}/{MAX_CONSECUTIVE_ERRORS}): "
                  f"{type(exc).__name__}: {exc}")
            if errors >= MAX_CONSECUTIVE_ERRORS:
                print(f"[{worker_id}] too many errors from the master; stopping")
                return
            time.sleep(RETRY_WAIT_S)
            continue
        errors = 0

        if task["status"] == STATUS_STOP:
            return

        if task["status"] == STATUS_WAIT:
            time.sleep(RETRY_WAIT_S)
            continue

        started = time.perf_counter()
        try:
            # Turn the received data back into bytes, then into a Pillow image
            image = load_image_bytes(to_bytes(task["image"]))

            # actual OCR (preprocess, Tesseract, clean up)
            text = clean_text(extract_text(preprocess_image(image)))
        except Exception as exc:
            print(f"[{worker_id}] warn: {task['filename']}: {type(exc).__name__}: {exc}")
            text = ""

        elapsed_ms = (time.perf_counter() - started) * 1000.0

        # marks the image done
        try:
            _call(queue, "submit_result", task["task_id"], task["filename"], text, elapsed_ms)
        except Pyro5.errors.CommunicationError:
            raise
        except Exception as exc:
            # The master will time this image out and hand it to someone else.
            print(f"[{worker_id}] could not submit {task['filename']}: "
                  f"{type(exc).__name__}: {exc}")
            continue
        print(f"[{worker_id}] {task['filename']}: {text!r} ({elapsed_ms:.0f} ms)")


def worker_process(master_host: str, master_port: int, worker_name: str) -> None:
    worker_id = f"{worker_name}/pid{os.getpid()}"

    try:
        check_tesseract()
    except OcrError as exc:
        print(f"[{worker_id}] {exc} This worker cannot run; the others are unaffected.")
        return

    try:
        # Each process makes its own connection to the master
        with Pyro5.api.Proxy(make_queue_uri(master_host, master_port)) as queue:
            queue._pyroTimeout = CALL_TIMEOUT_S
            _call(queue, "register", worker_id)
            try:
                _work_loop(queue, worker_id)
            finally:
                _leave(queue, worker_id)
        print(f"[{worker_id}] stopped")
    except Pyro5.errors.CommunicationError as exc:
        print(f"[{worker_id}] cannot reach the master ({exc}); stopping")
    except KeyboardInterrupt:
        print(f"[{worker_id}] interrupted; stopping")


# Starts n_workers processes
def start_worker_node(config: WorkerConfig) -> None:
    hostname = socket.gethostname()

    # Create a process per worker then assign a unique id
    processes = [
        mp.Process(
            target=worker_process,
            args=(config.master_host, config.master_port, f"{hostname}-{i}"),
            name=f"ocr-{i}",
        )
        for i in range(1, config.n_workers + 1)
    ]

    for process in processes:
        process.start()

    for process in processes:
        process.join()

    crashed = [p.name for p in processes if p.exitcode not in (0, None)]
    if crashed:
        print(f"[{hostname}] worker process(es) exited abnormally: {', '.join(crashed)}")
