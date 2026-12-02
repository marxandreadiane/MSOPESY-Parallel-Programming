"""Worker node: runs n_workers processes that each talk to the master."""

from __future__ import annotations

import multiprocessing as mp
import os
import socket
import time
import Pyro5.api
import Pyro5.errors

# MP1 code
from ocr_pipeline.ocr import check_tesseract, extract_text
from ocr_pipeline.postprocess import clean_text
from ocr_pipeline.preprocess import load_image_bytes, preprocess_image

from .config import WorkerConfig
from .protocol import STATUS_STOP, STATUS_WAIT, make_queue_uri, to_bytes

RETRY_WAIT_S = 0.5


def worker_process(master_host: str, master_port: int, worker_name: str) -> None:
    worker_id = f"{worker_name}/pid{os.getpid()}"
    check_tesseract()

    try:
        # Each process makes its own connection to the master
        with Pyro5.api.Proxy(make_queue_uri(master_host, master_port)) as queue:
            queue.register(worker_id)
            try:
                while True:
                    task = queue.get_task(worker_id)
                    if task["status"] == STATUS_STOP:
                        break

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
                    queue.submit_result(task["task_id"], task["filename"], text, elapsed_ms)
                    print(f"[{worker_id}] {task['filename']}: {text!r} ({elapsed_ms:.0f} ms)")
            finally:
                queue.unregister(worker_id)
        print(f"[{worker_id}] stopped: master says all images are done")
    except Pyro5.errors.CommunicationError as exc:
        print(f"[{worker_id}] cannot reach the master ({exc}); stopping")


# Starts n_workers processes 
def start_worker_node(config: WorkerConfig) -> None:
    hostname = socket.gethostname()

    # Crearte a process per worker then assign a unique id 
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
