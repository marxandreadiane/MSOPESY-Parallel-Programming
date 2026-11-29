"""Distributed OCR pipeline (CSC611M Machine Project 2).

Extends the MP1 parallel pipeline (ocr_pipeline/) into one master node and
two or more worker nodes that talk only over the network.

Modules:
    config        - load master_config.txt / worker_config.txt
    protocol      - message format and socket send/recv helpers
    task_tracker  - pending / in-progress / completed state on the master
    master        - master node: image queue, result collection, CSV writer
    worker        - worker node: N processes that fetch, OCR, and return

Reuse from ocr_pipeline/: preprocess, ocr, postprocess, results, accuracy.
"""
