"""Config loading for the master and worker nodes.

TODO:
- MasterConfig dataclass: image_dir (Path), port (int).
- WorkerConfig dataclass: master_host (str), master_port (int), n_workers (int).
- load_master_config(path="master_config.txt") -> MasterConfig
- load_worker_config(path="worker_config.txt") -> WorkerConfig
- Same key=value parsing and validation style as ocr_pipeline/config.py
  (yung reject missing/unknown keys, non-positive ints, missing image_dir).
"""
