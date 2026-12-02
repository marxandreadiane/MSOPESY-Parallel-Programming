"""Entry point for a worker node. Run one per worker machine/container.

Usage:
    python worker.py
"""

from distributed.config import load_worker_config
from distributed.worker import start_worker_node


def main() -> int:
    config = load_worker_config("worker_config.txt")

    print("=== Distributed OCR: worker node ===")
    print(f"master:    {config.master_host}:{config.master_port}")
    print(f"processes: {config.n_workers}")

    start_worker_node(config)

    print("worker node finished")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
