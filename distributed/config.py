"""Config loading for the master and worker nodes."""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class MasterConfig:
    image_dir: Path
    port: int


@dataclass(frozen=True)
class WorkerConfig:
    master_host: str # hostname / ip of master node
    master_port: int
    n_workers: int


def _read_key_values(source: Path, required: tuple[str, ...]) -> dict[str, str]:
    values: dict[str, str] = {}
    for number, line in enumerate(
        source.read_text(encoding="utf-8-sig").splitlines(), start=1
    ):
        line = line.strip()
        if not line or line.startswith("#"):
            continue

        if "=" not in line:
            raise ValueError(f"{source.name} line {number}: expected key=value")

        key, value = line.split("=", 1)
        values[key.strip()] = value.strip()

    for key in required:
        if not values.get(key):
            raise ValueError(f"{source.name}: missing '{key}'")
    return values


def _parse_port(value: str, key: str) -> int:
    port = int(value)
    
    if not 1 <= port <= 65535: # Valid TCP port numbers are 1 to 65535.
        raise ValueError(f"{key} must be between 1 and 65535, got {port}")
    return port


def load_master_config(path: str | Path = "master_config.txt") -> MasterConfig:
    source = Path(path).expanduser().resolve()
    values = _read_key_values(source, ("image_dir", "port"))

    image_dir = Path(values["image_dir"]).expanduser()

    if not image_dir.is_absolute():
        image_dir = (source.parent / image_dir).resolve()

    return MasterConfig(image_dir=image_dir, port=_parse_port(values["port"], "port"))


def load_worker_config(path: str | Path = "worker_config.txt") -> WorkerConfig:
    source = Path(path).expanduser().resolve()
    values = _read_key_values(source, ("master_host", "master_port", "n_workers"))

    n_workers = int(values["n_workers"]) # Convert to a number
    if n_workers < 1:
        raise ValueError("n_workers must be at least 1")

    return WorkerConfig(
        master_host=values["master_host"],
        master_port=_parse_port(values["master_port"], "master_port"),
        n_workers=n_workers,
    )
