"""Load and expose the YAML config as a simple namespace."""
from __future__ import annotations

from pathlib import Path
import yaml


class Config:
    def __init__(self, data: dict, root: Path):
        self._data = data
        self.root = root

    def __getitem__(self, key):
        return self._data[key]

    def get(self, key, default=None):
        return self._data.get(key, default)

    def path(self, key: str) -> Path:
        """Resolve a path from the `paths` block relative to repo root."""
        return (self.root / self._data["paths"][key]).resolve()


def load_config(path: str | Path = "config.yaml") -> Config:
    path = Path(path).resolve()
    with open(path) as f:
        data = yaml.safe_load(f)
    return Config(data, root=path.parent)
