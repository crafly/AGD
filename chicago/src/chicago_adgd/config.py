from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class RunConfig:
    root: Path
    values: dict[str, Any]

    def path(self, key: str) -> Path:
        return self.root / self.values["paths"][key]

    @property
    def categories(self) -> list[str]:
        return list(self.values["project"]["categories"])


def load_config(path: str | Path) -> RunConfig:
    import yaml

    path = Path(path).resolve()
    with path.open("r", encoding="utf-8") as stream:
        values = yaml.safe_load(stream)
    return RunConfig(root=path.parent.parent, values=values)


def ensure_directories(cfg: RunConfig) -> None:
    for key in ("raw", "interim", "processed", "results"):
        cfg.path(key).mkdir(parents=True, exist_ok=True)
