from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class ProjectPaths:
    root: Path = PROJECT_ROOT
    artifacts: Path = PROJECT_ROOT / "artifacts"

    def ensure(self) -> None:
        self.artifacts.mkdir(parents=True, exist_ok=True)


PATHS = ProjectPaths()
