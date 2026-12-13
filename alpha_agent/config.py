from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SP500_HISTORY_URL = (
    "https://raw.githubusercontent.com/fja05680/sp500/master/"
    "S%26P%20500%20Historical%20Components%20%26%20Changes%20(Updated).csv"
)
YAHOO_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"


@dataclass(frozen=True)
class ProjectPaths:
    root: Path = PROJECT_ROOT
    raw: Path = PROJECT_ROOT / "data" / "raw"
    processed: Path = PROJECT_ROOT / "data" / "processed"
    artifacts: Path = PROJECT_ROOT / "artifacts"

    def ensure(self) -> None:
        for path in (self.raw, self.processed, self.artifacts):
            path.mkdir(parents=True, exist_ok=True)


PATHS = ProjectPaths()
