import csv
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

from rl.algorithms.episode import Episode


@dataclass(frozen=True)
class MetricsWriterConfig:
    file_name: str = "metrics.csv"


class MetricsWriter:
    def __init__(self, config: MetricsWriterConfig) -> None:
        self._config = config

    def _flatten(self, episode: Episode) -> dict:
        row = {"episode_number": episode.number, **asdict(episode.metrics)}

        components = row.pop("avg_reward_components")

        # prefixed so a component named e.g. "length" can't overwrite a real column
        for name, value in components.items():
            row[f"avg_reward_{name}"] = value

        return row

    @contextmanager
    def open(self, results_dir: Path) -> Generator[Callable[[Episode], None]]:
        metrics_path = results_dir / self._config.file_name

        with metrics_path.open("w", newline="") as f:
            writer: csv.DictWriter | None = None

            def write(episode: Episode) -> None:
                nonlocal writer
                row = self._flatten(episode)
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)

            yield write
