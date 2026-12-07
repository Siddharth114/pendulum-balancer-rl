from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.typing import RcKeyType

from rl.algorithms.episode import Episode, EpisodeMetrics

STYLE_OVERRIDES: dict[RcKeyType, Any] = {
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlelocation": "left",
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "legend.frameon": False,
    "legend.fontsize": 8,
}

COLORS = {
    "metric": "#2a78d6",  # the panel's main quantity
    "command_change": "#eb6834",
    "total": "#52514e",
    "reference": "#9a9a94",
}


@dataclass(frozen=True)
class GrapherConfig:
    trend_window_fraction: float = 0.05  # fraction of the run for moving average
    dpi: int = 150


# graphs are a 2x2 layout:
# top left - longest balance per episode
# top right - total reward per episode
# bottom left - per step reward, split by term
# bottom right - command and command change per episode


class Grapher:
    def __init__(self, config: GrapherConfig) -> None:
        self._config = config

    def _trend_window(self, num_episodes: int) -> int:
        return max(1, round(num_episodes * self._config.trend_window_fraction))

    def _smooth(self, values: list[float]) -> np.ndarray:
        """trailing moving average that starts at the first episode, averaging
        whatever is available until the window fills up"""
        window = self._trend_window(len(values))
        cumulative = np.concatenate(([0.0], np.cumsum(values)))

        end = np.arange(1, len(values) + 1)
        start = np.maximum(0, end - window)

        return (cumulative[end] - cumulative[start]) / (end - start)

    def _plot_raw_and_trend(
        self,
        axes: Axes,
        episodes: list[int],
        values: list[float],
        color: str,
        label: str | None = None,
    ) -> None:
        """faint dot per episode, bold moving average on top"""
        axes.scatter(episodes, values, s=8, alpha=0.35, color=color, linewidths=0)
        axes.plot(episodes, self._smooth(values), color=color, linewidth=2, label=label)

    def _balance_graph(
        self, episodes: list[int], metrics: list[EpisodeMetrics], axes: Axes, trend: str
    ):
        self._plot_raw_and_trend(
            axes,
            episodes,
            [m.longest_balance for m in metrics],
            COLORS["metric"],
        )

        axes.set_title(f"Longest balance{trend}")
        axes.set_ylabel("steps")
        axes.set_ylim(bottom=0)

    def _reward_graph(
        self, episodes: list[int], metrics: list[EpisodeMetrics], axes: Axes, trend: str
    ):
        # no fixed ceiling: a reward function's best return isn't known ahead of
        # time, so the axis fits whatever returns the run produced
        self._plot_raw_and_trend(
            axes, episodes, [m.total_reward for m in metrics], COLORS["metric"]
        )

        axes.set_title(f"Return per episode{trend}")
        axes.set_ylabel("reward")

    def _per_step_reward_graph(
        self, episodes: list[int], metrics: list[EpisodeMetrics], axes: Axes
    ):
        axes.axhline(0, color=COLORS["reference"], linewidth=1)

        # one line per term the reward function names, coloured by matplotlib's own
        # cycle in the order the reward lists them, so any reward draws without setup
        for name in metrics[0].avg_reward_components:
            axes.plot(
                episodes,
                self._smooth([m.avg_reward_components[name] for m in metrics]),
                linewidth=1.25,
                label=name.replace("_", " ").capitalize(),
            )

        axes.plot(
            episodes,
            self._smooth([m.avg_total_reward for m in metrics]),
            color=COLORS["total"],
            linewidth=2.25,
            label="Total",
        )

        axes.set_title("Reward per step, by term")
        axes.set_xlabel("Episode")
        axes.set_ylabel("reward / step")
        axes.legend(loc="best")

    def _command_graph(
        self, episodes: list[int], metrics: list[EpisodeMetrics], axes: Axes
    ):
        self._plot_raw_and_trend(
            axes,
            episodes,
            [m.avg_command for m in metrics],
            COLORS["metric"],
            label="|command|",
        )
        self._plot_raw_and_trend(
            axes,
            episodes,
            [m.avg_command_change for m in metrics],
            COLORS["command_change"],
            label="|command change|",
        )

        axes.set_title("Control effort")
        axes.set_xlabel("Episode")
        axes.set_ylabel("mean per step")
        axes.set_ylim(bottom=0)
        axes.legend(loc="best")

    @contextmanager
    def open(self, filename: Path, title: str) -> Generator[Callable[[Episode], None]]:
        """collects each episode's metrics (a few numbers, never the recording) and
        plots them on exit, also on ctrl-c so a cut-short run still gets its graph"""
        episodes: list[int] = []
        metrics: list[EpisodeMetrics] = []

        def write(episode: Episode) -> None:
            episodes.append(episode.number)
            metrics.append(episode.metrics)

        try:
            yield write
        finally:
            if episodes:
                self._plot(episodes, metrics, filename, title)

    def _plot(
        self,
        episodes: list[int],
        metrics: list[EpisodeMetrics],
        filename: Path,
        title: str,
    ) -> None:
        window = self._trend_window(len(episodes))
        # title suffix, empty when the run is too short to smooth
        trend = f" · {window}-ep avg" if window > 1 else ""

        with sns.axes_style("whitegrid"), plt.rc_context(STYLE_OVERRIDES):
            fig, axes = plt.subplots(
                2,
                2,
                figsize=(14, 10),
                sharex=True,
                layout=ConstrainedLayoutEngine(
                    w_pad=0.3, h_pad=0.3, wspace=0.08, hspace=0.12
                ),
            )

            self._balance_graph(episodes, metrics, axes[0, 0], trend)
            self._reward_graph(episodes, metrics, axes[0, 1], trend)
            self._per_step_reward_graph(episodes, metrics, axes[1, 0])
            self._command_graph(episodes, metrics, axes[1, 1])

            fig.suptitle(title, fontsize=13, fontweight="bold")

            fig.savefig(
                filename, dpi=self._config.dpi, bbox_inches="tight", pad_inches=0.4
            )
            plt.close(fig)
