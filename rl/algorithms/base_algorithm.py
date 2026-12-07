from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Callable
from typing import ClassVar

from engine.state import SimulationState
from rl.algorithms.episode import Episode, EpisodeMetrics, EpisodeRecording
from rl.env.config import RLEnvConfig
from rl.env.rl_env import RLEnv
from rl.env.state import Action


class BaseAlgorithm(ABC):
    registry: ClassVar[dict[str, type[BaseAlgorithm]]] = {}
    cli_name: ClassVar[str]

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        BaseAlgorithm.registry[cls.cli_name] = cls

    def __init__(self, env: RLEnv) -> None:
        self._env = env
        self._on_episode: Callable[[Episode], None] | None = None
        super().__init__()

    @property
    def env_config(self) -> RLEnvConfig:
        return self._env.config

    @abstractmethod
    def action(self, state: SimulationState) -> Action:
        raise NotImplementedError

    def set_on_episode(self, callback: Callable[[Episode], None]) -> None:
        self._on_episode = callback

    @abstractmethod
    def _update(
        self,
        current_state: SimulationState,
        action_taken: Action,
        new_state: SimulationState,
        reward: float,
        terminated: bool,
    ) -> None:
        raise NotImplementedError()

    def _run_episode(self, episode_number: int) -> Episode:
        total_reward = 0
        episode_length = 0
        streak = 0
        best = 0
        state = self._env.reset()

        component_totals: defaultdict[str, float] = defaultdict(float)

        total_command = 0
        prev_command = None
        total_command_change = 0

        states = [state.to_simulation_state()]
        actions = []

        while True:
            episode_length += 1

            action = self.action(state.to_simulation_state())

            state = self._env.step(action)

            if state.is_bob_above_rail:
                streak += 1
                best = max(best, streak)
            else:
                streak = 0

            step_reward = state.reward

            total_reward += step_reward.total

            for name, value in step_reward.components.items():
                component_totals[name] += value

            states.append(state.to_simulation_state())
            actions.append(action)

            total_command += abs(action.command)
            if prev_command is not None:
                total_command_change += abs(action.command - prev_command)
            prev_command = action.command

            # hook to update q table
            self._update(
                current_state=states[-2],
                action_taken=actions[-1],
                new_state=states[-1],
                reward=step_reward.total,
                terminated=state.terminated,
            )

            if state.terminated or state.truncated:
                break

        avg_total_reward = total_reward / episode_length
        avg_reward_components = {
            name: total / episode_length for name, total in component_totals.items()
        }
        avg_command = total_command / episode_length
        avg_command_change = total_command_change / max(episode_length - 1, 1)

        episode = Episode(
            number=episode_number,
            metrics=EpisodeMetrics(
                length=episode_length,
                longest_balance=best,
                total_reward=total_reward,
                avg_total_reward=avg_total_reward,
                avg_reward_components=avg_reward_components,
                avg_command=avg_command,
                avg_command_change=avg_command_change,
            ),
            recording=EpisodeRecording(
                states=states,
                actions=actions,
                terminated=state.terminated,
            ),
        )

        if self._on_episode is not None:
            self._on_episode(episode)

        return episode

    @abstractmethod
    def train(self, num_episodes: int) -> None:
        raise NotImplementedError

    @abstractmethod
    def name(self) -> str:
        raise NotImplementedError
