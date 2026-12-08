from abc import ABC, abstractmethod
from dataclasses import dataclass
import math

from engine.state import SimulationState
from rl.env.config import RLEnvConfig
from rl.env.state import Action, StepReward


@dataclass(frozen=True)
class RewardConfig:
    upright_weight: float = 1.0
    rail_centre_weight: float = 0.1
    spin_weight: float = 0.1


DEFAULT_REWARD_CONFIG = RewardConfig()


class RewardProviderInterface(ABC):
    def __init__(self, config: RLEnvConfig) -> None:
        self._config = config

    @abstractmethod
    def get_reward(
        self, previous_state: SimulationState, action: Action, state: SimulationState
    ) -> StepReward:
        """the reward for one env step: the agent was in previous_state, took action,
        and the physics moved it to state"""
        raise NotImplementedError


class DefaultRewardProvider(RewardProviderInterface):
    def __init__(
        self, config: RLEnvConfig, reward_config: RewardConfig = DEFAULT_REWARD_CONFIG
    ):
        super().__init__(config)
        self._reward_config = reward_config

    def get_reward(
        self, previous_state: SimulationState, action: Action, state: SimulationState
    ) -> StepReward:
        upright_reward = self._reward_config.upright_weight * (
            (1 - math.cos(state.arm_angle)) / 2
        )

        rail_length = self._config.simulation.params.rail_length

        rail_centre_reward = -self._reward_config.rail_centre_weight * (
            ((state.block_position_along_rail - rail_length / 2) / (rail_length / 2))
            ** 2
        )

        z = state.angular_velocity**2 / (
            2
            * self._config.simulation.params.g
            / self._config.simulation.params.arm_length
        )

        spin_reward = -self._reward_config.spin_weight * (z / (1 + z))

        return StepReward(
            components={
                "upright": upright_reward,
                "rail_centre": rail_centre_reward,
                "spin": spin_reward,
            },
            total=upright_reward + rail_centre_reward + spin_reward,
        )
