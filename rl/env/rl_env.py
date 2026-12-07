import math

import numpy as np

from engine.config import SimulationStepConfig
from engine.simulation_engine import SimulationEngine
from engine.state import SimulationState
from rl.env.config import RLEnvConfig
from rl.env.state import Action, RLEnvState, StepReward


class RewardFunctionError(Exception):
    """a reward function broke the contract: changing component names or a non-finite
    value. eureka catches this and sends the message back to the llm"""


class RLEnv:
    def __init__(
        self, config: RLEnvConfig, simulation_engine: SimulationEngine
    ) -> None:
        """simulation_engine should be built from config.simulation, the reward reads
        the same parameters"""
        self._config = config

        self._simulation_engine = simulation_engine

        self._state = self._simulation_engine.reset()

        self._steps = 0

        self._action_low = -1
        self._action_high = 1

        # set on the first step and kept across episodes: one run, one set of names
        self._reward_keys: frozenset[str] | None = None

    def _get_reward(self, state: SimulationState) -> StepReward:
        upright_reward = self._config.reward.upright_weight * (
            (1 - math.cos(state.arm_angle)) / 2
        )

        rail_length = self._config.simulation.params.rail_length

        rail_centre_reward = -self._config.reward.rail_centre_weight * (
            ((state.block_position_along_rail - rail_length / 2) / (rail_length / 2))
            ** 2
        )

        z = state.angular_velocity**2 / (
            2
            * self._config.simulation.params.g
            / self._config.simulation.params.arm_length
        )

        spin_reward = -self._config.reward.spin_weight * (z / (1 + z))

        return StepReward(
            components={
                "upright": upright_reward,
                "rail_centre": rail_centre_reward,
                "spin": spin_reward,
            },
            total=upright_reward + rail_centre_reward + spin_reward,
        )

    def _check_reward(self, reward: StepReward) -> StepReward:
        """every step of a run must name the same components, since the metrics csv
        and the graph are laid out from the first step's names, and every value must
        be finite, since one nan silently poisons the learned values"""
        keys = frozenset(reward.components)

        if self._reward_keys is None:
            self._reward_keys = keys
        elif keys != self._reward_keys:
            raise RewardFunctionError(
                f"reward components changed: expected {sorted(self._reward_keys)}, "
                f"got {sorted(keys)}"
            )

        values = [reward.total, *reward.components.values()]
        if not all(math.isfinite(value) for value in values):
            raise RewardFunctionError(f"non-finite reward: {reward}")

        return reward

    def step(self, action: Action) -> RLEnvState:
        simulation_step_config = SimulationStepConfig(
            time_delta=self._config.simulation_dt,
            command=action.command,
        )

        for _ in range(self._config.substeps):
            self._state = self._simulation_engine.step(simulation_step_config)

        self._steps += 1

        return RLEnvState(
            **self._state.__dict__,
            reward=self._check_reward(self._get_reward(self._state)),
            terminated=self._config.terminate_on_fall
            and not self._state.is_bob_above_rail,
            truncated=self._steps >= self._config.max_steps,
        )

    def reset(self) -> RLEnvState:
        self._state = self._simulation_engine.reset()

        self._steps = 0

        return RLEnvState(
            **self._state.__dict__,
            reward=StepReward(),
            terminated=False,
        )

    @property
    def config(self) -> RLEnvConfig:
        return self._config

    def sample_action_space(self) -> Action:
        return Action(command=np.random.uniform(self._action_low, self._action_high))
