"""Reward wrappers for the Deep Loop Shaping tutorial.

Initial version: error-only reward.
"""

import abc
import os

import dm_env
import numpy as np

from SimulationASC.rl_environment.environment import base_ascam_environment
from SimulationASC.rl_environment.environment import base_ascam_wrapper


class AbstractReward(metaclass=abc.ABCMeta):
    """Abstract class for computing rewards from a simulation record."""

    def reset(self):
        pass

    @abc.abstractmethod
    def __call__(
        self,
        current_step: int,
        record: base_ascam_environment.SimulationRecord,
    ) -> float:
        """Returns the reward for the current simulation step."""


class Wrapper(base_ascam_wrapper.BaseAscamWrapper):
    """Environment wrapper that replaces the internal reward."""

    def __init__(self, env: base_ascam_wrapper.EnvType, reward: AbstractReward):
        super().__init__(env)
        self._reward = reward

    def reset(self) -> dm_env.TimeStep:
        self._reward.reset()
        return self._env.reset()

    def step(self, action) -> dm_env.TimeStep:
        action = np.asarray(action).squeeze()
        internal_timestep = self._env.step(action)

        if internal_timestep.first():
            return internal_timestep

        reward = self._reward(self._env.episode_steps, self._env.episode_record)
        return internal_timestep._replace(reward=reward)


class TutorialReward(AbstractReward):
    """
    Tutorial reward: error-only version.

    Goal:
        keep the angular sensing signal small.

    Exercise:
        add a control-effort penalty so that the agent is rewarded for
        small error AND small actuation.
    """

    def __init__(
        self,
        output_dir: str = ".",
        warmup_steps: int = 500,
        error_scale: float = 1e-8,
        save_every: int = 5000,
    ):
        self.output_dir = output_dir
        self.warmup_steps = warmup_steps
        self.error_scale = error_scale
        self.save_every = save_every

        self.reward_error = []
        self.reward_total = []

    def reset(self):
        self.reward_error = []
        self.reward_total = []

    def __call__(
        self,
        current_step: int,
        record: base_ascam_environment.SimulationRecord,
    ) -> float:

        if current_step < self.warmup_steps:
            return 0.0

        # The controller observes the angular sensing/readout signal.
        readout = record.readout_t[current_step]

        # Scalar error metric.
        error_rms = np.sqrt(np.mean(readout**2))

        # Smooth reward: close to 1 for small error, close to 0 for large error.
        reward_error = np.exp(-(error_rms / self.error_scale) ** 2)

        # ------------------------------------------------------------
        # Exercise:
        #
        # Add a control penalty here.
        #
        # Hints:
        #   control = record.filtered_control_t[current_step]
        #   control_rms = np.sqrt(np.mean(control**2))
        #   reward_control = np.exp(-(control_rms / control_scale)**2)
        #   reward = reward_error * reward_control
        # ------------------------------------------------------------

        reward = reward_error

        self.reward_error.append(reward_error)
        self.reward_total.append(reward)

        if current_step % self.save_every == 0:
            self._save()

        return float(reward)

    def _save(self):
        os.makedirs(self.output_dir, exist_ok=True)

        np.savetxt(
            os.path.join(self.output_dir, "tutorial_reward_error.csv"),
            self.reward_error,
            delimiter=" ",
        )

        np.savetxt(
            os.path.join(self.output_dir, "tutorial_reward_total.csv"),
            self.reward_total,
            delimiter=" ",
        )