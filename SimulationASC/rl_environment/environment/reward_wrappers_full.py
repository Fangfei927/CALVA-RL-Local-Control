"""Reward wrappers for the Deep Loop Shaping tutorial.

Solution version: error + control reward.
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
    Tutorial reward: error + control version.

    Goal:
        keep the angular sensing signal small,
        while avoiding excessive actuation.

    This is the simplest Deep Loop Shaping objective:
        small error AND small control.
    """

    def __init__(
        self,
        output_dir: str = ".",
        warmup_steps: int = 500,
        error_scale: float = 1e-8,
        control_scale: float = 1e-8,
        save_every: int = 5000,
    ):
        self.output_dir = output_dir
        self.warmup_steps = warmup_steps
        self.error_scale = error_scale
        self.control_scale = control_scale
        self.save_every = save_every

        self.reward_error = []
        self.reward_control = []
        self.reward_total = []

    def reset(self):
        self.reward_error = []
        self.reward_control = []
        self.reward_total = []

    def __call__(
        self,
        current_step: int,
        record: base_ascam_environment.SimulationRecord,
    ) -> float:

        if current_step < self.warmup_steps:
            return 0.0

        # Angular sensing/readout signal.
        readout = record.readout_t[current_step]

        # Filtered control signal.
        # This is the signal we penalize to discourage noisy actuation.
        control = record.filtered_control_t[current_step]

        error_rms = np.sqrt(np.mean(readout**2))
        control_rms = np.sqrt(np.mean(control**2))

        reward_error = np.exp(-(error_rms / self.error_scale) ** 2)
        reward_control = np.exp(-(control_rms / self.control_scale) ** 2)

        # Soft logical AND:
        # reward is high only when both error and control are acceptable.
        reward = reward_error * reward_control

        self.reward_error.append(reward_error)
        self.reward_control.append(reward_control)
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
            os.path.join(self.output_dir, "tutorial_reward_control.csv"),
            self.reward_control,
            delimiter=" ",
        )

        np.savetxt(
            os.path.join(self.output_dir, "tutorial_reward_total.csv"),
            self.reward_total,
            delimiter=" ",
        )