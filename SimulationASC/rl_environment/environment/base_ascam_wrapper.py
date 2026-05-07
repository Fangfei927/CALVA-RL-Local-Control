from typing import Union

import dm_env

from SimulationASC.rl_environment.environment import base_ascam_environment
from SimulationASC.rl_environment.environment import scaled_stablised_ascam_environment


EnvType = Union[
    scaled_stablised_ascam_environment.ScaledStableSimulationASCEnv,
    "BaseAscamWrapper",
]


class BaseAscamWrapper(dm_env.Environment):
  """A base class for wrappers around BaseAscam."""

  def __init__(self, env: EnvType):
    self._env = env

  def step(self, action) -> dm_env.TimeStep:
    return self._env.step(action)

  def reset(self) -> dm_env.TimeStep:
    return self._env.reset()

  def observation_spec(self):
    return self._env.observation_spec()

  def action_spec(self):
    return self._env.action_spec()

  def stop(self):
    self._env.stop()

  @property
  def config(self) -> base_ascam_environment.BaseEnvConfig:
    return self._env.config

  @property
  def episode_steps(self) -> int:
    return self._env.episode_steps

  @property
  def episode_record(self) -> base_ascam_environment.SimulationRecord:
    return self._env.episode_record


BaseAscamEnv = Union[
    base_ascam_environment.BaseAscam,
    BaseAscamWrapper,
]