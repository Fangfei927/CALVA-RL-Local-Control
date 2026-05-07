"""Helper function for making the local tutorial environment."""

import os
from typing import Optional

import dm_env
import numpy as np

from SimulationASC.rl_environment.environment import base_ascam_environment
from SimulationASC.rl_environment.environment import env_wrappers
from SimulationASC.rl_environment.environment import reward_wrappers
from SimulationASC.rl_environment.environment import scaled_stablised_ascam_environment


DEFAULT_T_FFT = 64
DEFAULT_FS = 256
DEFAULT_LONG_T = 1024
DEFAULT_SHORT_T = 128


def make_environment(
        evaluation: bool = False,
        residual_actions: bool = False,
        action_scale: float = 1e-7,
        t_batch: int = DEFAULT_LONG_T,
        t_batch_eval: int = DEFAULT_LONG_T,
        attenuation: Optional[float] = None,
        pass_band_edge: float = 10.0,
        n_frames_to_stack: int = 1,
        seed: int = 317070,
        reward: Optional[reward_wrappers.AbstractReward] = None,
    ) -> dm_env.Environment:
  """Creates the complete local ASC tutorial environment.

  Stack:
    raw Lightsaber simulator
      -> scaled/stabilized RL environment
      -> reward wrapper
      -> float32 conversion + frame stacking
      -> action-shape fix
  """

  if attenuation is None:
    filter_config = None
  else:
    filter_config = scaled_stablised_ascam_environment.create_filter_config(
        f_pass=pass_band_edge,
        min_att=attenuation)

  base_env_config = base_ascam_environment.create_env_config(
      duration_batch=t_batch_eval if evaluation else t_batch)

  environment = scaled_stablised_ascam_environment.ScaledStableSimulationASCEnv(
      seed=seed,
      residual_actions=residual_actions,
      action_scale=action_scale,
      base_env_config=base_env_config,
      filter_config=filter_config,
      output_dir=os.environ.get("OUTPUT_DIR", "results/tutorial_run"),
  )

  if reward is None:
    reward = reward_wrappers.TutorialReward(
        output_dir=os.environ.get("OUTPUT_DIR", "results/tutorial_run"))

  environment = reward_wrappers.Wrapper(environment, reward)

  environment = env_wrappers.wrap_single_precision(
      environment,
      n_frames_to_stack)

  original_step = environment.step

  def wrapped_step(action):
    action = np.asarray(action)
    if action.ndim == 2:
      action = action[0]
    return original_step(action)

  environment.step = wrapped_step

  return environment