import os  # Make sure this is at the top of the file

import copy
from typing import Mapping, Optional, Tuple, Union

import SimulationASC
from SimulationASC.rl_environment.environment import base_ascam_environment
import chex
import dm_env
from dm_env import specs
import numpy as np

_FLOAT_DTYPE = np.float64
CONTROLLER_ACTION = base_ascam_environment.measurement_key("controller_action")
CONTROLLER_STATE = base_ascam_environment.measurement_key("controller_state")

Action = np.ndarray
Observation = Mapping[str, np.ndarray]


def obs_to_controller_input(obs: Observation) -> np.ndarray:
  return obs[base_ascam_environment.PITCH_MOTION_OBSERVED]


class WrappedController(SimulationASC.Controller):
  """Wrapper around controller with a reset method."""

  def reset(self):
    self.last_controller_input = np.zeros_like(
        self.last_controller_input, dtype=_FLOAT_DTYPE)
    self.controller_state_soft = np.zeros_like(
        self.controller_state_soft, dtype=_FLOAT_DTYPE)
    self.controller_state_hard = np.zeros_like(
        self.controller_state_hard, dtype=_FLOAT_DTYPE)


  @property
  def controller_state(self) -> np.ndarray:
    # Keep different modes separate as they will be scaled differently.
    hard_size = len(self.controller_state_hard)
    soft_size = len(self.controller_state_soft)
    size = max(hard_size, soft_size)
    output = np.zeros((size, 2))
    output[:soft_size, 0] = self.controller_state_soft
    output[:hard_size, 1] = self.controller_state_hard
    return output

class _Filter(SimulationASC.FilterLP):
  """Wrapper around LP filter with reset method."""

  def reset(self):
    self.last_low_pass_input = np.zeros_like(self.last_low_pass_input)
    self.low_pass_state = np.zeros_like(self.low_pass_state)


@chex.dataclass
class FilterConfig:
  """Lowpass Filter config."""
  f_pass: float   # Edge of the pass band [Hz]
  f_stop: float   # Edge of the stop band [Hz]
  min_att: float  # Minimum attenuation [dB] in stop band of low-pass filter

  def todict(self):
    # We need to rename some variables to non-dataclass compatible format.
    output = dict()
    output["pass-band_edge"] = self.f_pass
    output["stop-band_edge"] = self.f_stop
    output["minimum_attenuation"] = self.min_att
    return output


def create_filter_config(
    f_pass: float = 10.0,
    f_stop: float = 30.0,
    min_att: float = 20.0,
) -> FilterConfig:
  return FilterConfig(f_pass=f_pass, f_stop=f_stop, min_att=min_att)


class ScaledStableSimulationASCEnv(dm_env.Environment):
  """Wrapper around base_ascam_environment.

  An environment that wraps base_ascam_environment that runs the linear
  controller from SimulationASC over the top to stabilise the system. This can either be
  run continuously, or turned off after a fixed number of steps. In cases
  where both the linear controller and the agent are active, the two signals
  will be added together.

  On reset, the base environment is run for `num_steps_stabilise` steps using
  only the linear controller to stabilise the system.

  The env also rescales the control and observations to roughly Gaussian normal
  based on the closed loop behavior of the linear controller. Actions are scaled
  back to the original scale before being passed to the base environment.
  Rewards are scaled by observation_scale^{-2}.

  Note that because of the initial stabilisation, resetting the environment is
  an expensive operation.
  """

  def __init__(self,
               residual_actions: bool = False,
               num_steps_stabilise: int = int(5e2),
               action_scale: float = 1e-7,
               filtered_action_scale: float = 1e-8,
               filtered_state_scale: float = 1e-5,
               asc_noise_scale: float = 1e-16,
               beam_motion_scale: Tuple[float, float] = (1e-5, 1e-5),
               cavity_power_scale: float = 200_000,
               pitch_scale: Tuple[float, float] = (1e-8, 1e-8),
               readout_scale: Tuple[float, float] = (1e-8, 2e-10),
               ss_comp_scale: Tuple[float, float] = (1e-8, 1e-8),
               strain_noise_scale: float = 1e-16,
               whitened_noise_scale: float = 1e-23,
               base_env_config: base_ascam_environment
               .BaseEnvConfig = base_ascam_environment.create_env_config(),
               filter_config: Optional[FilterConfig] = 20.,
               seed: int = 317070,
               output_dir: str = "."):
    """Creates a ScaledStableSimulationASCEnv."""
    self.output_dir = output_dir

    if num_steps_stabilise >= base_env_config.data_config.episode_length:
      raise ValueError("Warning: with the current settings the environment will"
                       "never stabilise. The max episode length is "
                       f"{base_env_config.data_config.episode_length} which is "
                       "greater than num_steps_stabilise")

    self._residual_actions = residual_actions
    self._num_steps_stabilise = num_steps_stabilise
    self._action_scale = action_scale
    self._filtered_action_scale = filtered_action_scale
    self._filtered_state_scale = filtered_state_scale
    self._asc_noise_scale = asc_noise_scale
    self._beam_motion_scale = beam_motion_scale
    self._cavity_power_scale = cavity_power_scale
    self._pitch_scale = pitch_scale
    self._readout_scale = readout_scale
    self._ss_comp_scale = ss_comp_scale
    self._strain_noise_scale = strain_noise_scale
    self._whitened_noise_scale = whitened_noise_scale

    # Note: previous_controller_output is the output the controller is going to
    # take on the next step, based on the current intputs.
    self._next_controller_output = None
    self._steps = 0

    env = base_ascam_environment.BaseAscam(config=base_env_config, seed=seed)
    self._env = env

    self._controller = WrappedController(
        data=base_env_config.data_config,
        physics=base_env_config.physics_config,
        plot_dir=None)

    if filter_config is None:
      self._output_filter = None
    else:
      self._output_filter = _Filter(
          data=base_env_config.data_config, low_pass=filter_config.todict())

  def _stabilise(self, initial_timestep: dm_env.TimeStep) -> dm_env.TimeStep:
    """Run the internal environment forward by num_steps_stabilise."""

    # Run for a fixed number of steps using only the linear controller
    timestep = initial_timestep
    for _ in range(self._num_steps_stabilise):
      controller_output = self._controller.sample_feedback(
          obs_to_controller_input(timestep.observation))
      timestep = self._env.step(controller_output)

    self._next_controller_output = self._controller.sample_feedback(
        obs_to_controller_input(timestep.observation))

    # Ensure the timestep returned looks like a StepType.FIRST.
    timestep = timestep._replace(
        step_type=dm_env.StepType.FIRST,
        reward=None,
        discount=None)

    return self._internal_to_external_timestep(timestep)

  def _internal_to_external_timestep(
      self,
      timestep: dm_env.TimeStep,
  ) -> dm_env.TimeStep:
    """Convert base environment timestep to scaled version."""
    obs = copy.deepcopy(timestep.observation)
    obs[base_ascam_environment.ASC_NOISE] /= self._asc_noise_scale
    obs[base_ascam_environment.BEAM_MOTION_TRUE] /= self._beam_motion_scale
    obs[base_ascam_environment
        .CAVITY_POWER_OBSERVED] /= self._cavity_power_scale
    obs[base_ascam_environment.PITCH_MOTION_TRUE] /= self._pitch_scale
    obs[base_ascam_environment.PITCH_MOTION_OBSERVED] /= self._readout_scale
    obs[base_ascam_environment.SS_COMPENSATION] /= self._ss_comp_scale
    obs[base_ascam_environment.STRAIN_NOISE] /= self._strain_noise_scale
    obs[base_ascam_environment
        .STRAIN_NOISE_WHITENED] /= self._whitened_noise_scale
    obs[base_ascam_environment
        .FILTERED_CONTROL] /= self._filtered_action_scale
    obs[base_ascam_environment
        .STATE_FILTERED_CONTROL] /= self._filtered_state_scale
    obs[CONTROLLER_STATE] = self._controller.controller_state / self._pitch_scale
    obs[CONTROLLER_ACTION] = self._next_controller_output / self._action_scale

    reward = timestep.reward
    if reward is not None:
      reward = -obs[base_ascam_environment.PITCH_MOTION_OBSERVED]**2
      reward = np.mean(reward)
      reward = np.clip(2 + reward, a_min=0., a_max=None)

    return timestep._replace(observation=obs, reward=reward)

  def _external_to_internal_action(self, action: Action) -> Action:
    return action * self._action_scale

  def reset(self) -> dm_env.TimeStep:
    # Reset controller state.
    self._steps = 0
    self._controller.reset()
    if self._output_filter is not None:
      self._output_filter.reset()
    # Stabilise.
    self.rl_agent_itm = []
    self.rl_agent_etm = []
    self.lin_cont_itm = []
    self.lin_cont_etm = []
    self.total_action_itm = []
    self.total_action_etm = []
    return self._stabilise(self._env.reset())

  def step(self, action) -> dm_env.TimeStep:
    """Steps the environment."""
    if self._next_controller_output is None:
      return self.reset()
    self._steps += 1

    internal_action = self._external_to_internal_action(action)
    
    self.rl_agent_itm.append(internal_action[0])
    self.rl_agent_etm.append(internal_action[1])
    self.lin_cont_itm.append(self._next_controller_output[0])
    self.lin_cont_etm.append(self._next_controller_output[1])

    if self._residual_actions:
      internal_action += self._next_controller_output

    self.total_action_itm.append(internal_action[0])
    self.total_action_etm.append(internal_action[1])

    if self._output_filter is not None:
      internal_action = self._output_filter.sample(internal_action)

    timestep = self._env.step(internal_action)
    
    if int(self.episode_steps) % 10000 == 0:
    	print(int(self.episode_steps))

    if timestep.last():
        rl_actions = np.array(self.rl_agent_itm + self.rl_agent_etm)
        if len(rl_actions) > 0:
            # Action saturation — how often agent hits the ±1 boundary
            normalized = np.array(self.rl_agent_itm + self.rl_agent_etm) / self._action_scale
            saturation = np.mean(np.abs(normalized) > 0.95)
            action_rms = np.sqrt(np.mean(np.array(self.rl_agent_itm)**2 + 
                                          np.array(self.rl_agent_etm)**2))
            lin_rms = np.sqrt(np.mean(np.array(self.lin_cont_itm)**2 + 
                                      np.array(self.lin_cont_etm)**2))
            print(f"\n[ENV] Episode end diagnostics:")
            print(f"  Action scale:         {self._action_scale:.2e}")
            print(f"  RL action RMS:        {action_rms:.3e} Nm")
            print(f"  Classical ctrl RMS:   {lin_rms:.3e} Nm")
            print(f"  RL vs classical:      {action_rms/lin_rms:.3f}x  "
                  f"({'WAY TOO SMALL' if action_rms/lin_rms < 0.001 else 'WAY TOO LARGE' if action_rms/lin_rms > 100 else 'reasonable range'})")
            print(f"  Saturation fraction:  {saturation:.3f}")
            print(f"  Residual actions:     {self._residual_actions}")
            if self._residual_actions:
                total_rms = np.sqrt(np.mean(np.array(self.total_action_itm)**2 + 
                                            np.array(self.total_action_etm)**2))
                print(f"  Total action RMS:     {total_rms:.3e} Nm  "
                      f"(RL + classical combined)")
            else:
                print(f"  Total action RMS:     {action_rms:.3e} Nm  "
                      f"(RL only, classical not fed back)")
            print()


    if timestep.first():
      return self._stabilise(timestep)

    self._next_controller_output = self._controller.sample_feedback(
        obs_to_controller_input(timestep.observation))

    return self._internal_to_external_timestep(timestep)

  def observation_spec(
      self) -> Mapping[str, Union[specs.Array, Mapping[str, specs.Array]]]:
    """Returns the observation spec of the environment."""
    obs_specs = self._env.observation_spec()
    example_state = self._controller.controller_state
    example_action = self._controller.last_controller_input
    obs_specs[CONTROLLER_STATE] = specs.Array(
        shape=example_state.shape,
        dtype=example_state.dtype,
        name=CONTROLLER_STATE,
    )
    obs_specs[CONTROLLER_ACTION] = specs.Array(
        shape=example_action.shape,
        dtype=example_action.dtype,
        name=CONTROLLER_ACTION,
    )
    return obs_specs

  def action_spec(self):
    return self._env.action_spec()

  def stop(self):
    self._env.stop()

  @property
  def config(self) -> base_ascam_environment.BaseEnvConfig:
    return self._env.config

  @property
  def episode_steps(self) -> int:
    return self._steps

  @property
  def episode_record(self) -> base_ascam_environment.SimulationRecord:
    r = self._env.full_simulation_record
    return r.subset(self._num_steps_stabilise,
                    self._num_steps_stabilise + self._steps + 1)
