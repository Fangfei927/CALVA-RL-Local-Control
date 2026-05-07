import dataclasses
from typing import Optional

from absl import logging
import SimulationASC
from SimulationASC.rl_environment.environment import ascam_resources
import chex
import dm_env
from dm_env import specs
import numpy as np
from scipy import signal

_FLOAT_DTYPE = np.float64
_INT_DTYPE = np.int64

MEASUREMENTS_KEY = 'measurements_key'
REFERENCES_KEY = 'references_key'
FEEDFORWARD_ACTIONS_KEY = 'feed_forward_actions_key'


def measurement_key(key: str) -> str:
  return f'{MEASUREMENTS_KEY}/{key}'


def _reference_key(key: str) -> str:
  return f'{REFERENCES_KEY}/{key}'


def _feedforward_actions_key(key: str) -> str:
  return f'{FEEDFORWARD_ACTIONS_KEY}/{key}'


@dataclasses.dataclass()
class Filter:
    filter: np.ndarray
    fs: int = 256
    n_filt: int =127
    
    def measurement_band_filter_iir():
      fs = 256
      wp = [8/(fs/2), 20/(fs/2)]
      ws = [5/(fs/2), 30/(fs/2)]
      gpass = 1
      gstop = 60
      h = signal.iirdesign(wp, ws, gpass, gstop)
      print(f'IIR filter {h[0].shape}, {h[1].shape}')

      return Filter(filter=h)


ASC_NOISE = measurement_key('asc_noise_t')
BEAM_MOTION_TRUE = measurement_key('tstBS_t')
CAVITY_POWER_OBSERVED = measurement_key('cavity_power_t')
PITCH_MOTION_TRUE = measurement_key('tstP_t')
PITCH_MOTION_OBSERVED = measurement_key('readout_t')
SS_COMPENSATION = measurement_key('ss_compensation_t')
STRAIN_NOISE = measurement_key('strain_noise_t')
STRAIN_NOISE_WHITENED = measurement_key('whitened_strain_noise_t')
LAST_ACTION = measurement_key('control_t')
FILTERED_CONTROL = measurement_key('filtered_control_t')
STATE_FILTERED_CONTROL = measurement_key('state_filtered_control_t')

DATA_CONFIG = _reference_key('data_config')
PHYSICS_CONFIG = _reference_key('physics_config')
SENSING_CONFIG = _reference_key('sensing_config')
NUM_STEPS = _reference_key('num_steps')
FEED_FORWARD_ACTIONS = _feedforward_actions_key('feed_forward_actions')


@chex.dataclass
class DataConfig:
  sampling_frequency: int
  duration_batch: int
  duration_fft: int
  episode_length: int = dataclasses.field(init=False)

  def __post_init__(self):
    self.episode_length = self.sampling_frequency * self.duration_batch


@chex.dataclass
class PhysicsConfig:
  P: float       # Light power inside arm cavities [W]
  L: float       # Arm length [m]
  R_ITM: float   # Radius of input test mass [m]
  R_ETM: float   # Radius of end test mass [m]
  t_ITM: float   # Power transmission of input test mass


# pylint:disable=line-too-long
@chex.dataclass
class SensingConfig:
  noise_soft_mode: float  # Spectral density of soft-mode readout noise [rad/rtHz]
  noise_hard_mode: float  # Spectral density of hard-mode readout noise [rad/rtHz]
# pylint:enable=line-too-long


@chex.dataclass
class BaseEnvConfig:
  data_config: DataConfig
  physics_config: PhysicsConfig
  sensing_config: SensingConfig


def create_env_config(
    sampling_frequency: int = 256,
    duration_batch: int = 1024,
    duration_fft: int = 64,
    P: float = 705,
    L: float = 3994.5,
    R_ITM: float = 1934,
    R_ETM: float = 2245,
    t_ITM: float = 0.014,
    noise_hard_mode: float = 3e-14,
    noise_soft_mode: float = 1e-13,
    episode_length: Optional[int] = None,
) -> BaseEnvConfig:
  """Creates a BaseEnvConfig with defaults from Lightsaber."""
  if episode_length is not None:
    new_duration_batch = episode_length // sampling_frequency
    logging.info('Creating environment with fixed epsiode length by replacing '
                 'duration_batch with %s', new_duration_batch)
    duration_batch = new_duration_batch

  env_config = BaseEnvConfig(
      data_config=DataConfig(
          sampling_frequency=sampling_frequency,
          duration_batch=duration_batch,
          duration_fft=duration_fft),
      physics_config=PhysicsConfig(
          P=P, L=L, R_ITM=R_ITM, R_ETM=R_ETM, t_ITM=t_ITM),
      sensing_config=SensingConfig(
          noise_hard_mode=noise_hard_mode,
          noise_soft_mode=noise_soft_mode))

  return env_config


# pylint:disable=line-too-long
@chex.dataclass
class SimulationRecord:
  """A Record of a single simulation."""
  tstP_t: np.ndarray              # UNOBSERVED: pitch motion of two test masses
  tstBS_t: np.ndarray             # UNOBSERVED: beam-spot motion on two test masses
  readout_t: np.ndarray           # readout signals of soft- and hard-mode sensors
  control_t: np.ndarray           # angular-control signals fed back onto the two quad suspensions
  filtered_control_t: np.ndarray
  state_filtered_control_t: np.ndarray
  cavity_power_t: np.ndarray      # light power inside the arm cavity
  asc_noise_t: np.ndarray         # UNOBSERVED: only the ASC contribution to strain noise
  strain_noise_t: np.ndarray      # Strain noise of the GW detector
  whitened_strain_noise_t: np.ndarray   # Whitened strain noise of the GW detector for the reward function
  ss_compensation_t: np.ndarray   # Sidles-Sigg compensation signal fed back onto test mass

  DOUBLE_VALUE_SERIES = (
      'tstP_t', 'tstBS_t', 'readout_t', 'control_t', 'filtered_control_t', 'state_filtered_control_t', 'ss_compensation_t')
  SINGLE_VALUE_SERIES = ('cavity_power_t', 'asc_noise_t', 'strain_noise_t', 'whitened_strain_noise_t')
  ALL_SERIES = (
      'tstP_t', 'tstBS_t', 'readout_t', 'control_t', 'filtered_control_t', 'state_filtered_control_t', 'ss_compensation_t',
      'cavity_power_t', 'asc_noise_t', 'strain_noise_t', 'whitened_strain_noise_t')   

  def subset(self, start: int, end: int):
    return SimulationRecord(
        tstP_t=self.tstP_t[start:end, :],
        tstBS_t=self.tstBS_t[start:end, :],
        readout_t=self.readout_t[start:end, :],
        control_t=self.control_t[start:end, :],
        filtered_control_t=self.filtered_control_t[start:end, :],
        state_filtered_control_t=self.state_filtered_control_t[start:end, :, :],
        cavity_power_t=self.cavity_power_t[start:end, :],
        asc_noise_t=self.asc_noise_t[start:end, :],
        strain_noise_t=self.strain_noise_t[start:end, :],
        whitened_strain_noise_t=self.whitened_strain_noise_t[start:end, :],
        ss_compensation_t=self.ss_compensation_t[start:end, :],
    )


# pylint:enable=line-too-long


def create_new_record(
    num_steps: int,
) -> SimulationRecord:
  """Create a blank record for an episode.

  Args:
    num_steps: the number of steps.

  Returns:
    An empty SimulationRecord
  """
  record = SimulationRecord(
      tstP_t=np.zeros((num_steps, 2), dtype=_FLOAT_DTYPE),
      tstBS_t=np.zeros((num_steps, 2), dtype=_FLOAT_DTYPE),
      readout_t=np.zeros((num_steps, 2), dtype=_FLOAT_DTYPE),
      control_t=np.zeros((num_steps, 2), dtype=_FLOAT_DTYPE),
      filtered_control_t=np.zeros((num_steps, 2), dtype=_FLOAT_DTYPE),
      state_filtered_control_t=np.zeros((num_steps, 2, 10), dtype=_FLOAT_DTYPE),
      cavity_power_t=np.zeros((num_steps, 1), dtype=_FLOAT_DTYPE),
      asc_noise_t=np.zeros((num_steps, 1), dtype=_FLOAT_DTYPE),
      strain_noise_t=np.zeros((num_steps, 1), dtype=_FLOAT_DTYPE),
      whitened_strain_noise_t=np.zeros((num_steps, 1), dtype=_FLOAT_DTYPE),
      ss_compensation_t=np.zeros((num_steps, 2), dtype=_FLOAT_DTYPE),
  )
  return record


class BaseAscam(dm_env.Environment):
  """Wrapper around the Lightsaber class.

  A base environment as close to the original simulator as possible. Reward is
  simply -state^{2} and runs between (-1, 0]. |state| >= 1 cause
  the episode to be terminated early. Units are all real units.
  """

  def __init__(
      self,
      config: Optional[BaseEnvConfig] = None,
      seed: int = 317070,
  ):
    # The code below is from simulate.py.
    self._rng = np.random.RandomState(seed=seed)
    self._config = config if config is not None else create_env_config()

    self._ctl_mb_filters = [Filter.measurement_band_filter_iir(),
                            Filter.measurement_band_filter_iir()]

    self._ctl_mb_filters_z = [signal.lfilter_zi(*self._ctl_mb_filters[0].filter),
                              signal.lfilter_zi(*self._ctl_mb_filters[1].filter)]

    self._asc_plant = SimulationASC.Plant(
        physics=self._config.physics_config,
        data=self._config.data_config,
        plot_dir=None,
        noise_files=ascam_resources.noise_files,
        reference_data_file=ascam_resources.reference_data_file,
        transfer_files=ascam_resources.transfer_files,
        seed=seed,
    )
    self._asc_sensor = SimulationASC.Sensors(
        sensing=self._config.sensing_config,
        data=self._config.data_config,
        physics=self._config.physics_config,
        seed=seed)

    self._asc_ss_compensation = SimulationASC.SS_compensation(
        data=self._config.data_config,
        physics=self._config.physics_config,
        asc_plant=self._asc_plant,
        plot_dir=None)

    self._asc_postprocessing = SimulationASC.Postprocessing(
        data=self._config.data_config)

    #self._asc_filterIIR = SimulationASC.FilterIIR(
     #   data=self._config.data_config)

    self._steps = -1
    self._record = create_new_record(self._config.data_config.episode_length)

  def reset(self):
    self._asc_plant.reset_counters()
    # Along with resetting the counter, we also need to re-generate the noise.
    self._asc_plant.create_tst_noise_from_top(plot_dir=None)
    self._record = create_new_record(self._config.data_config.episode_length)

    # Following the convention in Lightsaber, step t=1 is the first step we
    # record an observation for.
    self._steps = 1

    self._ctl_mb_filters_z = [signal.lfilter_zi(*self._ctl_mb_filters[0].filter),
                              signal.lfilter_zi(*self._ctl_mb_filters[1].filter)]

    # Take a single step to get initial position and cavity power.
    action = self._record.control_t[self._steps-1]
    ss_compensation = self._record.ss_compensation_t[self._steps - 1]

    (pitch, beam_spot, cavity_power, asc_noise,
     strain_noise) = self._asc_plant.propagate(
         pum_input_signal=-action, SS_comp=ss_compensation)
    """(pitch, beam_spot, cavity_power, asc_noise,
     strain_noise) = self._asc_plant.propagate(SS_comp=ss_compensation)"""
    observed_pitch = self._asc_sensor.sample_readout(input_signal_s=pitch)
    ss_compensation = self._asc_ss_compensation.sample_compensation(
        asc_plant=self._asc_plant, input_signal=observed_pitch)
    #filtered_control, state_filtered_control = self._asc_filterIIR.sample(input_signal=action)
    whitened_strain_noise = self._asc_postprocessing.sample(
        strain_noise=strain_noise)

    self._record.tstP_t[self._steps] = pitch
    self._record.tstBS_t[self._steps] = beam_spot
    self._record.cavity_power_t[self._steps] = cavity_power
    self._record.readout_t[self._steps] = observed_pitch
    self._record.asc_noise_t[self._steps] = asc_noise
    self._record.strain_noise_t[self._steps] = strain_noise
    self._record.whitened_strain_noise_t[self._steps] = whitened_strain_noise
    self._record.ss_compensation_t[self._steps] = ss_compensation

    measurements = {
        measurement_key(series): getattr(self._record, series)[self._steps]
        for series in SimulationRecord.ALL_SERIES
    }
    references = {
        DATA_CONFIG:
            np.asarray(dataclasses.astuple(self._config.data_config)),
        PHYSICS_CONFIG:
            np.asarray(dataclasses.astuple(self._config.physics_config)),
        SENSING_CONFIG:
            np.asarray(dataclasses.astuple(self._config.sensing_config)),
        NUM_STEPS:
            np.array([self._steps], dtype=_INT_DTYPE)
    }
    ff_actions = {FEED_FORWARD_ACTIONS: np.zeros((1,))}
    observation = {**measurements, **references, **ff_actions}
    return dm_env.restart(observation)

  def step(self, action):
    if self._steps < 0:
      return self.reset()

    input_signal = - action
    ss_compensation = self._record.ss_compensation_t[self._steps - 1]
    ctf1, self._ctl_mb_filters_z[0] = signal.lfilter(*self._ctl_mb_filters[0].filter,
          [self._record.control_t[self._steps - 1, 0]],
          zi = self._ctl_mb_filters_z[0])
    ctf2, self._ctl_mb_filters_z[1] = signal.lfilter(*self._ctl_mb_filters[1].filter,
          [self._record.control_t[self._steps - 1, 1]],
          zi = self._ctl_mb_filters_z[1])

    (pitch, beam_spot, cavity_power, asc_noise,
     strain_noise) = self._asc_plant.propagate(
         pum_input_signal=input_signal, SS_comp=ss_compensation)
    """(pitch, beam_spot, cavity_power, asc_noise,
     strain_noise) = self._asc_plant.propagate(SS_comp=ss_compensation)"""
    observed_pitch = self._asc_sensor.sample_readout(input_signal_s=pitch)
    ss_compensation = self._asc_ss_compensation.sample_compensation(
        asc_plant=self._asc_plant, input_signal=observed_pitch)
    #filtered_control, state_filtered_control = self._asc_filterIIR.sample(input_signal=input_signal)
    whitened_strain_noise = self._asc_postprocessing.sample(
        strain_noise=strain_noise)
    self._steps += 1

    # Create observation.
    measurements = {
        LAST_ACTION: action,
        FILTERED_CONTROL: np.concatenate([ctf1, ctf2]),
        STATE_FILTERED_CONTROL: np.stack(self._ctl_mb_filters_z),
        PITCH_MOTION_TRUE: pitch,
        BEAM_MOTION_TRUE: beam_spot,
        CAVITY_POWER_OBSERVED: np.array([cavity_power]),
        PITCH_MOTION_OBSERVED: observed_pitch,
        ASC_NOISE: np.array([asc_noise]),
        STRAIN_NOISE: np.array([strain_noise]),
        STRAIN_NOISE_WHITENED: np.array([whitened_strain_noise]),
        SS_COMPENSATION: ss_compensation,
    }

    references = {
        DATA_CONFIG:
            np.asarray(
                dataclasses.astuple(self._config.data_config),
                dtype=_INT_DTYPE),
        PHYSICS_CONFIG:
            np.asarray(dataclasses.astuple(self._config.physics_config)),
        SENSING_CONFIG:
            np.asarray(dataclasses.astuple(self._config.sensing_config)),
        NUM_STEPS:
            np.array([self._steps], dtype=_INT_DTYPE),
    }

    ff_actions = {FEED_FORWARD_ACTIONS: np.zeros((1,))}
    observation = {**measurements, **references, **ff_actions}

    # Add reward.
    reward = -np.mean(observed_pitch ** 2)

    # Terminate if unstable.
    if np.any(np.abs(pitch)) > 1:
      logging.warn(
          'Terminating b/c diverging time series at %d%%',
          np.round(100.*self._steps/self._config.data_config.episode_length)
      )
      return dm_env.termination(reward, observation)

    # The plant generates batches of noise samples. Once we reach the end of
    # these samples, the environment needs to be reset to generate more.
    if self._asc_plant.ti == self._asc_plant.tst_noise_t.shape[1] - 1:
      self._steps = -1  # Set to -1 to trigger reset on next step.
      return dm_env.truncation(reward, observation)

    # Update internal record.
    self._record.control_t[self._steps-1] = action
    self._record.filtered_control_t[self._steps-1] = np.concatenate([ctf1, ctf2])
    self._record.state_filtered_control_t[self._steps-1] = np.stack(self._ctl_mb_filters_z)
    self._record.tstP_t[self._steps] = pitch
    self._record.tstBS_t[self._steps] = beam_spot
    self._record.cavity_power_t[self._steps] = cavity_power
    self._record.readout_t[self._steps] = observed_pitch
    self._record.asc_noise_t[self._steps] = asc_noise
    self._record.strain_noise_t[self._steps] = strain_noise
    self._record.whitened_strain_noise_t[self._steps] = whitened_strain_noise
    self._record.ss_compensation_t[self._steps] = ss_compensation

    return dm_env.transition(reward, observation)

  def observation_spec(self):
    # Construct a spec for the simulation record fields.
    observation_specs = {}
    measurement_specs = {}
    references_specs = {}
    ff_actions_specs = {}
    record = create_new_record(1)
    for series in SimulationRecord.ALL_SERIES:
      attr = getattr(record, series)
      measurement_specs[measurement_key(series)] = specs.Array(
          shape=tuple(attr.shape[1:]),
          dtype=attr.dtype,
          name=measurement_key(series),
      )
    references_specs[DATA_CONFIG] = specs.Array(
        shape=(4,),
        dtype=_INT_DTYPE,
        name=DATA_CONFIG,
    )
    references_specs[PHYSICS_CONFIG] = specs.Array(
        shape=(5,),
        dtype=_FLOAT_DTYPE,
        name=PHYSICS_CONFIG,
    )
    references_specs[SENSING_CONFIG] = specs.Array(
        shape=(2,),
        dtype=_FLOAT_DTYPE,
        name=SENSING_CONFIG,
    )
    references_specs[NUM_STEPS] = specs.Array(
        shape=(1,),
        dtype=_INT_DTYPE,
        name=NUM_STEPS,
    )
    ff_actions_specs[FEED_FORWARD_ACTIONS] = specs.Array(
        shape=(1,),
        dtype=_FLOAT_DTYPE,
        name=FEED_FORWARD_ACTIONS,
    )
    observation_specs = {
        **measurement_specs,
        **references_specs,
        **ff_actions_specs
    }
    return observation_specs

  def action_spec(self):
    return specs.BoundedArray(
        shape=(2,),
        dtype=_FLOAT_DTYPE,
        minimum=[-1.],
        maximum=[1.],
        name='control',
    )

  def stop(self):
    """Stops the environment."""
    pass

  @property
  def config(self) -> BaseEnvConfig:
    return self._config

  @property
  def simulation_steps(self) -> int:
    return self._steps

  @property
  def full_simulation_record(self) -> SimulationRecord:
    return self._record
