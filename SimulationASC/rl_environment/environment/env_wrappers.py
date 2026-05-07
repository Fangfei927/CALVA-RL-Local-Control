"""Decorator for SimulationASC environment."""

from acme import wrappers


def wrap_single_precision(environment, n_frames_to_stack: int):
  """Wraps the highpass environment to be single precision."""
  environment = wrappers.SinglePrecisionWrapper(environment)
  if n_frames_to_stack > 1:
    environment = wrappers.FrameStackingWrapper(environment, n_frames_to_stack)
  return environment
