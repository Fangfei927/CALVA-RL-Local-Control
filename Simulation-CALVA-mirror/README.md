# CALVA Mirror Simulation

This simulator is based on Lightsaber and is being simplified and adapted
for the CALVA mirror yaw local-control loop, using the measured plant
response and noise spectra.

## Contents

- `Lightsaber_calva.py`: CALVA simulator adapted from `classical/Lightsaber.py`.
- `simulate_calva_mirror.py`: Simulation runner adapted from `classical/simulate.py`.
- `noise_inputs/`: Measured mirror-motion and readout-noise spectram.
