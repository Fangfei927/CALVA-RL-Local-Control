# CALVA Local Control with Reinforcement Learning

Adapting the Lightsaber simulator for CALVA mirror local control and reinforcement learning.

The CALVA mirror is a 50.8 mm-diameter fused-silica optic mounted in a holder suspended by tungsten wires. Four coil–magnet actuators control its yaw, pitch and longitudinal motion.

## Workflow

- Adapt the plant model to the measured CALVA yaw transfer function.
- Generate mirror-motion and readout noise from the measured spectra.
- Validate the closed-loop simulation against experimental data using
  the existing yaw local-control filter.
- Train and evaluate an RL controller once the simulator is validated.

## Code Origin

Adapted from Tomislav Andric's
[CERN AI for GW tutorial](https://github.com/TomislavAndric/cern-gw-rl-tutorial).

Related publication:
J. Buchli, B. Tracey, T. Andric, et al.,
*Improving cosmological reach of a gravitational wave observatory using
Deep Loop Shaping*, Science 389, 1012–1015 (2025).
[DOI: 10.1126/science.adw1291](https://doi.org/10.1126/science.adw1291)

See `LICENSE` and `CITATION.cff` for the original license and citation information.
