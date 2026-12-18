"""Plot the CALVA yaw plant response and run the zero-drive free-motion test."""

from pathlib import Path

from absl import app, flags
import numpy as np

from Lightsaber_calva import Plant, generate_free_motion_from_asd, plot_free_motion_asd


flags.DEFINE_string('mirror_motion_asd', None, 'Path to the two-column mirror-motion ASD, e.g. Mirror_motion_01.')
flags.DEFINE_bool('yaw_bode', False, 'Plot the fitted CALVA yaw mechanical transfer function.')
flags.DEFINE_string('tf_magnitude', None, 'Optional VPM file of frequency and linear magnitude.')
flags.DEFINE_string('tf_phase', None, 'Optional VPM file of frequency and phase in radians.')
flags.DEFINE_integer('fs', 256, 'Simulation sampling frequency [Hz].')
flags.DEFINE_integer('T_batch', 1024, 'Duration of the synthesized free-motion time series [s].')
flags.DEFINE_integer('T_fft', 64, 'Welch segment duration [s].')
flags.DEFINE_integer('noise_seed', 42, 'Random seed for the synthesized time series.')
flags.DEFINE_string('plot_dir', 'sos_plots', 'Directory for the ASD comparison plot.')

FLAGS = flags.FLAGS


def main(argv):
    del argv

    if not FLAGS.yaw_bode and not FLAGS.mirror_motion_asd:
        raise app.UsageError('Choose --yaw_bode, --mirror_motion_asd, or both.')
    if bool(FLAGS.tf_magnitude) != bool(FLAGS.tf_phase) or (
        (FLAGS.tf_magnitude or FLAGS.tf_phase) and not FLAGS.yaw_bode
    ):
        raise app.UsageError('For a VPM comparison, use --yaw_bode with both --tf_magnitude and --tf_phase.')

    plant = Plant(FLAGS.fs)
    plot_dir = Path(FLAGS.plot_dir)
    plot_dir.mkdir(parents=True, exist_ok=True)
    if FLAGS.yaw_bode:
        output = plot_dir / 'calva_yaw_plant_bode.png'
        plant.plot_response(output, FLAGS.tf_magnitude, FLAGS.tf_phase)
        print(f'Saved yaw plant response to {output.resolve()}')
    if not FLAGS.mirror_motion_asd:
        return

    free_motion, frequency, asd = generate_free_motion_from_asd(
        FLAGS.mirror_motion_asd, FLAGS.fs, FLAGS.T_batch, seed=FLAGS.noise_seed,
    )
    plant_output = plant.propagate(np.zeros_like(free_motion), free_motion)
    output = plot_dir / 'mirror_motion_asd_comparison.png'
    plot_free_motion_asd(plant_output, frequency, asd, FLAGS.fs, FLAGS.T_fft, output)
    print(f'Generated {len(free_motion):,} free-motion samples. Saved {output.resolve()}')


if __name__ == '__main__':
    app.run(main)
