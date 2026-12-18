"""Run the CALVA yaw free-motion ASD test with zero coil drive."""

from pathlib import Path

from absl import app, flags

from Lightsaber_calva import generate_free_motion_from_asd, plot_free_motion_asd


flags.DEFINE_string('mirror_motion_asd', None, 'Path to the two-column mirror-motion ASD, e.g. Mirror_motion_01.')
flags.mark_flag_as_required('mirror_motion_asd')
flags.DEFINE_integer('fs', 256, 'Simulation sampling frequency [Hz].')
flags.DEFINE_integer('T_batch', 1024, 'Duration of the synthesized free-motion time series [s].')
flags.DEFINE_integer('T_fft', 64, 'Welch segment duration [s].')
flags.DEFINE_integer('noise_seed', 42, 'Random seed for the synthesized time series.')
flags.DEFINE_string('plot_dir', 'sos_plots', 'Directory for the ASD comparison plot.')

FLAGS = flags.FLAGS


def main(argv):
    del argv

    # Zero coil drive leaves only the mirror's free motion at the plant output.
    free_motion, frequency, asd = generate_free_motion_from_asd(
        FLAGS.mirror_motion_asd, FLAGS.fs, FLAGS.T_batch, seed=FLAGS.noise_seed,
    )

    output = Path(FLAGS.plot_dir) / 'mirror_motion_asd_comparison.png'
    output.parent.mkdir(parents=True, exist_ok=True)
    plot_free_motion_asd(free_motion, frequency, asd, FLAGS.fs, FLAGS.T_fft, output)
    print(f'Generated {len(free_motion):,} free-motion samples. Saved {output.resolve()}')


if __name__ == '__main__':
    app.run(main)
