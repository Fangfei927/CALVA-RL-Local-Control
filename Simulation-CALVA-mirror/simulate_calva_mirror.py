"""Run CALVA yaw response and noise simulations."""

from pathlib import Path

from absl import app, flags
import numpy as np

from Lightsaber_calva import (
    Controller, Plant, Sensors, generate_free_motion_from_asd, plot_asd_comparison,
    plot_closed_loop_asds, plot_free_motion_asd, read_asd, run_closed_loop, welch_asd,
)


flags.DEFINE_string('mirror_motion_asd', None, 'Path to the two-column mirror-motion ASD, e.g. Mirror_motion_01.')
flags.DEFINE_string('dark_noise_asd', None, 'Path to the measured laser-off dark-noise ASD.')
flags.DEFINE_string('measured_readout_asd', None, 'Path to the measured laser-on readout ASD.')
flags.DEFINE_bool('yaw_bode', False, 'Plot the fitted CALVA yaw mechanical transfer function.')
flags.DEFINE_bool('controller_bode', False, 'Plot the CALVA yaw ACL local-control filter.')
flags.DEFINE_float('controller_gain', Controller.DEFAULT_REFERENCE_GAIN, 'Controller magnitude at 10 Hz (linear units).')
flags.DEFINE_bool('closed_loop', False, 'Simulate yaw feedback and plot the QPD and coil-command ASDs.')
flags.DEFINE_enum('feedback_sign', '+1', ['+1', '-1'], 'Signed gain from controller output to coil command.')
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

    if FLAGS.closed_loop and not (FLAGS.mirror_motion_asd and FLAGS.dark_noise_asd):
        raise app.UsageError('The closed-loop test requires --mirror_motion_asd and --dark_noise_asd.')
    if FLAGS.closed_loop and FLAGS.measured_readout_asd:
        raise app.UsageError('--measured_readout_asd is for the zero-drive readout test.')
    readout_test = not FLAGS.closed_loop and bool(FLAGS.dark_noise_asd or FLAGS.measured_readout_asd)
    if readout_test and not (FLAGS.mirror_motion_asd and FLAGS.dark_noise_asd and FLAGS.measured_readout_asd):
        raise app.UsageError('The readout test requires --mirror_motion_asd, --dark_noise_asd and --measured_readout_asd.')
    if not (FLAGS.yaw_bode or FLAGS.controller_bode or FLAGS.mirror_motion_asd):
        raise app.UsageError('Choose at least one of --yaw_bode, --controller_bode and --mirror_motion_asd.')
    if bool(FLAGS.tf_magnitude) != bool(FLAGS.tf_phase) or (
        (FLAGS.tf_magnitude or FLAGS.tf_phase) and not FLAGS.yaw_bode
    ):
        raise app.UsageError('For a VPM comparison, use --yaw_bode with both --tf_magnitude and --tf_phase.')

    plot_dir = Path(FLAGS.plot_dir)
    plot_dir.mkdir(parents=True, exist_ok=True)
    if FLAGS.controller_bode or FLAGS.closed_loop:
        controller = Controller(FLAGS.fs, reference_gain=FLAGS.controller_gain)
    if FLAGS.controller_bode:
        output = plot_dir / 'calva_yaw_controller_bode.png'
        controller.plot_response(output)
        print(f'Saved yaw controller response to {output.resolve()}')
    if not (FLAGS.yaw_bode or FLAGS.mirror_motion_asd):
        return

    plant = Plant(FLAGS.fs)
    if FLAGS.yaw_bode:
        output = plot_dir / 'calva_yaw_plant_bode.png'
        plant.plot_response(output, FLAGS.tf_magnitude, FLAGS.tf_phase)
        print(f'Saved yaw plant response to {output.resolve()}')
    if not FLAGS.mirror_motion_asd:
        return

    motion_seed = FLAGS.noise_seed
    if readout_test or FLAGS.closed_loop:
        motion_seed, dark_seed = np.random.SeedSequence(FLAGS.noise_seed).spawn(2)
    free_motion, frequency, asd = generate_free_motion_from_asd(
        FLAGS.mirror_motion_asd, FLAGS.fs, FLAGS.T_batch, seed=motion_seed,
    )
    if FLAGS.closed_loop:
        sensors = Sensors(FLAGS.dark_noise_asd, FLAGS.fs, FLAGS.T_batch, seed=dark_seed)
        feedback_sign = int(FLAGS.feedback_sign)
        error, coil_command, pole_radii = run_closed_loop(
            plant, sensors, controller, free_motion, feedback_sign,
        )
        print(f'Controller gain at {controller.gain_frequency_hz:g} Hz: {controller.reference_gain:g}')
        for sign, radius in pole_radii.items():
            print(f'Feedback sign {sign:+d}: max |z pole| = {radius:.9f}')
        output = plot_dir / 'calva_yaw_closed_loop_asds.png'
        plot_closed_loop_asds(error, coil_command, FLAGS.fs, FLAGS.T_fft, output)
        print(f'Generated {len(error):,} closed-loop samples with sign {feedback_sign:+d}. Saved {output.resolve()}')
        # With feedback disabled and zero coil drive, the readout is free motion plus dark noise.
        open_readout = sensors.sample_readout(free_motion)
        open_frequency, open_asd = welch_asd(open_readout, FLAGS.fs, FLAGS.T_fft)
        measured_band = open_frequency >= frequency[0]
        comparison = plot_dir / 'calva_yaw_feedback_comparison.png'
        plot_asd_comparison(
            error, open_frequency[measured_band], open_asd[measured_band],
            FLAGS.fs, FLAGS.T_fft, comparison,
            title=f"CALVA yaw QPD readout · feedback off vs on ({FLAGS.fs} Hz sampling)",
            measured_label="Controller off · zero coil drive",
            simulated_label=f"Controller on · |C(10 Hz)| = {controller.reference_gain:g}",
        )
        print(f'Saved on/off QPD ASD comparison to {comparison.resolve()}')
        return

    plant_output = plant.propagate(np.zeros_like(free_motion), free_motion)
    if readout_test:
        sensors = Sensors(FLAGS.dark_noise_asd, FLAGS.fs, FLAGS.T_batch, seed=dark_seed)
        readout = sensors.sample_readout(plant_output)
        measured_frequency, measured_asd = read_asd(FLAGS.measured_readout_asd)
        output = plot_dir / 'calva_readout_asd_comparison.png'
        plot_asd_comparison(
            readout, measured_frequency, measured_asd, FLAGS.fs, FLAGS.T_fft, output,
            title="CALVA readout · zero coil input",
            measured_label="Measured laser-on readout ASD",
            simulated_label="Simulated readout · Welch ASD",
        )
    else:
        output = plot_dir / 'mirror_motion_asd_comparison.png'
        plot_free_motion_asd(plant_output, frequency, asd, FLAGS.fs, FLAGS.T_fft, output)
    print(f'Generated {len(plant_output):,} samples. Saved {output.resolve()}')


if __name__ == '__main__':
    app.run(main)
