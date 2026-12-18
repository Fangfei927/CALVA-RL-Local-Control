"""Runner for the CALVA adaptation of Lightsaber."""

import json
import time
from pathlib import Path

from absl import app
from absl import flags
import numpy as np
from Lightsaber_calva import (
    Controller,
    FilterLP,
    Plant,
    Postprocessing,
    Sensors,
    closed_loop_run,
    generate_free_motion_from_asd,
    open_loop_run,
    plot_free_motion_asd,
)

flags.DEFINE_integer('fs', 256, 'Sampling frequency [Hz]')
flags.DEFINE_integer('T_batch', 1024, 'Duration of time-series of input noises [s]')
flags.DEFINE_integer('T_fft', 64, 'Duration of FFT segment for plots [s]')
# Plant parameters.
flags.DEFINE_float('P', 705, 'Input power to the arm cavities [W]')  # 705, 200
flags.DEFINE_float('L', 3994.5, 'Arm length [m]')
flags.DEFINE_float('R_ITM', 1934, 'Radius of input test mass [m]')
flags.DEFINE_float('R_ETM', 2245, 'Radius of end test mass [m]')
flags.DEFINE_float('t_ITM', 0.014, 'Power transmission of input test mass')
# Sensor
flags.DEFINE_float('n_hard', 3e-14, 'Spectral density of hard-mode readout noise [rad/rtHz]')
flags.DEFINE_float('n_soft', 1e-13, 'Spectral density of soft-mode readout noise [rad/rtHz]')
# Low-pass filter
flags.DEFINE_float('f_pass', 10, 'Edge of the pass band [Hz]')
flags.DEFINE_float('f_stop', 30, 'Edge of the stop band [Hz]')
flags.DEFINE_float('min_att', 20, 'Minimum attenuation [dB] in stop band of low-pass filter')
# parameters to scale the input noises
flags.DEFINE_float('scale_ITM_ISI_L', 1, 'Parameter to scale seismic noise input for ITM ISI L')
flags.DEFINE_float('scale_ETM_ISI_L', 1, 'Parameter to scale seismic noise input for ETM ISI L')
flags.DEFINE_float('scale_OSEM_L', 1, 'Parameter to scale damping loop noise OSEM L')
flags.DEFINE_float('scale_OSEM_P', 1, 'Parameter to scale damping loop noise OSEM P')
flags.DEFINE_float('scale_RIN', 1, 'Parameter to scale relative input power fluctations')

flags.DEFINE_string('plot_dir', 'sos_plots', 'Directory to save plots in.')
flags.DEFINE_string('mirror_motion_asd', None, 'Two-column ASD file for the single-channel zero-drive test.')
flags.DEFINE_integer('noise_seed', 42, 'Random seed for the single-channel mirror-motion test.')

FLAGS = flags.FLAGS

def main(argv):
    del argv  # Unused.

    plot_dir = FLAGS.plot_dir

    if FLAGS.mirror_motion_asd:
        # With zero coil input, the plant output is the free-motion disturbance.
        free_motion, frequency, asd = generate_free_motion_from_asd(
            FLAGS.mirror_motion_asd, FLAGS.fs, FLAGS.T_batch, seed=FLAGS.noise_seed,
        )
        output = Path(plot_dir) / "mirror_motion_asd_comparison.png"
        output.parent.mkdir(parents=True, exist_ok=True)
        plot_free_motion_asd(free_motion, frequency, asd, FLAGS.fs, FLAGS.T_fft, output)
        print(f"Generated {len(free_motion):,} free-motion samples. Saved {output.resolve()}")
        return

    data = {'sampling_frequency': FLAGS.fs, 'duration_batch': FLAGS.T_batch, 'duration_fft': FLAGS.T_fft}
    physics = {'P': FLAGS.P, 'L': FLAGS.L, 'R_ITM': FLAGS.R_ITM, 'R_ETM': FLAGS.R_ETM, 't_ITM': FLAGS.t_ITM}
    sensing = {'noise_hard_mode': FLAGS.n_hard, 'noise_soft_mode': FLAGS.n_soft}
    low_pass = {'pass-band_edge': FLAGS.f_pass, 'stop-band_edge': FLAGS.f_stop, 'minimum_attenuation': FLAGS.min_att}
    parameters = {'scale_ITM_ISI_L': FLAGS.scale_ITM_ISI_L, 'scale_ETM_ISI_L': FLAGS.scale_ETM_ISI_L, 'scale_OSEM_L': FLAGS.scale_OSEM_L, 'scale_OSEM_P': FLAGS.scale_OSEM_P, 'scale_RIN': FLAGS.scale_RIN}
    print(json.dumps(FLAGS.flag_values_dict(), indent=2))

    noise_files = ['noise_inputs/ITM_O3.csv', 'noise_inputs/ETM_O3.csv', 'noise_inputs/n_osem_L.txt', 'noise_inputs/n_osem_P.txt',
                   'noise_inputs/O3_power_psd.csv']
    transfer_files = ['transfer_functions/tf_topL_2_tstP.txt', 'transfer_functions/tf_topL_2_tstP.txt', 'transfer_functions/tf_topNL_2_tstP.txt', 'transfer_functions/tf_topNP_2_tstP.txt']
    reference_data_file = 'noise_inputs/aicReferenceData_Aplus.txt'

    plot_dir = FLAGS.plot_dir

    asc_plant = Plant(physics, data, parameters, plot_dir=None, noise_files=noise_files, reference_data_file=reference_data_file, transfer_files=transfer_files)
    asc_sensors = Sensors(sensing, physics, data)
    asc_controller = Controller(data, physics, plot_dir=plot_dir)
    low_pass_filter = FilterLP(data, low_pass)
    postprocessing = Postprocessing(data)

    sim_open_loop = False
    sim_closed_loop = True

    # open-loop simulation
    if sim_open_loop:
        open_loop_run(asc_plant, asc_sensors, asc_controller, low_pass_filter, data, plot_dir)

    # closed-loop simulation
    if sim_closed_loop:
        closed_loop_run(asc_plant, asc_sensors, asc_controller, postprocessing, data, plot_dir)


if __name__ == '__main__':
    start_time = time.time()
    app.run(main)
    print("--- %s seconds ---" % np.round(time.time() - start_time))
