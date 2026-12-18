"""Mechanical plant, noise synthesis, and spectral diagnostics for CALVA yaw.

Adapted from Lightsaber by Tomislav Andric and Jan Harms, with contributions
from Rana Adhikari and Hang Yu.
"""

import matplotlib.pyplot as plt
import numpy as np
import scipy.signal as signal


def faster_sosfilt(sos, x, zi):
    """Copy inputs and go directly to the cython implementation."""
    x_shape = x.shape
    zi_shape = zi.shape
    x_dtype = x.dtype
    x = np.array([x], order='C', dtype=np.float64)
    zi = np.array([zi], order='C')
    signal._sosfilt._sosfilt(sos, x, zi)  # modifies inputs in place
    x.shape = x_shape
    zi.shape = zi_shape
    return (x.astype(x_dtype), zi)

def plot_psd(timeseries, T_fft, fs, ylabel='Spectrum [Hz$^{-1/2}$]', filename=None):
    n_fft = T_fft*fs
    window = signal.kaiser(n_fft, beta=35)  # note that beta>35 does not give you more sidelobe suppression
    ff, psd = signal.welch(timeseries, fs=fs, window=window, nperseg=n_fft, noverlap=n_fft//2)

    rms = np.sqrt(1./T_fft*np.sum(psd))

    plt.figure()
    plt.loglog(ff, np.sqrt(psd), label='rms = {:5.2e}'.format(rms))
    plt.xlim(0.1, 100)
    plt.xlabel('Frequency [Hz]')
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid(True, which='both')
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()


def read_asd(asd_file):
    """Read a two-column spectrum of frequency [Hz] and one-sided ASD [V/sqrt(Hz)]."""
    table = np.loadtxt(asd_file, ndmin=2)
    if table.shape[1] != 2 or len(table) < 2 or not np.isfinite(table).all():
        raise ValueError(f"{asd_file}: expected at least two rows of finite frequency and ASD pairs")
    frequency, asd = table.T
    if frequency[0] < 0 or np.any(np.diff(frequency) <= 0) or np.any(asd < 0):
        raise ValueError(f"{asd_file}: frequencies must increase from a nonnegative value and ASD must be nonnegative")
    return frequency, asd


def generate_noise_from_asd(asd_file, fs, duration, seed=None):
    """Generate a zero-mean noise time series [V] from a one-sided ASD."""
    frequency, asd = read_asd(asd_file)
    sample_count = fs * duration
    if fs <= 0 or sample_count < 2:
        raise ValueError("The sampling frequency must be positive and the batch must have at least two samples")

    fft_frequency = np.fft.rfftfreq(sample_count, d=1 / fs)
    target_asd = np.interp(fft_frequency, frequency, asd, left=0.0, right=0.0)
    rng = np.random.default_rng(seed)
    # Match the one-sided PSD under NumPy's inverse FFT normalization.
    scale = np.sqrt(fs * sample_count)
    coefficients = 0.5 * scale * target_asd * (
        rng.standard_normal(fft_frequency.size) + 1j * rng.standard_normal(fft_frequency.size)
    )
    coefficients[0] = 0.0
    if sample_count % 2 == 0:
        # The Nyquist bin is real and is counted once in a one-sided spectrum.
        coefficients[-1] = scale * target_asd[-1] * rng.standard_normal()
    noise = np.fft.irfft(coefficients, n=sample_count)
    return noise, frequency, asd


generate_free_motion_from_asd = generate_noise_from_asd


def plot_free_motion_asd(free_motion, frequency, asd, fs, fft_duration, output):
    """Compare the synthesized readout-equivalent motion with the measured ASD."""
    plot_asd_comparison(
        free_motion, frequency, asd, fs, fft_duration, output,
        title="CALVA single-channel mirror motion · zero coil input",
        measured_label="Measured mirror-motion ASD",
        simulated_label="Synthesized time series · Welch ASD",
    )


def welch_asd(timeseries, fs, fft_duration):
    """Estimate the one-sided ASD on the configured Welch frequency grid."""
    segment_samples = fs * fft_duration
    if not 2 <= segment_samples <= len(timeseries):
        raise ValueError("The Welch segment must contain at least two samples and fit inside the batch")

    welch_frequency, psd = signal.welch(
        timeseries, fs=fs, window="hann", nperseg=segment_samples,
        noverlap=segment_samples // 2, scaling="density",
    )
    return welch_frequency, np.sqrt(psd)


def plot_asd_comparison(timeseries, frequency, asd, fs, fft_duration, output, *,
                        title, measured_label, simulated_label):
    """Compare the Welch ASD of a time series with a measured ASD."""
    welch_frequency, simulated_asd = welch_asd(timeseries, fs, fft_duration)
    measured = (frequency > 0) & (frequency <= fs / 2)
    if not np.any(measured):
        raise ValueError("The measured ASD has no positive frequency bins below the simulation Nyquist limit")

    fig, ax = plt.subplots(figsize=(10, 5.2), layout="constrained")
    ax.loglog(frequency[measured], np.where(asd[measured] > 0, asd[measured], np.nan),
              label=measured_label, color="#273950", linewidth=1.5)
    ax.loglog(welch_frequency[1:], np.where(simulated_asd[1:] > 0, simulated_asd[1:], np.nan),
              label=simulated_label, color="#CB5C23", linewidth=1.1, alpha=0.85)
    ax.set_xlim(frequency[measured][0], fs / 2)
    ax.set_title(title)
    ax.set_xlabel("Frequency [Hz]")
    ax.set_ylabel(r"ASD [V/$\sqrt{\mathrm{Hz}}$]")
    ax.grid(which="major", color="#dce3e9")
    ax.legend(frameon=False)
    fig.savefig(output, dpi=220)
    plt.close(fig)


def sos_freq_resp(sos_sys, fs, filename=None, *, measured=None, frequency_range=(0.1, 100), title=None):
    """Plot an SOS response and optionally overlay (Hz, linear magnitude, phase in radians)."""
    lower, upper = frequency_range
    upper = min(upper, np.nextafter(fs / 2, 0))
    if not 0 < lower < upper:
        raise ValueError("The frequency range must overlap positive frequencies below Nyquist")

    w, h = signal.sosfreqz(sos_sys, worN=np.geomspace(lower, upper, 4096), fs=fs)
    fig, (mag_ax, phase_ax) = plt.subplots(2, 1, figsize=(9, 6), sharex=True, layout="constrained")
    if title is not None:
        fig.suptitle(title)
    if measured is not None:
        frequency, magnitude, phase = measured
        keep = (frequency >= lower) & (frequency <= upper) & (magnitude > 0)
        mag_ax.scatter(frequency[keep], 20 * np.log10(magnitude[keep]), s=7,
                       color="#657186", alpha=0.45, label="VPM measurement")
        phase_ax.scatter(frequency[keep], np.rad2deg(phase[keep]), s=7,
                         color="#657186", alpha=0.45)

    mag_ax.semilogx(w, 20 * np.log10(np.abs(h)), color="#096B75",
                    label=f"Discrete model · $f_s$ = {fs:g} Hz")
    phase = np.angle(h)
    if measured is None:
        phase = np.unwrap(phase)
    phase_ax.semilogx(w, np.rad2deg(phase), color="#096B75")
    mag_ax.set_ylabel("Magnitude [dB]")
    mag_ax.legend(frameon=False)
    phase_ax.set_ylabel("Phase [deg]")
    phase_ax.set_xlabel("Frequency [Hz]")
    phase_ax.set_xlim(lower, upper)
    for ax in (mag_ax, phase_ax):
        ax.grid(True, which="major", color="#dce3e9")
        ax.set_axisbelow(True)
    fig.savefig(filename, dpi=220)
    plt.close(fig)


class Plant:
    """Single-channel CALVA yaw dynamics in the fitted transfer function's units."""

    def __init__(self, fs, *, f0_hz=0.802706, quality_factor=23.5323, dc_gain=-31996.8):
        if not (np.isfinite([fs, f0_hz, quality_factor, dc_gain]).all()
                and 0 < f0_hz < fs / 2 and quality_factor > 0 and dc_gain != 0):
            raise ValueError("The yaw fit requires finite parameters, resonance below Nyquist, positive Q and nonzero gain")
        self.fs = fs
        omega0 = 2 * np.pi * f0_hz
        self.zeros = np.array([])
        self.poles = np.roots([1.0, omega0 / quality_factor, omega0**2])
        # MATLAB myTF normalizes the pole pair to unit DC response before multiplying by dc_gain.
        self.zpk_gain = dc_gain * omega0**2
        self.sos = signal.zpk2sos(*signal.bilinear_zpk(self.zeros, self.poles, self.zpk_gain, fs=fs))
        self.filter_state = np.zeros((len(self.sos), 2))

    def propagate(self, coil_command, free_motion=0.0):
        """Filter the command and add the free-motion disturbance at the plant output."""
        command = np.asarray(coil_command, dtype=float)
        if command.ndim > 1 or command.size == 0:
            raise ValueError("The coil command must be a scalar or a nonempty one-dimensional series")
        disturbance = np.broadcast_to(np.asarray(free_motion, dtype=float), command.shape)
        response, self.filter_state = signal.sosfilt(
            self.sos, np.atleast_1d(command), zi=self.filter_state,
        )
        return response[0] + disturbance.item() if command.ndim == 0 else response + disturbance

    def plot_response(self, filename, magnitude_file=None, phase_file=None):
        """Plot the fitted yaw model, optionally comparing it to the original VPM files."""
        if (magnitude_file is None) != (phase_file is None):
            raise ValueError("Supply both measured magnitude and phase files for a VPM comparison")

        measured = None
        if magnitude_file is not None:
            frequency, magnitude = np.loadtxt(magnitude_file, ndmin=2, unpack=True)
            phase_frequency, phase = np.loadtxt(phase_file, ndmin=2, unpack=True)
            if not np.array_equal(frequency, phase_frequency):
                raise ValueError("The VPM magnitude and phase frequency grids must match")
            measured = (frequency, magnitude, phase)

        sos_freq_resp(self.sos, self.fs, filename, measured=measured, frequency_range=(0.1, 30))


class Sensors:
    """Add independent dark noise to one batch of readout-equivalent plant output."""

    def __init__(self, dark_asd_file, fs, duration, seed=None):
        self.readout_noise, _, _ = generate_noise_from_asd(dark_asd_file, fs, duration, seed=seed)

    def sample_readout(self, plant_output):
        motion = np.asarray(plant_output, dtype=float)
        if motion.shape != self.readout_noise.shape:
            raise ValueError("Plant output and readout noise must have the same one-dimensional batch shape")
        return motion + self.readout_noise


class Controller:
    """Steady-state ACL filter flt_LC_M3_ly_Damping_Angles for CALVA yaw."""

    DEFAULT_REFERENCE_GAIN = 9.5e-6

    def __init__(self, fs, *, prewarp=True, reference_gain=DEFAULT_REFERENCE_GAIN):
        zero_hz = 3.0
        pole_hz = 30.0
        pole_q = 0.7
        self.gain_frequency_hz = 10.0
        if not np.isfinite(reference_gain) or reference_gain <= 0:
            raise ValueError("The controller reference gain must be finite and positive")
        self.reference_gain = reference_gain
        if not np.isfinite(fs) or fs <= 2 * pole_hz:
            raise ValueError("The controller's 30 Hz pole frequency must be below Nyquist")
        self.fs = fs

        frequencies = np.array([zero_hz, pole_hz])
        if prewarp:
            omega_z, omega_p = 2 * fs * np.tan(np.pi * frequencies / fs)
        else:
            omega_z, omega_p = 2 * np.pi * frequencies
        zeros = [-omega_z]
        poles = np.roots([1.0, omega_p / pole_q, omega_p**2])
        unit_dc_gain = omega_p**2 / omega_z
        z, p, k = signal.bilinear_zpk(zeros, poles, unit_dc_gain, fs=fs)
        # ACL_FILTER_SET specifies the magnitude at a reference frequency.
        _, response = signal.freqz_zpk(z, p, k, worN=[self.gain_frequency_hz], fs=fs)
        self.sos = signal.zpk2sos(z, p, k * self.reference_gain / abs(response[0]))
        self.filter_state = np.zeros((len(self.sos), 2))

    def sample_feedback(self, readout):
        """Return the raw ACL filter output, carrying the state between calls."""
        readout = np.asarray(readout, dtype=float)
        if readout.ndim > 1 or readout.size == 0:
            raise ValueError("Yaw readout must be a scalar or a nonempty one-dimensional series")
        output, self.filter_state = signal.sosfilt(
            self.sos, np.atleast_1d(readout), zi=self.filter_state,
        )
        return output[0] if readout.ndim == 0 else output

    def plot_response(self, filename):
        sos_freq_resp(self.sos, self.fs, filename, title="CALVA yaw · ACL damping filter")


def run_closed_loop(plant, sensors, controller, free_motion, feedback_sign):
    """Simulate zero-reference feedback with one sample from sensing to actuation."""
    if feedback_sign not in (-1, 1) or plant.fs != controller.fs:
        raise ValueError("Use a feedback sign of +1 or -1 and matching plant and controller sample rates")

    plant_b, plant_a = signal.sos2tf(plant.sos)
    controller_b, controller_a = signal.sos2tf(controller.sos)
    open_denominator = np.convolve(plant_a, controller_a)
    delayed_numerator = np.r_[0.0, np.convolve(plant_b, controller_b)]
    # Coefficients are in ascending powers of z^-1. u[n] = sign * C(y)[n-1].
    denominators = {
        sign: np.polynomial.polynomial.polysub(open_denominator, sign * delayed_numerator)
        for sign in (1, -1)
    }
    pole_radii = {sign: np.max(np.abs(np.roots(a))) for sign, a in denominators.items()}
    if not pole_radii[feedback_sign] < 1:
        raise ValueError(f"Unstable feedback sign {feedback_sign:+d}, max |z pole| = {pole_radii[feedback_sign]:.9f}")

    # y = P(u) + d + n, so Y = (D + N) / (1 - sign * z^-1 * P * C).
    disturbance = sensors.sample_readout(free_motion)
    error = signal.lfilter(open_denominator, denominators[feedback_sign], disturbance)
    controller_output = signal.sosfilt(controller.sos, error)
    coil_command = np.r_[0.0, feedback_sign * controller_output[:-1]]
    if not (np.isfinite(error).all() and np.isfinite(coil_command).all()):
        raise ValueError("The closed-loop simulation produced a non-finite signal")
    return error, coil_command, pole_radii


def plot_closed_loop_asds(error, coil_command, fs, fft_duration, output):
    """Plot the simulated QPD residual and the command applied to the yaw plant."""
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True, layout="constrained")
    fig.suptitle(f"CALVA yaw closed loop · {fs:g} Hz sampling")
    for ax, samples, title, unit, color in zip(
        axes, (error, coil_command), ("QPD error signal", "Yaw coil control output"),
        (r"V/$\sqrt{\mathrm{Hz}}$", r"command units/$\sqrt{\mathrm{Hz}}$"), ("#096B75", "#CB5C23"),
    ):
        frequency, asd = welch_asd(samples, fs, fft_duration)
        ax.loglog(frequency[1:], asd[1:], color=color, linewidth=1.1)
        ax.set_title(title, loc="left")
        ax.set_ylabel(f"ASD [{unit}]")
        ax.grid(which="major", color="#dce3e9")
    axes[-1].set_xlabel("Frequency [Hz]")
    fig.savefig(output, dpi=220)
    plt.close(fig)


def transfer_function(sos_sys, T, fs, T_fft=64, ylabel='Transfer function', filename=None):

    # Fourier amplitudes of white noise
    re = np.random.normal(0, 1, T*fs//2+1)
    im = np.random.normal(0, 1, T*fs//2+1)
    wtilde = re + 1j*im
    wtilde[0] = 0

    input_signal = np.fft.irfft(wtilde)*fs

    tt = np.linspace(0, T, len(input_signal)+1)
    tt = tt[0:-1]

    state = signal.sosfilt_zi(sos_sys)
    output, zf = signal.sosfilt(sos_sys, input_signal, zi=state)

    n_fft = T_fft * fs
    window = signal.hann(n_fft)  # note that beta>35 does not give you more sidelobe suppression
    ff, pxy = signal.csd(input_signal, output, fs=fs, window=window, nperseg=n_fft, noverlap=n_fft//2)
    ff, pxx = signal.welch(input_signal, fs=fs, window=window, nperseg=n_fft, noverlap=n_fft//2)

    tf = pxy/pxx

    fi = np.logical_and(ff>0.1, ff<100)     # constrain plotted values since this leads to better automatic y-range in the plot
    plt.figure()
    plt.subplot(2, 1, 1)
    plt.semilogx(ff[fi], 20*np.log10(np.abs(tf[fi])))  # Bode magnitude plot
    plt.xlabel('Frequency [Hz]')
    plt.ylabel(ylabel +', mag [dB]')
    plt.xlim(0.1, 100)
    plt.grid(True, which='both')
    plt.subplot(2, 1, 2)
    plt.semilogx(ff[fi], np.unwrap(np.angle(tf[fi])*180./np.pi, discont=179))  # Bode phase plot
    plt.xlabel('Frequency [Hz]')
    plt.ylabel(ylabel + ', phase [deg]')
    plt.xlim(0.1, 100)
    plt.grid(True, which='both')
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()


class FilterLP:

    def __init__(self, data, low_pass):
        self.fs = data['sampling_frequency']

        f_pass = low_pass['pass-band_edge']
        f_stop = low_pass['stop-band_edge']
        min_att = low_pass['minimum_attenuation']

        ## low-pass
        [n, fn] = signal.ellipord(f_pass, f_stop, 1, min_att, fs=self.fs)
        print('Filter order:',n)

        zz, pp, k = signal.ellip(n, 1., min_att, 2*np.pi*fn, analog=True, output='zpk')
        zpk = signal.bilinear_zpk(zz, pp, k, self.fs)
        self.low_pass_sos = signal.zpk2sos(*zpk)
        self.low_pass_sos_state = np.zeros((2, 1, 2))

    def sample(self, input_signal=np.array([0., 0.])):

        fin_out_lp = []

        for i in range(2):
            output, zf = faster_sosfilt(self.low_pass_sos, np.array([input_signal[i]]), zi=self.low_pass_sos_state[i])
            self.low_pass_sos_state[i] = zf
            
            fin_out_lp.append(output[0])

        return np.array(fin_out_lp)
