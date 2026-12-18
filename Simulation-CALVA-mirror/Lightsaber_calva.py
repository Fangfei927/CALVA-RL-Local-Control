"""Noise synthesis, spectral diagnostics, and filters for CALVA yaw.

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


def generate_free_motion_from_asd(asd_file, fs, duration, seed=None):
    """Read frequency [Hz] and one-sided ASD [V/sqrt(Hz)] and synthesize motion [V]."""
    table = np.loadtxt(asd_file, ndmin=2)
    if table.shape[1] != 2 or len(table) < 2 or not np.isfinite(table).all():
        raise ValueError(f"{asd_file}: expected at least two rows of finite frequency and ASD pairs")
    frequency, asd = table.T
    if frequency[0] < 0 or np.any(np.diff(frequency) <= 0) or np.any(asd < 0):
        raise ValueError(f"{asd_file}: frequencies must increase from a nonnegative value and ASD must be nonnegative")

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
    free_motion = np.fft.irfft(coefficients, n=sample_count)
    return free_motion, frequency, asd


def plot_free_motion_asd(free_motion, frequency, asd, fs, fft_duration, output):
    """Compare the synthesized readout-equivalent motion with the measured ASD."""
    segment_samples = fs * fft_duration
    if not 2 <= segment_samples <= len(free_motion):
        raise ValueError("The Welch segment must contain at least two samples and fit inside the batch")

    welch_frequency, psd = signal.welch(
        free_motion, fs=fs, window="hann", nperseg=segment_samples,
        noverlap=segment_samples // 2, scaling="density",
    )
    measured = (frequency > 0) & (frequency <= fs / 2)
    if not np.any(measured):
        raise ValueError("The measured ASD has no positive frequency bins below the simulation Nyquist limit")

    fig, ax = plt.subplots(figsize=(10, 5.2), layout="constrained")
    ax.loglog(frequency[measured], np.where(asd[measured] > 0, asd[measured], np.nan),
              label="Measured mirror-motion ASD", color="#273950", linewidth=1.5)
    ax.loglog(welch_frequency[1:], np.where(psd[1:] > 0, np.sqrt(psd[1:]), np.nan),
              label="Synthesized time series · Welch ASD", color="#CB5C23", linewidth=1.1, alpha=0.85)
    ax.set_xlim(frequency[measured][0], fs / 2)
    ax.set_title("CALVA single-channel mirror motion · zero coil input")
    ax.set_xlabel("Frequency [Hz]")
    ax.set_ylabel(r"ASD [V/$\sqrt{\mathrm{Hz}}$]")
    ax.grid(which="major", color="#dce3e9")
    ax.legend(frameon=False)
    fig.savefig(output, dpi=220)
    plt.close(fig)


def sos_freq_resp(sos_sys, fs, filename=None):
    w, h = signal.sosfreqz(sos_sys, worN = 100000, fs = fs)
    plt.figure()
    plt.subplot(2, 1, 1)
    plt.semilogx(w, 20*np.log10(np.abs(h)), alpha=0.8)
    plt.xlabel('Frequency [Hz]')
    plt.ylabel('tf, mag [dB]')
    plt.xlim(0.1, 100)
    plt.grid(True, which='both')
    plt.subplot(2, 1, 2)
    plt.semilogx(w[1:46000], np.unwrap(np.angle(h[1:46000], deg=True), discont=179), alpha=0.8)
    plt.xlabel('Frequency [Hz]')
    plt.ylabel('tf, phase [deg]')
    plt.xlim(0.1, 100)
    plt.grid(True, which='both')
    plt.tight_layout()
    #plt.subplots_adjust(hspace=0)
    #plt.show()
    plt.savefig(filename, dpi=300)
    plt.close()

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
