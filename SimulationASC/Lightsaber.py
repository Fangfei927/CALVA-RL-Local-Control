"""Lightsaber is an ASC time-domain simulator to test novel feedback-filter designs.

Produced by Tomislav Andric Jan Harms

Collaborators Rana Adhikari and Hang Yu from Caltech provided all the insight and data for the ASC modeling.

Lightsaber implements pitch dynamics with noise inputs from ISI-L and TOP NL/NP from damping OSEMs. The dynamics
include a power-dependent Sidles-Sigg torque feedback. Lightsaber simulates the test-mass pitch soft-hard mode readout.
In lack of a state-space model for the ISI/TOP input noises, they are produced by Fourier methods in fixed-size
batches.
"""

import os
import sys
#from typing import List

import control
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.signal as signal
from tqdm import tqdm
from numpy import genfromtxt

#np.seterr(all='raise')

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

def plot_hoft(h_noise, T_fft, fs, reference_data_file, label, filename=None):
    
    n_fft = T_fft*fs
    window = signal.kaiser(n_fft, beta=35)  # note that beta>35 does not give you more sidelobe suppression

    dn = pd.read_csv(reference_data_file,
                     names=['ff', 'susT', 'coatT', 'quantum', 'aplus'], delimiter=' ', skipinitialspace=True)
    ff = np.array(dn[['ff']].values.flatten())
    aplus = np.array(dn[['aplus']].values.flatten())

    plt.figure()
    for i in range(len(h_noise[0, :])):
        ff_data, psd = signal.welch(h_noise[:, i], fs=fs, window=window, nperseg=n_fft, noverlap=n_fft//2)
        plt.loglog(ff_data, np.sqrt(psd), label=label[i])
    
    
    plt.loglog(ff, aplus, label='AdV LIGO +')
    plt.xlim(10, 100)
    plt.ylim(1e-24, 1e-20)
    plt.xlabel('Frequency [Hz]')
    plt.ylabel('Strain noise [Hz$^{-1/2}$]')
    plt.legend()
    plt.grid(True, which='both')
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()

def plot_diff_disp_noise(deltaL, T_fft, fs, label, filename=None):

    n_fft = T_fft*fs
    window = signal.kaiser(n_fft, beta=35)  # note that beta>35 does not give you more sidelobe suppression

    plt.figure()
    for i in range(len(deltaL[0, :])):
        ff_data, psd = signal.welch(deltaL[:, i], fs=fs, window=window, nperseg=n_fft, noverlap=n_fft//2)
        plt.loglog(ff_data, np.sqrt(psd), label=label[i])

    plt.xlim(10, 100)
    plt.ylim(1e-21, 4e-17)
    plt.xlabel('Frequency [Hz]')
    plt.ylabel('Differential displacement noise [mHz$^{-1/2}$]')
    plt.legend()
    plt.grid(True, which='both')
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()

def bode_plot(sys_ss, filename=None):
    ff = np.logspace(-1, 2, 500)
    mag, phase, w = control.bode(sys_ss, 2*np.pi*ff)

    plt.figure()
    plt.subplot(2, 1, 1)
    plt.semilogx(ff, 20*np.log10(mag))  # Bode magnitude plot
    plt.xlabel('Frequency [Hz]')
    plt.ylabel('Transfer function, mag [dB]')
    plt.xlim(0.1, 100)
    plt.grid(True, which='both')
    plt.subplot(2, 1, 2)
    plt.semilogx(ff, np.unwrap(phase*180./np.pi, discont=179))  # Bode phase plot
    plt.xlabel('Frequency [Hz]')
    plt.ylabel('Transfer function, phase [deg]')
    plt.xlim(0.1, 100)
    plt.grid(True, which='both')
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()

def analyze_sys(sys_ss, filename=None):
    plt.figure()
    control.pzmap(sys_ss, Plot=True, grid=True, title='Pole Zero Map')
    plt.xlim(-5, 5)
    plt.ylim(-5, 5)
    plt.savefig(filename, dpi=300)
    plt.close()

    gm, pm, sm, wg, wp, ws = control.stability_margins(sys_ss)
    print('------', filename, '------')
    print('Gain margin ({:5.2f}'.format(wg/(2*np.pi)), 'Hz): {:5.2f}'.format(gm))
    print('Phase margin ({:5.2f}'.format(wp/(2*np.pi)), 'Hz): {:5.2f}'.format(pm))
    print('Stability margin ({:5.2f}'.format(ws/(2*np.pi)), 'Hz): {:5.2f}'.format(sm))

def transfer_function(sys_ss, T, fs, T_fft=64, ylabel='Transfer function', filename=None):

    # Fourier amplitudes of white noise
    re = np.random.normal(0, 1, T*fs//2+1)
    im = np.random.normal(0, 1, T*fs//2+1)
    wtilde = re + 1j*im
    wtilde[0] = 0

    input_signal = np.fft.irfft(wtilde)*fs

    tt = np.linspace(0, T, len(input_signal)+1)
    tt = tt[0:-1]

    #t, output, x = control.forced_response(sys_ss, U=input_signal, T=tt)
    t, output, x = control.forced_response(sys_ss, U=input_signal, T=tt, return_x=True, squeeze=True)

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


class Plant:

    def __init__(self, physics, data, plot_dir, noise_files, reference_data_file, transfer_files, seed=None):

        self.fs = data['sampling_frequency']
        self.T_batch = data['duration_batch']
        self.T_fft = data['duration_fft']

        self.ns = []                                      # noise models read from files as PSDs
        self.tfs = []                                     # transfer functions read from files as complex amplitudes
        self.tst_noise_t = np.array([])                   # time series of test-mass noise from ISI stage 2, and damping OSEMs at top-mass
        self.input_power = []                             # time series of input power to the arm cavity
        self.cavity_power = 0.                            # inside cavity power
        self.test_mass_angular_local = np.array([0., 0.]) # test mass angles in local basis
        self.beam_spots = np.array([0., 0.])              # beam spots
        self.deltaL = 0.                                  # arm length change
        self.deltaL_hp = 0.                               # high-passed arm length change
        self.sensitivity = []                             # other noises (without ASC noise)
        self.last_deltaL = 0.
        self.dc_offset = np.array([3e-3, -2.6e-3])        # 3 mm DC offset in hard mode
        self.P_dc = 200000.

        self._rng_state = np.random.RandomState(seed=seed)
        self.pumP_2_tstP_sys = []
        self.tstP2P_sys = []

        self.torque_state = np.zeros((6, 2))
        self.last_torque_input = np.array([0., 0.])
        self.pumP_2_tstP_state = np.zeros((6, 2))
        self.last_pumP_2_tstP_input = np.array([0., 0.])
        self.hp_state = np.zeros((2, 1))

        self.ti = 0                                        # index running through input noise batch

        self.P = physics['P']
        self.L = physics['L']
        self.R_ITM = physics['R_ITM']
        self.R_ETM = physics['R_ETM']
        self.t_ITM = physics['t_ITM']
        self.lambda0 = 1064*1e-9

        self.set_models(plot_dir=plot_dir)                          # definition of state-space models
        self.read_noise_from_top(noise_files, plot_dir)             # read models for test-mass pitch noise from ISI/TOP OSEMs
        self.read_sus_transfer_functions(transfer_files, plot_dir)  # read transfer functions ISI/TOP -> TST
        self.create_tst_noise_from_top(plot_dir)                    # create batch of test-mass pitch noise from ISI/TOP OSEMs
        self.read_optical_noise(noise_files, reference_data_file, plot_dir)
        self.calculate_torque()
        self.initialize_parameters()
        self.high_pass()
        self.calculate_cavity_power()

    def initialize_parameters(self):

        self.rho_ITM = np.sqrt(1 - self.t_ITM)
        self.g1 = 1 - self.L / self.R_ITM
        self.g2 = 1 - self.L / self.R_ETM
        self.r = 0.5 * (self.g1 - self.g2 + np.sqrt((self.g1 - self.g2) ** 2 + 4))

        coeffic = self.L / (1 - self.g1 * self.g2)
        self.bs_matrix = coeffic * np.array([[self.g2, 1], [1, self.g1]])  # matrix that connects beam spots with local angles

        self.dL_2_strain = np.sqrt(2.)/self.L  # differential displacement to strain noise coefficient


    def reset_counters(self):
        self.ti = 0

    def read_optical_noise(self, files, reference_data_file, plot_dir):
        power_psd = genfromtxt(files[4], delimiter=',')

        frequencies = np.linspace(0, self.fs // 2, self.T_batch * self.fs // 2 + 1)

        delta_freq = 1. / self.T_batch
        norm = 0.5 * (1. / delta_freq) ** 0.5

        # Fourier amplitudes of white noise
        re = self._rng_state.normal(0, norm, len(frequencies))
        im = self._rng_state.normal(0, norm, len(frequencies))
        wtilde = re + 1j * im

        rpsd = np.interp(frequencies, power_psd[:, 0], power_psd[:, 1], left=0, right=0)
        ctilde = wtilde * rpsd

        # set DC = 0
        ctilde[0] = 0

        self.input_power = np.fft.irfft(ctilde) * self.fs
        self.input_power = (1 + np.array(self.input_power)) * self.P

        if plot_dir:
            plot_psd(self.input_power / self.P, self.T_fft, self.fs, ylabel='Relative power fluctuations [Hz$^{-1/2}$]',
                     filename=os.path.join(plot_dir, 'psd_of_input_power.png'))

        
        # sensitivity of AdV LIGO +
        dn = pd.read_csv(reference_data_file,
                     names=['ff', 'susT', 'coatT', 'quantum', 'aplus'], delimiter=' ', skipinitialspace=True)
        ff = np.array(dn[['ff']].values.flatten())
        aplus = np.array(dn[['aplus']].values.flatten())

        # Fourier amplitudes of white noise
        re = self._rng_state.normal(0, norm, len(frequencies))
        im = self._rng_state.normal(0, norm, len(frequencies))
        wtilde = re + 1j * im

        rpsd_sens = np.interp(frequencies, ff, aplus, left=0, right=0)
        ctilde_sens = wtilde * rpsd_sens

        # set DC = 0
        ctilde_sens[0] = 0

        self.sensitivity = np.fft.irfft(ctilde_sens) * self.fs


    def read_noise_from_top(self, files, plot_dir):
        units = ['m', 'm', 'm', 'rad']

        self.ns = []
        for k in np.arange(4):
            dn = pd.read_csv(files[k], names=['ff', 'rPSD'], delimiter=' ', skipinitialspace=True)
            ff = np.array(dn[['ff']].values.flatten())
            rpsd = np.array(dn[['rPSD']].values.flatten())

            fi = files[k].rfind('.')
            name = files[k][:fi]

            self.ns.append({'name': name, 'ff': ff, 'rPSD': rpsd, 'unit': units[k]})

            if plot_dir:
                plt.figure()
                plt.loglog(ff, rpsd)
                plt.xlim(0.1, 100)
                plt.xlabel('Frequency [Hz]')
                plt.ylabel('Model spectrum, {0} [{1}]'.format(name, units[k]+'/$\sqrt{\\rm Hz}$'))
                plt.grid(True, which='both')
                plt.tight_layout()
                plt.savefig(os.path.join(plot_dir, name + '.png'), dpi=300)
                plt.close()


    def read_sus_transfer_functions(self, files, plot_dir):
        units = [['rad', 'm'], ['rad', 'm'], ['rad', 'm'], ['rad', 'rad']]         # unit ['A','B'] means A/B

        self.tfs = []
        for k in range(len(files)):
            dtf = pd.read_csv(files[k], names=['ff', 'transfer'], delimiter=' ', skipinitialspace=True)
            ff = np.array(dtf[['ff']].values.flatten())
            tf = np.array(list(map(complex, dtf[['transfer']].values.flatten())))

            fi = files[k].rfind('.')
            name = files[k][:fi]

            self.tfs.append({'name': name, 'ff': ff, 'tf': tf, 'unit': units[k]})

            if plot_dir:
                plt.figure()
                plt.loglog(ff, np.abs(tf))
                plt.xlim(0.1, 100)
                plt.xlabel('Frequency [Hz]')
                plt.ylabel(name+' ['+units[k][0]+'/'+units[k][1]+']')
                plt.grid(True, which='both')
                plt.tight_layout()
                plt.savefig(os.path.join(plot_dir, name + '.png'), dpi=300)
                plt.close()


    def create_tst_noise_from_top(self, plot_dir):

        frequencies = np.linspace(0, self.fs//2, self.T_batch*self.fs//2+1)
        
        delta_freq = 1./self.T_batch
        norm = 0.5 * (1. / delta_freq)**0.5

        noises_t = np.zeros((2*(len(frequencies)-1), 6))
        ii = np.array([0, 2, 3, 1, 2, 3])
        for k in np.arange(6):
            # Fourier amplitudes of white noise
            re = self._rng_state.normal(0, norm, len(frequencies))
            im = self._rng_state.normal(0, norm, len(frequencies))
            wtilde = re + 1j * im

            # convolve with noise root PSD (note that ss or [b,a] models lead to divergence)
            rpsd = np.interp(frequencies, self.ns[ii[k]]['ff'], self.ns[ii[k]]['rPSD'], left=0, right=0)
            tf = np.interp(frequencies, self.tfs[ii[k]]['ff'], self.tfs[ii[k]]['tf'], left=0, right=0)
            ctilde = wtilde * rpsd * tf

            # set DC = 0
            ctilde[0] = 0

            n_t = np.fft.irfft(ctilde) * self.fs
            noises_t[:, k] = n_t

            if plot_dir:
                name = self.tfs[ii[k]]['name']+'x'+self.ns[ii[k]]['name']
                unit = self.tfs[ii[k]]['unit'][0]+'/$\sqrt{\\rm Hz}$'

                plot_psd(n_t, self.T_fft, self.fs,
                        ylabel='Spectrum, {0} [{1}]'.format(name,unit), filename=os.path.join(plot_dir, name+'_S.png'))

        self.tst_noise_t = np.array([np.sum(noises_t[:, :3], 1), np.sum(noises_t[:, 3:], 1)])

        if plot_dir:
            for col_idx, plot_name in [(0,"ITM"), (1, "ETM")]:
                plot_psd(self.tst_noise_t[col_idx, :], self.T_fft, self.fs,
                        ylabel='Test-mass pitch noise from ISI and TOP, ' + plot_name + ' [rad/$\sqrt{\\rm Hz}$]',
                        filename=os.path.join(plot_dir, f'n_tstP_from_isi_top_S_{plot_name}.png'))


    def set_models(self, plot_dir):
        """
        The following model is based on the zpk models from
        https://alog.ligo-la.caltech.edu/aLOG/index.php?callRep=41815

        The system defined here has its input at TST P (angle), which makes it possible to easily inject the
        ISI / TOP OSEM noise in the feedback model.
        """

        zz = np.array([-2.107342e-01 + 2.871199e+00j, -2.107342e-01 - 2.871199e+00j])
        pp = np.array([-1.543716e-01 + 2.727201e+00j, -1.543716e-01 - 2.727201e+00j, -8.732026e-02 + 3.492316e+00j,
                       -8.732026e-02 - 3.492316e+00j, -3.149511e-01 + 9.411627e+00j, -3.149511e-01 - 9.411627e+00j])
        k = 9.352955e+01
        [num, den] = signal.zpk2tf(zz, pp, k)
        self.pumP_2_tstP_sys = control.tf2ss(control.TransferFunction(num, den))

        # TST P to P transfer function
        self.zz = np.array([-1.772565e-01 + 2.866176e+00j, -1.772565e-01 - 2.866176e+00j, -1.755293e-01 + 7.064508e+00j,
                       -1.755293e-01 - 7.064508e+00j])
        self.pp = np.array([-1.393094e-01 + 2.737083e+00j, -1.393094e-01 - 2.737083e+00j, -8.749749e-02 + 3.493148e+00j,
                       -8.749749e-02 - 3.493148e+00j, -3.185553e-01 + 9.347665e+00j, -3.185553e-01 - 9.347665e+00j])

        [num, den] = signal.zpk2tf(self.zz, self.pp, 2.567652)
        self.tstP2P_sys = control.tf2ss(control.TransferFunction(num, den))

        if plot_dir:
            bode_plot(self.pumP_2_tstP_sys, os.path.join(plot_dir, f'bode_pumP_2_tstP.png'))
            bode_plot(self.tstP2P_sys, os.path.join(plot_dir, f'bode_tstP2P.png'))

        return self.zz, self.pp

    def high_pass(self):
        z, p, k = signal.ellip(2, 1., 140., 2.*np.pi*10., btype='high', analog=True, output='zpk')
        k*=10.**(1./20.)
        [numh, denh] = signal.zpk2tf(z, p, k)
        self.high_pass = control.tf2ss(control.TransferFunction(numh, denh))

    def calculate_cavity_power(self):
        
        # in case of NONLINEAR noise coupling
        self.beam_spots = self.bs_matrix @ self.test_mass_angular_local  # arm force calculation, in local basis

        # in case of LINEAR noise coupling
        #self.beam_spots = self.bs_matrix @ self.test_mass_angular_local + self.dc_offset  # arm force calculation, in local basis

        self.deltaL = np.sum(self.beam_spots*self.test_mass_angular_local, axis=-1)  # length change of arm cavity

        # applying high-pass filter to length change for arm cavity power calculation
        t, output, x = control.forced_response(self.high_pass, U=np.array([self.last_deltaL, self.deltaL]),
                                                  T=[0., 1./self.fs], X0=self.hp_state)
        self.last_deltaL = self.deltaL
        self.hp_state = x[:, 1]

        self.deltaL_hp = output[1]

        self.cavity_power = self.input_power[self.ti] * self.t_ITM / np.abs(
            1 - self.rho_ITM * np.exp(2j * np.pi * self.deltaL_hp / self.lambda0)) ** 2  # final power in the arm cavity

        return self.cavity_power

    def calculate_torque(self):

        # calculation of radiation-pressure torques on ITM and ETM
        # in case of NONLINEAR noise coupling:
        torque = 2 / 299792458.0 * (self.cavity_power*self.beam_spots + self.dc_offset*(self.cavity_power - self.P_dc))

        # in case of LINEAR noise coupling:
        # torque = 2 / 299792458.0 * (self.cavity_power * self.beam_spots - self.dc_offset*self.P_dc)

        torque_noise = np.zeros((2, ))
        for i in range(2):

            t, output, x = control.forced_response(self.tstP2P_sys, U=np.array([self.last_torque_input[i], torque[i]]),
                                                      T=[0., 1./self.fs], X0=self.torque_state[:, i])
            self.last_torque_input[i] = torque[i]
            self.torque_state[:, i] = x[:, 1]

            torque_noise[i] = output[1]
            
        return torque_noise


    def propagate(self, pum_input_signal=None, SS_comp=None):
        self.calculate_cavity_power()
        torque_noise = self.calculate_torque()

        #ITM, ETM noises (including the optical torque noise)
        pitch_ITM_ETM = self.tst_noise_t[:, self.ti] + torque_noise
        self.ti += 1

        if pum_input_signal is not None:
            for i in range(2):
                t, pumP, x = control.forced_response(self.pumP_2_tstP_sys, U=np.array([self.last_pumP_2_tstP_input[i], pum_input_signal[i]]),
                                                      T=[0., 1./self.fs], X0=self.pumP_2_tstP_state[:, i])
                self.last_pumP_2_tstP_input[i] = pum_input_signal[i]
                self.pumP_2_tstP_state[:, i] = x[:, 1]

                # add signal from PUM P input torque
                pitch_ITM_ETM[i] += pumP[1]
        # subtract signal from SS compensation path
        self.test_mass_angular_local = pitch_ITM_ETM - SS_comp

        # strain noise
        asc_noise = self.dL_2_strain*self.deltaL                    # ASC strain noise
        strain_noise = asc_noise + self.sensitivity[self.ti]        # total strain noise

        return self.test_mass_angular_local, self.beam_spots, self.cavity_power, asc_noise, strain_noise

class Sensors:
    def __init__(self, sensing, physics, data, seed=None):

        self.fs = data['sampling_frequency']
        self.n_soft = sensing['noise_soft_mode']
        self.n_hard = sensing['noise_hard_mode']

        self.L = physics['L']
        self.R_ITM = physics['R_ITM']
        self.R_ETM = physics['R_ETM']

        self._rng_state = np.random.RandomState(seed=seed)

        self.initialize_parameters()

    def initialize_parameters(self):

        self.g1 = 1 - self.L / self.R_ITM
        self.g2 = 1 - self.L / self.R_ETM
        self.r = 0.5 * (self.g1 - self.g2 + np.sqrt((self.g1 - self.g2) ** 2 + 4))

        self.local2eigen = np.array([[1, self.r], [-self.r, 1]]) / (1 + self.r ** 2)


    def sample_readout(self, input_signal_s=np.array([0., 0.])):

        read_out = self.local2eigen @ input_signal_s
        read_out[0] += self._rng_state.normal(0, (self.fs/2.)**0.5 * self.n_soft)
        read_out[1] += self._rng_state.normal(0, (self.fs/2.)**0.5 * self.n_hard)

        return read_out

class SS_compensation:
    
    def __init__(self, data, physics, asc_plant, plot_dir):

        self.fs = data['sampling_frequency']
        self.L = physics['L']
        self.R_ITM = physics['R_ITM']
        self.R_ETM = physics['R_ETM']
        self.P_const = 56700
        self.Pav = 0
        self.N = 1

        self.last_input_noise = np.array([0., 0.])
        self.SS_lp_state = np.zeros((8, 2))
    
        self.initialize_parameters()
        self.low_pass()
        self.zz, self.pp = asc_plant.set_models(plot_dir)

    def initialize_parameters(self):

        self.g1 = 1 - self.L / self.R_ITM
        self.g2 = 1 - self.L / self.R_ETM
        self.r = 0.5 * (self.g1 - self.g2 + np.sqrt((self.g1 - self.g2) ** 2 + 4))
        self.eigen2local = np.array([[1, -self.r], [self.r, 1]])

        self.dydth_soft = (self.L / 2) * ((self.g2 + self.g1) + np.sqrt((self.g2 - self.g1) ** 2 + 4)) / (self.g1*self.g2 - 1)
        self.dydth_hard = (self.L / 2) * ((self.g2 + self.g1) - np.sqrt((self.g2 - self.g1) ** 2 + 4)) / (self.g1*self.g2 - 1)

    def low_pass(self):
        zz, pp, kk=signal.ellip(2, 1., 40., 2.*np.pi*17., analog=True, output='zpk')
        kk*=10.**(1./20.)
        [num, den] = signal.zpk2tf(zz, pp, kk)
        self.low_pass = control.tf2ss(control.TransferFunction(num, den))

    def sample_compensation(self, asc_plant, input_signal=np.array([0., 0.])):

        Pnew = asc_plant.calculate_cavity_power()
        self.Pav = self.Pav+1/self.N*(Pnew-self.Pav)
        if self.N<1000:
            self.N += 1

        F = (-1)*np.array([1, 1 - self.P_const/self.Pav])     # gain-adjustment factor

        r_s = F[0] * 2 * self.Pav / 299792458. * self.dydth_soft
        k_s = 2.567652*r_s
        r_h = F[1] * 2 * self.Pav / 299792458. * self.dydth_hard
        k_h = 2.567652*r_h

        [num_s, den_s] = signal.zpk2tf(self.zz, self.pp, k_s)
        [num_h, den_h] = signal.zpk2tf(self.zz, self.pp, k_h)

        SidlesSigg_sys = [control.tf2ss(control.TransferFunction(num_s, den_s))]
        SidlesSigg_sys.append(control.tf2ss(control.TransferFunction(num_h, den_h)))

        # adding low-pass filter
        SidlesSigg_lp_sys = [control.series(SidlesSigg_sys[0], self.low_pass)]
        SidlesSigg_lp_sys.append(control.series(SidlesSigg_sys[1], self.low_pass))

        torque_noise_SS = np.zeros((2, ))

        for i in range(2):

            t, output, x = control.forced_response(SidlesSigg_lp_sys[i], U=np.array([self.last_input_noise[i], input_signal[i]]),
                                                      T=[0., 1./self.fs], X0=self.SS_lp_state[:, i])
            self.last_input_noise[i] = input_signal[i]
            self.SS_lp_state[:, i] = x[:, 1]

            torque_noise_SS[i] = output[1]
        

        return self.eigen2local @ torque_noise_SS

    """def sample_compensation(self, asc_plant, input_signal=np.array([0., 0.])):
        return np.array([0., 0.])"""

class Controller:

    def __init__(self, data, physics, plot_dir):

        self.fs = data['sampling_frequency']

        self.L = physics['L']
        self.R_ITM = physics['R_ITM']
        self.R_ETM = physics['R_ETM']

        self.feedback_sys_soft = []
        self.feedback_sys_hard = []

        self.last_controller_input = np.array([0., 0.])
        self.controller_state_soft = np.zeros((14,))
        self.controller_state_hard = np.zeros((19,))

        self.set_feedback_filter_soft(plot_dir)
        self.set_feedback_filter_hard(plot_dir)

        self.initialize_parameters()

    def initialize_parameters(self):

        self.g1 = 1 - self.L / self.R_ITM
        self.g2 = 1 - self.L / self.R_ETM
        self.r = 0.5 * (self.g1 - self.g2 + np.sqrt((self.g1 - self.g2) ** 2 + 4))

        self.eigen2local = np.array([[1, -self.r], [self.r, 1]])

    def reset_counters(self):
        pass

    def set_feedback_filter_soft(self, plot_dir):
        # Example: ASC feedback filter used 2019(?) at LIGO for soft mode

        dc_gain = 20.0

        ## optical response in [ct/rad]
        K_opt = 10419.

        l2_ct2tau = 7.629e-5 * 0.268e-3 * 0.0309

        factor = dc_gain * K_opt * l2_ct2tau

        ## ctrl
        zz = np.array([-0.88 + 8.75j, -0.88 - 8.75j, -1.885])
        pp = np.array([-46 + 100j, -46 - 100j, -39.2 + 111j, -39.2 - 111j])
        k = 26305469482

        z_lp, p_lp, k_lp = signal.ellip(4, 1, 30, 2. * np.pi * 14, analog=True, output='zpk')
        k_lp *= 10. ** (1. / 20.)

        zz = np.hstack([zz, z_lp])
        pp = np.hstack([pp, p_lp])
        k *= k_lp

        [num, den] = signal.zpk2tf(zz, pp, k)
        self.feedback_sys_soft.append(control.tf2ss(control.TransferFunction(num, den)))

        ## low-pass
        zz, pp, k = signal.ellip(2, 1, 10, 2. * np.pi * 8, analog=True, output='zpk')

        zzlp = np.array([-4.45 + 8.31j, -4.45 - 8.31j])
        pplp = np.array([-7.06 + 6.245j, -7.06 - 6.245j])
        kklp = 1

        zz = np.hstack([zz, zzlp])
        pp = np.hstack([pp, pplp])
        k *= 10. ** (1. / 20.)

        [num, den] = signal.zpk2tf(zz, pp, k)
        self.feedback_sys_soft[0] = control.series(self.feedback_sys_soft[0],
                                                   control.tf2ss(control.TransferFunction(num, den)))

        ## boost
        zz = np.array([-1.07 + 2.75j, -1.07 - 2.75j])
        pp = np.array([-0.27 + 2.94j, -0.27 - 2.94j])
        k = factor
        [num, den] = signal.zpk2tf(zz, pp, k)
        self.feedback_sys_soft[0] = control.series(self.feedback_sys_soft[0],
                                                   control.tf2ss(control.TransferFunction(num, den)))

        if plot_dir:
            bode_plot(self.feedback_sys_soft[0], os.path.join(plot_dir, 'bode_feedback_soft.png'))


    def set_feedback_filter_hard(self, plot_dir):
        # Example: ASC feedback filter used 2019(?) at LIGO for hard mode

        ## dc gain 30 for low noise; 50 for high bandwidth
        dc_gain = 30.0

        ## optical response in [ct/rad]
        K_opt = 4.44e10

        l2_ct2tau = 7.629e-5 * 0.268e-3 * 0.0309

        factor = dc_gain * K_opt * l2_ct2tau

        ## ctrl
        zz = np.array([-3.5 + 1.5j, -3.5 - 1.5j, -1 + 4j, -1 - 4j,
                       -0.3436+4.11j, -0.3436-4.11j, -0.7854+9.392j, -0.7854-9.392j])
        pp = np.array([-3.5+1.5j, -3.5-1.5j, -1+4j, -1-4j,
                       -78.77+171.25j, -78.77-171.25j, -0.062832, -628.32])

        zz = np.array([-0.3436+4.11j, -0.3436-4.11j, -0.7854+9.392j, -0.7854-9.392j])
        pp = np.array([-78.77+171.25j, -78.77-171.25j, -0.062832, -628.32])
        k = 5797.86
        [num, den] = signal.zpk2tf(zz, pp, k)
        self.feedback_sys_hard.append(control.tf2ss(control.TransferFunction(num, den)))

        ## top mass
        [num, den] = signal.zpk2tf([-2. * np.pi * 0.1], [0], 1)
        self.feedback_sys_hard[0] = control.series(self.feedback_sys_hard[0], control.tf2ss(control.TransferFunction(num, den)))

        ## low-pass
        zz, pp, k = signal.ellip(2, 1., 40., 2. * np.pi * 10., analog=True, output='zpk')
        [num, den] = signal.zpk2tf(zz, pp, k)
        self.feedback_sys_hard[0] = control.series(self.feedback_sys_hard[0], control.tf2ss(control.TransferFunction(num, den)))
        zz, pp, k = signal.ellip(4, 1., 10., 2. * np.pi * 20., analog=True, output='zpk')
        [num, den] = signal.zpk2tf(zz, pp, k)
        self.feedback_sys_hard[0] = control.series(self.feedback_sys_hard[0], control.tf2ss(control.TransferFunction(num, den)))

        ## boost
        zz = np.array([-0.322 + 0.299j, -0.322 - 0.299j, -0.786 + 0.981j, -0.786 - 0.981j,
                       -1.068 + 2.753j, -1.068 - 2.753j, -1.53 + 4.13j, -1.53 - 4.13j])
        pp = np.array([-0.161 + 0.409j, -0.161 - 0.409j, -0.313 + 1.217j, -0.313 - 1.217j,
                       -0.268 + 2.941j, -0.268 - 2.941j, -0.24 + 4.39j, -0.24 - 4.39j])
        k = factor
        [num, den] = signal.zpk2tf(zz, pp, k)
        self.feedback_sys_hard[0] = control.series(self.feedback_sys_hard[0], control.tf2ss(control.TransferFunction(num, den)))

        if plot_dir:
            bode_plot(self.feedback_sys_hard[0], os.path.join(plot_dir, 'bode_feedback_hard.png'))

    def sample_feedback(self, input_signal=np.array([0., 0.])):
        
        fin_out = []

        for i, (feedback_sys, controller_state) in enumerate([
            (self.feedback_sys_soft, self.controller_state_soft),
            (self.feedback_sys_hard, self.controller_state_hard)]):
            t, output, x = control.forced_response(feedback_sys[0],
                                                   U=np.array([self.last_controller_input[i], input_signal[i]]),
                                                   T=[0, 1./self.fs],
                                                   X0=controller_state)
            if controller_state is self.controller_state_soft:
                self.controller_state_soft = x[:, 1]
            else:
                self.controller_state_hard = x[:, 1]
            
            self.last_controller_input[i] = input_signal[i]
            fin_out.append(output[1])
        #return output[1]
        return self.eigen2local @ np.array(fin_out)

    def get_feedback_filter_sys(self):
        return (self.feedback_sys_soft[0], self.feedback_sys_hard[0])


class FilterLP:

    def __init__(self, data, low_pass):
        self.fs = data['sampling_frequency']

        f_pass = low_pass['pass-band_edge']
        f_stop = low_pass['stop-band_edge']
        min_att = low_pass['minimum_attenuation']

        #self.feedback_sys_soft = []
        #self.feedback_sys_hard = []

        self.last_low_pass_input = np.array([0., 0.])

        ## low-pass
        [n, fn] = signal.ellipord(f_pass, f_stop, 1, min_att, fs=self.fs)
        print('Filter order:',n)

        self.low_pass_state = np.zeros((n, 2))

        zz, pp, k = signal.ellip(n, 1., min_att, 2*np.pi*fn, analog=True, output='zpk')
        [num, den] = signal.zpk2tf(zz, pp, k)
        self.low_pass_sys = control.tf2ss(control.TransferFunction(num, den))

    def sample(self, input_signal=np.array([0., 0.])):

        fin_out_lp = []

        for i in range(2):
            
            t, output, x = control.forced_response(self.low_pass_sys, U=np.array([self.last_low_pass_input[i], input_signal[i]]),
                                               T=[0, 1./self.fs], X0=self.low_pass_state[:, i])
                                               
            self.last_low_pass_input[i] = input_signal[i]
            self.low_pass_state[:, i] = x[:, 1]
            fin_out_lp.append(output[1])

        return np.array(fin_out_lp)

"""class FilterIIR:

    def __init__(self, data):

        self.fs = data['sampling_frequency']
        wp = [8/self.fs/2, 20/self.fs/2]
        ws = [5/self.fs/2, 30/self.fs/2]
        gpass = 1
        gstop = 60
        [self.b, self.a] = signal.iirdesign(wp, ws, gpass, gstop)
        #self.band_pass_IIR = control.tf2ss(control.TransferFunction(b, a))
        z, p, k = signal.iirdesign(wp, ws, gpass, gstop, output='zpk')
        k*=10.**(1./20.)
        print(k)
        [b, a] = signal.zpk2tf(z, p, k)
        self.band_pass_IIR = control.tf2ss(control.TransferFunction(b, a))

        self.last_input_control = np.array([0., 0.])
        self.IIR_pass_state = np.zeros((10, 2))

    def sample(self, input_signal=np.array([0., 0.])):

        filtered_control = np.zeros((2, ))

        for i in range(2):

            output = signal.lfilter(self.b, self.a, x=np.array([self.last_input_control[i], input_signal[i]]), axis = -1)
            filtered_control[i] = output[1]
            self.last_input_control[i] = input_signal[i]

            t, output, x = control.forced_response(self.band_pass_IIR, U=np.array([self.last_input_control[i], input_signal[i]]),
                                                      T=[0., 1./self.fs], X0=self.IIR_pass_state[:, i])
            self.last_input_control[i] = input_signal[i]
            self.IIR_pass_state[:, i] = x[:, 1]

            filtered_control[i] = output[1]
        

        return filtered_control, self.IIR_pass_state"""

class Postprocessing:
    """Strain noise filtering. Since the frequencies below 10 Hz and above 40 Hz would dominate during the 
    reward process, and controls noise is relevant between 10 Hz and 25 Hz we need to whiten the strain noise
    in order that rewards are dominated by the noise in this frequency band."""

    def __init__(self, data):

        self.band_pass()
        self.fs = data['sampling_frequency']
        self.last_strain_input = float(np.zeros((1,)))
        self.band_pass_state = np.zeros((24, 1))

    def band_pass(self):
        z1 = np.array([1 + 0j, 1 - 0j, 0.99 + 0j, 0.99 - 0j, 1.01 + 0j, 1.01 - 0j, 1 + 0j, 1 - 0j, 1 + 0j, 1 - 0j, 1 + 0j, 1 - 0j])
        p1 = np.array([-2*np.pi*5*1 + 2*np.pi*5*1j, -2*np.pi*5*1 - 2*np.pi*5*1j, -1.99*np.pi*5*1 + 1.99*np.pi*5*1j, -1.99*np.pi*5*1 - 1.99*np.pi*5*1j,
                    -2*np.pi*5*1 + 2*np.pi*5*1j, -2*np.pi*5*1 - 2*np.pi*5*1j, -2*np.pi*5*1 + 2*np.pi*5*1j, -2*np.pi*5*1 - 2*np.pi*5*1j, -2*np.pi*5*1 + 2*np.pi*5*1j, -2*np.pi*5*1 - 2*np.pi*5*1j,
                    -2*np.pi*40*1 + 2*np.pi*40*1j, -2*np.pi*40*1 - 2*np.pi*40*1j, -2*np.pi*40*1 + 2*np.pi*40*1j, -2*np.pi*40*1 - 2*np.pi*40*1j,
                    -2*np.pi*40*1 + 2*np.pi*40*1j, -2*np.pi*40*1 - 2*np.pi*40*1j, -1.99*np.pi*40*1 + 1.99*np.pi*40*1j, -1.99*np.pi*40*1 - 1.99*np.pi*40*1j,
                    -2*np.pi*40*1 + 2*np.pi*40*1j, -2*np.pi*40*1 - 2*np.pi*40*1j, -2*np.pi*40*1 + 2*np.pi*40*1j, -2*np.pi*40*1 - 2*np.pi*40*1j, -2*np.pi*40*1 + 2*np.pi*40*1j, -2*np.pi*40*1 - 2*np.pi*40*1j])
        k1 = 1.2e31

        [num, den] = signal.zpk2tf(z1, p1, k1)
        self.band_pass = control.tf2ss(control.TransferFunction(num, den))


    def sample(self, strain_noise=None):
        
        if strain_noise is not None:
            assert np.isscalar(strain_noise)
            t, output, x = control.forced_response(self.band_pass, U=np.array([self.last_strain_input, strain_noise]),
                                           T=[0, 1./self.fs], X0=self.band_pass_state)
            self.last_strain_input = strain_noise
            self.band_pass_state = x[:, 1]

        return output[1]

def open_loop_run(asc_plant, asc_sensing, asc_SS_compensation, asc_controller, low_pass_filter, data, plot_dir):
    asc_plant.reset_counters()

    N = data['duration_batch']*data['sampling_frequency']

    tstP_t = np.zeros((N, 2))
    tstBS_t = np.zeros((N, 2))
    readout_t = np.zeros((N, 2))
    SS_compensation_t = np.zeros((N, 2))    # Sidles-Sigg compensation signal fed back onto test mass
    control_t = np.zeros((N, 2))
    cavity_power_t = np.zeros((N, 1))
    asc_noise_t = np.zeros((N, 1))
    strain_noise_t = np.zeros((N, 1))
    for k in tqdm(range(N-1)):
        tstP_t[k+1, :], tstBS_t[k+1, :], cavity_power_t[k+1, :], asc_noise_t[k+1, :], strain_noise_t[k+1, :] = asc_plant.propagate()
        readout_t[k+1, :] = asc_sensing.sample_readout(input_signal_s=tstP_t[k+1, :])
        SS_compensation_t[k+1, :] = asc_SS_compensation.sample_compensation(asc_plant, input_signal=readout_t[k+1, :])
        control_t[k+1, :] = asc_controller.sample_feedback(input_signal=readout_t[k+1, :])
        if np.all(np.abs(tstP_t[k+1, :]) > 1):
            print('Diverging time series at', np.round(100.*k/N),'%')
            sys.exit(0)

    # -----------------------  Everything following here is just plotting and saving of data ----------------------
    # plot of TST pitch motion and output of linear controller
    for col_idx, plot_name in [(0,"ITM"), (1, "ETM")]:
        plot_psd(tstP_t[:, col_idx], data['duration_fft'], data['sampling_frequency'],
                ylabel='TST P [rad/$\sqrt{\\rm Hz}$]', filename=os.path.join(plot_dir, f'tstP_open_loop_{plot_name}.png'))
        plot_psd(control_t[:, col_idx], data['duration_fft'], data['sampling_frequency'],
                ylabel='Control output [Nm/$\sqrt{\\rm Hz}$]', filename=os.path.join(plot_dir, f'control_output_open_loop_{plot_name}.png'))

    # plot of pitch motion as seen by the soft-mode and hard-mode sensors
    for col_idx, plot_name in [(0,"soft"), (1, "hard")]:
        plot_psd(readout_t[:, col_idx], data['duration_fft'], data['sampling_frequency'],
                ylabel='Control input [rad/$\sqrt{\\rm Hz}$]', filename=os.path.join(plot_dir, f'control_input_open_loop_{plot_name}.png'))


def closed_loop_run(asc_plant, asc_sensing, asc_SS_compensation, asc_controller, postprocessing, data, plot_dir, reference_data_file):
    asc_plant.reset_counters()

    N = data['duration_batch']*data['sampling_frequency']

    # SIGNALS THAT CAN BE OBSERVED AND USED IN A COST FUNCTION
    strain_noise_t = np.zeros((N, 1))       # Strain noise of the GW detector
    readout_t = np.zeros((N, 2))            # readout signals of soft- and hard-mode sensors
    SS_compensation_t = np.zeros((N, 2))    # Sidles-Sigg compensation signal fed back onto test mass
    control_t = np.zeros((N, 2))            # angular-control signals fed back onto the two quad suspensions
    cavity_power_t = np.zeros((N, 1))       # light power inside the arm cavity
    whitened_strain_t = np.zeros((N, 1))
    #filtered_control_t = np.zeros((N, 2))

    # AUXILIARY SIGNALS THAT CANNOT BE OBSERVED
    tstP_t = np.zeros((N, 2))               # pitch motion of two test masses
    tstBS_t = np.zeros((N, 2))              # beam-spot motion on two test masses
    asc_noise_t = np.zeros((N, 1))          # only the ASC contribution to strain noise
    for k in tqdm(range(N-1)):
        tstP_t[k+1, :], tstBS_t[k+1, :], cavity_power_t[k+1, :], asc_noise_t[k+1, :], strain_noise_t[k+1, :] = asc_plant.propagate(pum_input_signal=-control_t[k, :], SS_comp = SS_compensation_t[k, :])
        readout_t[k+1, :] = asc_sensing.sample_readout(input_signal_s=tstP_t[k+1, :])
        SS_compensation_t[k+1, :] = asc_SS_compensation.sample_compensation(asc_plant, input_signal=readout_t[k+1, :])
        control_t[k+1, :] = asc_controller.sample_feedback(input_signal=readout_t[k+1, :])
        #filtered_control_t[k+1, :], bbb = filtering_IIR.sample(input_signal=control_t[k+1, :])
        whitened_strain_t[k+1, :] = postprocessing.sample(strain_noise = strain_noise_t[k+1, 0])
        if np.all(np.abs(tstP_t[k+1, :]) > 1):
            print('Diverging time series at', np.round(100.*k/N),'%')
            sys.exit(0)

    # -----------------------  Everything following here is just plotting and saving of data ----------------------
    L = 3994.5
    R_ITM = 1934
    R_ETM = 2245
    dL_2_strain = np.sqrt(2.)/L
    g1 = 1 - L / R_ITM
    g2 = 1 - L / R_ETM
    r = 0.5 * (g1 - g2 + np.sqrt((g1 - g2) ** 2 + 4))
    local2eigen = np.array([[1, r], [-r, 1]]) / (1 + r ** 2)

    angles_eigen = np.zeros((N, 2))
    for k in range(N):
        angles_eigen[k, :] = local2eigen @ tstP_t[k, :]

    labels1 = ['ASC noise', 'total noise', 'total whitened noise']
    strain_noises = np.hstack((asc_noise_t, strain_noise_t, whitened_strain_t))

    # plot detector data as GW strain noise
    plot_hoft(strain_noises, data['duration_fft'], data['sampling_frequency'],
                reference_data_file=reference_data_file, label = labels1,
                filename=os.path.join(plot_dir, f'StrainNoise.png'))

    # plot detector data as displacement noise
    plot_diff_disp_noise(strain_noises/dL_2_strain, data['duration_fft'], data['sampling_frequency'], label = labels1,
                filename=os.path.join(plot_dir, f'Diff_disp_noise.png'))


    # plot of TST pitch motion and output of linear controller
    for col_idx, plot_name in [(0,"ITM"), (1, "ETM")]:
        plot_psd(control_t[:, col_idx], data['duration_fft'], data['sampling_frequency'],
                ylabel='Control output [Nm/$\sqrt{\\rm Hz}$]', filename=os.path.join(plot_dir, f'control_output_closed_loop_{plot_name}.png'))

    # plot of pitch motion as seen by the soft-mode and hard-mode sensors
    for col_idx, plot_name in [(0,"soft"), (1, "hard")]:
        plot_psd(angles_eigen[:, col_idx], data['duration_fft'], data['sampling_frequency'],
                ylabel='TST P [rad/$\sqrt{\\rm Hz}$]', filename=os.path.join(plot_dir, f'tstP_closed_loop_{plot_name}.png'))   
        plot_psd(readout_t[:, col_idx], data['duration_fft'], data['sampling_frequency'],
                ylabel='Control input [rad/$\sqrt{\\rm Hz}$]', filename=os.path.join(plot_dir, f'control_input_closed_loop_{plot_name}.png'))

    np.savetxt(os.path.join(plot_dir, "asc_noise.csv"), asc_noise_t, delimiter=' ')
    np.savetxt(os.path.join(plot_dir, "strain_noise.csv"), strain_noise_t, delimiter=' ')
    np.savetxt(os.path.join(plot_dir, "whitened_strain_noise.csv"), whitened_strain_t, delimiter=' ')
    np.savetxt(os.path.join(plot_dir, "cavity_power.csv"), cavity_power_t, delimiter=' ')
    np.savetxt(os.path.join(plot_dir, "control_ITM_ETM.csv"), control_t, delimiter=' ')
    np.savetxt(os.path.join(plot_dir, "SS_compensation.csv"), SS_compensation_t, delimiter=' ')
    np.savetxt(os.path.join(plot_dir, "BSM_ITM_ETM.csv"), tstBS_t, delimiter=' ')
    np.savetxt(os.path.join(plot_dir, "ITM_ETM_angle.csv"), tstP_t, delimiter=' ')
    np.savetxt(os.path.join(plot_dir, "angles_eigen.csv"), angles_eigen, delimiter=' ')
    np.savetxt(os.path.join(plot_dir, "control_input.csv"), readout_t, delimiter=' ')
