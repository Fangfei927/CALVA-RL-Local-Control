# tutorial_filter_design.py
from scipy.signal import iirdesign, sosfreqz
import matplotlib.pyplot as plt
import numpy as np

FS = 256.0

def plot_filter(wp, ws, label):
    sos = iirdesign(
        wp=np.array(wp) / (FS/2),
        ws=np.array(ws) / (FS/2),
        gpass=1, gstop=120, output='sos'
    )
    w, h = sosfreqz(sos, worN=10000, fs=FS)
    plt.semilogx(w, 20*np.log10(np.abs(h)+1e-12), label=label)

plt.figure(figsize=(10,5))

# Production reward filter (what we actually use)
plot_filter([12, 30], [5, 45], 'ctrl BP 12-30 Hz (production)')

# What happens if you change the band?
plot_filter([5, 20],  [2, 35], 'ctrl BP 5-20 Hz')
plot_filter([20, 40], [10, 55], 'ctrl BP 20-40 Hz')

# Error LP filter
from scipy.signal import iirdesign as iird
sos_lp = iird(3.05/(FS/2), 8.3/(FS/2), gpass=1, gstop=100, output='sos')
w_lp, h_lp = sosfreqz(sos_lp, worN=10000, fs=FS)
plt.semilogx(w_lp, 20*np.log10(np.abs(h_lp)+1e-12), 
             label='err LP <3 Hz (production)', linestyle='--')

plt.axvspan(12, 30, alpha=0.1, color='royalblue', label='observation band')
plt.axvspan(0.07, 3, alpha=0.1, color='grey', label='control band')
plt.xlim(0.07, 100)
plt.ylim(-150, 5)
plt.xlabel('Frequency [Hz]')
plt.ylabel('Filter gain [dB]')
plt.title('Reward filter design — what frequency bands are we scoring?')
plt.legend(fontsize=8)
plt.grid(True, which='both')
plt.tight_layout()
plt.savefig('tutorial_filter_design.png', dpi=200)
plt.close()
print("Saved: tutorial_filter_design.png")