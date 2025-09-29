import numpy as np
from scipy.signal import firwin, lfilter, fftconvolve
import matplotlib.pyplot as plt

fs = 48000
fc = 2000  # fréquence de coupure du crossover (Hz)
N = 401    # ordre du filtre

# Filtre passe-bas linéaire-phase (Hamming)
b_lp = firwin(N, cutoff=fc, fs=fs, pass_zero='lowpass', window='hamming')

# Filtre passe-haut par inversion spectrale
b_hp = np.copy(b_lp)
b_hp = -b_hp
b_hp[(N-1)//2] += 1.0

# Impulsion test (ou remplacer par IR mesurée : ir = np.loadtxt('ir.txt'))
t = np.arange(0, 0.05, 1/fs)
ir = np.exp(-t*200) * np.sin(2*np.pi*500*t)  # IR synthétique

# Sorties voies basse et haute
out_lp = fftconvolve(ir, b_lp, mode='full')[:len(ir)]
out_hp = fftconvolve(ir, b_hp, mode='full')[:len(ir)]

# FR via FFT
def freq_resp(b, nfft=8192):
    B = np.fft.rfft(b, nfft)
    f = np.fft.rfftfreq(nfft, 1/fs)
    return f, 20*np.log10(np.abs(B)+1e-12)

f, H_lp = freq_resp(b_lp)
_, H_hp = freq_resp(b_hp)
_, H_sum = freq_resp(b_lp + b_hp)

plt.figure(figsize=(8,3))
plt.plot(f, H_lp, label='LP')
plt.plot(f, H_hp, label='HP')
plt.plot(f, H_sum, label='LP + HP', linestyle='--') # On retrouve le signal d'origine
plt.xlim(20, 20000)                                 # plage frequences audibles
plt.xlabel('Hz')
plt.ylabel('Magnitude (dB)')
plt.legend()
plt.title('Réponse en fréquence des filtres')
plt.show()