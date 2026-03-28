import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

# =========================
# 1. Señal de entrada
# =========================
fs = 1000 # Frecuencia de muestreo
t = np.linspace(0, 1, fs, endpoint=False)

# Señal original (dos frecuencias)
signal_clean = np.sin(2*np.pi*50*t) + np.sin(2*np.pi*120*t)

# Ruido
noise = np.random.normal(0, 0.5, t.shape)

# Señal con ruido
signal_noisy = signal_clean + noise

# =========================
# 2. Filtros
# =========================

# Pasa bajos
b_low, a_low = signal.butter(4, 100, btype='low', fs=fs)

# Pasa altos
b_high, a_high = signal.butter(4, 100, btype='high', fs=fs)

# Pasa banda
b_band, a_band = signal.butter(4, [40,150], btype='band', fs=fs)

# =========================
# 3. Aplicar filtros
# =========================
filtered_low = signal.lfilter(b_low, a_low, signal_noisy)
filtered_high = signal.lfilter(b_high, a_high, signal_noisy)
filtered_band = signal.lfilter(b_band, a_band, signal_noisy)

# =========================
# 4. GRÁFICAS DE SEÑALES
# =========================
plt.figure(figsize=(12,10))

plt.subplot(5,1,1)
plt.plot(t, signal_noisy)
plt.title("Señal con ruido")

plt.subplot(5,1,2)
plt.plot(t, filtered_low)
plt.title("Filtro pasa bajos")

plt.subplot(5,1,3)
plt.plot(t, filtered_high)
plt.title("Filtro pasa altos")

plt.subplot(5,1,4)
plt.plot(t, filtered_band)
plt.title("Filtro pasa banda")

plt.subplot(5,1,5)
plt.plot(t, signal_clean)
plt.title("Señal original")

plt.tight_layout()
plt.savefig("senales.png") #  GUARDA imagen
plt.show()


# =========================
# 5. RESPUESTA EN FRECUENCIA
# =========================
plt.figure()

for b, a, label in [
    (b_low, a_low, "Pasa bajos"),
    (b_high, a_high, "Pasa altos"),
    (b_band, a_band, "Pasa banda")
]:
    w, h = signal.freqz(b, a, fs=fs)
    plt.plot(w, abs(h), label=label)

plt.title("Respuesta en frecuencia")
plt.xlabel("Frecuencia (Hz)")
plt.ylabel("Magnitud")
plt.legend()

plt.savefig("frecuencia.png") #  GUARDA imagen
plt.show()