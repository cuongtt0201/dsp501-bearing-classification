# Preprocessing module for FIR filtering, STFT spectrograms, and temperature statistics.

def design_fir_filter(fs, cutoff=50.0, numtaps=101):
    """
    Design a window-based FIR high-pass filter using Hamming window.
    """
    pass

def apply_fir_filter(signal, taps):
    """
    Apply the FIR filter to the signal.
    """
    pass

def generate_stft_spectrogram(signal, fs, n_fft=2048, hop_length=512):
    """
    Compute log-magnitude STFT spectrogram and resize to 160x160 with normalization.
    """
    pass

def extract_temperature_features(temp_bearing, temp_atmospheric):
    """
    Extract 6-D statistical feature vector (mean, std, slope) from temperature channels.
    """
    pass
