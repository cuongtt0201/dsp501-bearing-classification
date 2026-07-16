# Preprocessing module for FIR filtering, STFT spectrograms, and temperature statistics.

import numpy as np
from scipy.signal import firwin, lfilter, stft as scipy_stft
from scipy.ndimage import zoom


def design_fir_filter(fs, cutoff=50.0, numtaps=101):
    """
    Design a window-based FIR high-pass filter using a Hamming window.
    """
    nyquist = fs / 2.0
    taps = firwin(numtaps, cutoff / nyquist, pass_zero='highpass', window='hamming')
    return taps


def apply_fir_filter(signal, taps):
    """
    Apply the FIR filter to the signal.
    """
    return lfilter(taps, 1.0, signal)


def sanitize(window):
    """
    Replace NaN/Inf with 0 in a 1-D window, without altering amplitude.
    """
    return np.nan_to_num(window, nan=0.0, posinf=0.0, neginf=0.0)


def sanitize_and_zscore(window, eps=1e-8):
    """
    Replace NaN/Inf with 0, then z-score (zero mean, unit std) a 1-D window.
    """
    window = sanitize(window)
    mean = window.mean()
    std = window.std()
    return (window - mean) / (std + eps)


def compute_window_starts(total_samples, window_samples, hop_samples):
    """
    Return start indices for fixed-length windows covering a signal of
    `total_samples`, given window length and hop (in samples).
    """
    if total_samples < window_samples:
        return np.array([], dtype=np.int64)
    last_start = total_samples - window_samples
    return np.arange(0, last_start + 1, hop_samples, dtype=np.int64)


def generate_stft_spectrogram(signal, fs, n_fft=2048, hop_length=512, out_size=160, eps=1e-8):
    """
    Compute log-magnitude STFT spectrogram (Hann window), resize to
    (out_size, out_size), and apply per-frequency (across-time) z-score
    normalization.
    """
    noverlap = n_fft - hop_length
    _, _, Zxx = scipy_stft(
        signal, fs=fs, window='hann', nperseg=n_fft, noverlap=noverlap,
        boundary=None, padded=False,
    )
    log_mag = np.log1p(np.abs(Zxx))

    zoom_factors = (out_size / log_mag.shape[0], out_size / log_mag.shape[1])
    resized = zoom(log_mag, zoom_factors, order=1)
    resized = resized[:out_size, :out_size]
    if resized.shape != (out_size, out_size):
        pad_h = max(out_size - resized.shape[0], 0)
        pad_w = max(out_size - resized.shape[1], 0)
        resized = np.pad(resized, ((0, pad_h), (0, pad_w)), mode='edge')
        resized = resized[:out_size, :out_size]

    row_mean = resized.mean(axis=1, keepdims=True)
    row_std = resized.std(axis=1, keepdims=True)
    normalized = (resized - row_mean) / (row_std + eps)
    return normalized.astype(np.float32)


def extract_temperature_features(temp_bearing, temp_atmospheric):
    """
    Extract a 6-D statistical feature vector (mean, std, slope per channel)
    from the two temperature channels. Values are sanitized but NOT
    z-scored, since the mean/std themselves are the signal of interest.
    """
    def stats(x):
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        mean = x.mean()
        std = x.std()
        if len(x) >= 2:
            slope = np.polyfit(np.arange(len(x)), x, 1)[0]
        else:
            slope = 0.0
        return mean, std, slope

    b_mean, b_std, b_slope = stats(temp_bearing)
    a_mean, a_std, a_slope = stats(temp_atmospheric)
    return np.array([b_mean, b_std, b_slope, a_mean, a_std, a_slope], dtype=np.float32)


def extract_svm_features(vib_x, vib_y):
    """
    Extract an 8-D handcrafted feature vector for the classical SVM
    baseline: RMS, Kurtosis, Skewness, Crest Factor for each vibration axis.
    """
    def axis_features(x):
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        rms = np.sqrt(np.mean(x ** 2))
        mean = x.mean()
        m2 = np.mean((x - mean) ** 2)
        m3 = np.mean((x - mean) ** 3)
        m4 = np.mean((x - mean) ** 4)
        std = np.sqrt(m2)
        skewness = m3 / (std ** 3 + 1e-8)
        kurt = m4 / (std ** 4 + 1e-8) - 3.0
        peak = np.max(np.abs(x))
        crest = peak / (rms + 1e-8)
        return rms, kurt, skewness, crest

    fx = axis_features(vib_x)
    fy = axis_features(vib_y)
    return np.array([*fx, *fy], dtype=np.float32)
