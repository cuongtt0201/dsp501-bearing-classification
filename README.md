# Three-Stage Bearing Health Classification in a Run-to-Failure Setting Using Window-Based FIR Filters, STFT, and Temperature Trends

## Project Overview
This project develops a multi-modal AI system to classify three bearing health stages (**Healthy**, **Degrading**, and **Fault**) under a run-to-failure setting. 

The pipeline integrates:
* **Window-based FIR High-Pass Filter:** Used on vibration signals to filter out low-frequency mechanical noise and prevent misclassification.
* **Short-Time Fourier Transform (STFT):** Conducts spectral analysis on the filtered vibration signals to capture time-frequency characteristics.
* **Statistical Feature Extraction:** Extracted from temperature data to leverage thermal trends that indicate degradation and late-life behavior.

This multi-modal fusion approach overcomes the limitations of using vibration signals alone, particularly near transition boundaries and in late-life phases.
