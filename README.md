# FMCW Beyond-Nyquist Analysis 

This repository contains a collection of MATLAB scripts designed for Frequency Modulated Continuous Wave (FMCW) signal processing analysis. Implementing and analyzing methods for beyond Nyquist target detection.

## Repository Files Overview

- **`RadarAnalysis_RCS_CFAR.m`**  
  Provides Radar Analysis within Nyquist limits, covering system diagnostics, 1D/2D FFT profiles, multi-target resolution matrices, Radar Cross Section (RCS) scaling, target variations with noise addition (same range/different Doppler and same Doppler/different range), and Cell-Averaging CFAR detection.

- **`BeyondNyquist_matrix_spectrogram.m`**  
  Demonstrates FMCW range aliasing proofs (comparing within-Nyquist vs. beyond-Nyquist targets), IFF likelihood surface estimation, matrix-based analysis, and multi-target range detection by analyzing the spectrogram gap to detect the delay.

- **`multiTarget_fft_iff.m`**  
  Resolves multiple targets beyond Nyquist limits by combining 2D Fast Fourier Transform (FFT) rough binning with iterative IFF refinement and target subtraction.

- **`multiTarget_mf_iff.m`**  
  Combines Matched Filtering (MF) coarse range profiling with IFF fine-range likelihood optimization for multi-target FMCW scenarios.

- **`iff_noise_monteCarlo.m`**  
  ### Unambiguous Range–Velocity Estimation in FMCW Radar (FFT vs. Proposed FFT + IFF)

  MATLAB simulation comparing **Standard 2D FFT** against the **Proposed FFT + IFF (Instantaneous Frequency Filtering)** method for multi-target range and velocity estimation in a 77 GHz FMCW radar.

  #### Core Problem & Solution
  - **Why Pure FFT Fails (Aliasing Issue):** When targets sit beyond the Nyquist unambiguous range ($R_{\text{Nyquist}} \approx 235\text{ m}$ at $F_s = 60\text{ MHz}$), their beat frequencies exceed $F_s/2$ and fold into the baseband spectrum. Standard 2D FFT peak picking only reads the folded range ($R_{\text{alias}}$) and cannot tell whether a peak came from inside the first Nyquist zone or wrapped over from a farther range, leading to large range errors.
  - **How Proposed FFT + IFF Resolves It:**
    1. **Candidate Range Generation & Selection:** From each detected folded range $R_{\text{alias}}$, the algorithm builds unfolded candidate ranges $R_{\text{cand}} = R_{\text{alias}} + k \cdot R_{\text{Nyquist}}$ (up to `max_search_range = 1000 m`), pairs them with local candidate velocities around the RDM peak, and scores every `(candidate range, candidate velocity)` pair with a coherent 2D matched filter to pick the unambiguous range zone.
    2. **Successive Interference Cancellation & Iterative Refinement:** Refines `(R, V)` sub-bin via multi-stage search (`refine_target`), subtracts the dominant estimated target from the residual so weaker or nearby targets can be detected next.
    3. **IFF Refinement:** Isolates each target by removing the other estimated targets and maximizes a wrapped Gaussian log-likelihood over consecutive sample phase differences (`iff_likelihood`) to fine-tune range and velocity.
  - **Realistic Analog Front-End:** Simulates at **480 MHz (`8x` of 60 MHz)** so the **25 MHz** Butterworth IF filter acts on the true beat frequency before `1:8:end` decimation introduces ADC aliasing—allowing a common 25 MHz IF filter across both within-Nyquist and beyond-Nyquist cases.

  #### How to Run
  1. Open the script in MATLAB (Signal Processing Toolbox required; Parallel Computing Toolbox optional for `parfor`).
  2. In **Section 2**, select **Case 1 (`Within Nyquist`)** or **Case 2 (`Beyond Nyquist`)**.
  3. Run the script to generate **Range/Velocity RMSE vs. SNR** (`-30 dB` to `+30 dB`) and **Range Error CDF** (`10 dB` SNR) plots comparing both methods.

## Requirements

- **MATLAB** 
- **Phased Array System Toolbox** (Required for `phased.FMCWWaveform` and `delayseq`)
- **Parallel Computing Toolbox** (Required for `parfor`)
