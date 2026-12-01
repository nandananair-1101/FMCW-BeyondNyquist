clear;
clc;
close all;
tic;

%% 1. SYSTEM PARAMETERS
% Core 77 GHz FMCW waveform & sampling setup. Notice R_nyquist is set by Fs/2,
% so targets beyond R_nyquist fold in range and wrap in beat frequency at the ADC.
c = 3e8;
fc = 77e9;
lambda = c/fc;
delta_R = 0.2;
B = c/(2*delta_R);
Fs = 60e6;
N_samples = 2350;
Tc = N_samples/Fs;
S = B/Tc;
N_chirps = 64;
R_nyquist = (c * Fs/2) / (2 * S);
fprintf('System Nyquist Unambiguous Range: %.1f m\n', R_nyquist);

%% 2. SELECT CASE 
% Switch between Case 1 and Case 2 to test within-Nyquist vs. beyond-Nyquist targets.
% CASE 1: WITHIN NYQUIST 
scenario_name = 'Within Nyquist';
target_Rs = [45.0, 77.0, 130.0, 200.0, 220.0];
target_vs = [-5.0, -10.0, -15.0, 5.0, 15.0];

% CASE 2: BEYOND NYQUIST 
 %scenario_name = 'Beyond Nyquist';
 %target_Rs = [350.0, 440.0, 550.0, 580.0, 610.0];
 %target_vs = [-5.0, -10.0, -15.0, 5.0, 15.0];

snr_vec = -30:5:30;               
num_monte_carlo = 30;
use_radar_eq = true;               % true: 1/R^2 voltage scaling (1/R^4 power); false: equal target amplitudes

%% 3. ANALOG FRONT END
% Run the IF filter on an 8x oversampled grid (480 MHz) so beyond-Nyquist beat
% frequencies are filtered at their true frequency before 60 MHz decimation folds them.
fc_if_filter = 25e6;
L_os   = 8;                        % oversampling factor before ADC decimation
Fs_sim = L_os * Fs;
[b_if, a_if] = butter(2, fc_if_filter / (Fs_sim/2), 'low');   % 2nd-order Butterworth IF lowpass

%% 4. PRE-CALCULATE AXES & CONSTANTS 
n_fft_range = 4096;
n_fft_doppler = 128;
max_search_range = 1000.0;
max_k = floor(max_search_range / R_nyquist);

range_win = hann(N_samples);
doppler_win = hann(N_chirps)';

fft_freq_axis = (0 : n_fft_range-1)' * (Fs / n_fft_range);
fft_range_axis = fft_freq_axis * c / (2 * S);
PRF = 1 / Tc;
doppler_freqs = (-n_fft_doppler/2 : n_fft_doppler/2 - 1) * (PRF / n_fft_doppler);
rdm_velocity_axis = doppler_freqs * (lambda / 2);
v_offsets = -1.2:0.2:1.2;          % local velocity offsets searched around the RDM Doppler peak

N_total = N_samples * N_chirps;
t_total = (0:N_total-1)' / Fs;
t_f_sim = (0:N_samples*L_os-1)' / Fs_sim;
slow_t  = (0:N_chirps-1) * Tc;

%% 5. SCENARIO SETUP
[target_Rs, so] = sort(target_Rs);    
target_vs = target_vs(so);
num_targets = length(target_Rs);

R_ref = min(target_Rs);
amp_true = ones(1, num_targets);
if use_radar_eq
    amp_true = (R_ref ./ target_Rs).^2;
end

% Build the noiseless oversampled beat signal across all chirps
X_clean_sim = zeros(N_samples*L_os, N_chirps);
for k = 1:num_targets
    tau_k = 2 * target_Rs(k) / c;
    fd_k  = 2 * target_vs(k) / lambda;
    beat_k = amp_true(k) * (t_f_sim >= tau_k) .* exp(1j*2*pi*(S*tau_k*t_f_sim - 0.5*S*tau_k^2));
    X_clean_sim = X_clean_sim + beat_k * exp(-1j*2*pi*fd_k*slow_t);
end
if use_radar_eq
    P_sig = 1;                                 % reference power from a unit-amplitude target at R_ref
else
    P_sig = mean(abs(X_clean_sim(:)).^2);      % average signal power across the chirp matrix
end

rmse_pure_fft_range_agg = zeros(length(snr_vec), 1);
rmse_iff_range_agg      = zeros(length(snr_vec), 1);
rmse_pure_fft_vel_agg   = zeros(length(snr_vec), 1);
rmse_iff_vel_agg        = zeros(length(snr_vec), 1);
cdf_err_fft_r_10db = [];
cdf_err_iff_r_10db = [];
total_time_fft = 0;
total_time_iff = 0;

%% MONTE CARLO OVER SNR
for snr_idx = 1:length(snr_vec)
    current_snr = snr_vec(snr_idx);
    fprintf('\n[%s] Monte Carlo for SNR = %d dB...\n', scenario_name, current_snr);

    err_fft_r_mc = zeros(num_monte_carlo, 1);
    err_iff_r_mc = zeros(num_monte_carlo, 1);
    err_fft_v_mc = zeros(num_monte_carlo, 1);
    err_iff_v_mc = zeros(num_monte_carlo, 1);
    time_fft_mc = zeros(1, num_monte_carlo);
    time_iff_mc = zeros(1, num_monte_carlo);
    local_err_fft_r = cell(num_monte_carlo, 1);
    local_err_iff_r = cell(num_monte_carlo, 1);

    snr_lin = 10^(current_snr/10);
    noise_var_sim = (P_sig / snr_lin) * L_os;

    parfor mc = 1:num_monte_carlo
        % add noise -> filter at true freq (480 MHz) -> decimate to Fs (aliasing happens here)
        noise_sim = sqrt(noise_var_sim/2) * (randn(size(X_clean_sim)) + 1j*randn(size(X_clean_sim)));
        x_analog  = X_clean_sim + noise_sim;
        x_if      = reshape(filter(b_if, a_if, x_analog(:)), size(X_clean_sim));
        Mix_adc   = x_if(1:L_os:end, :);          % drop 7 of 8 samples to simulate 60 MHz ADC sampling
        local_mix = Mix_adc(:);

        %% COMMON RDM GENERATION & NOISE ESTIMATION 
        Mix_matrix = reshape(local_mix, N_samples, N_chirps);
        Mix_windowed = Mix_matrix .* range_win .* doppler_win;
        RDM_range = fft(Mix_windowed, n_fft_range, 1);
        RDM_pure = abs(fftshift(fft(RDM_range, n_fft_doppler, 2), 2));

        % median-based noise floor estimate used to scale local IFF search bounds
        noise_floor_est = median(abs(RDM_pure(:))) / 0.6745;
        peak_signal_val = max(RDM_pure(:));
        blind_est_snr = max(1, peak_signal_val / (noise_floor_est + eps));
        blind_sigma_scale = max(1e-4, 0.4 / sqrt(blind_est_snr));

        %% METHOD 1: STANDARD PURE FFT 
        %peak picking on the RDM without range-ambiguity unwrapping
        t1 = tic;
        raw_fft_ranges = zeros(1, num_targets);
        raw_fft_vels   = zeros(1, num_targets);
        temp_RDM = RDM_pure;
        for i = 1:num_targets
            [~, max_lin_idx] = max(temp_RDM(:));
            [r_bin, c_bin] = ind2sub(size(temp_RDM), max_lin_idx);
            raw_fft_ranges(i) = fft_range_axis(r_bin);
            raw_fft_vels(i)   = -rdm_velocity_axis(c_bin);
            % Blank out nearby range bins so the same strong target isn't picked twice
            temp_RDM(max(1, r_bin-5):min(n_fft_range, r_bin+5), :) = 0;
        end
        [pure_fft_detected_ranges, sort_fft] = sort(raw_fft_ranges);
        pure_fft_detected_vels = raw_fft_vels(sort_fft);
        time_fft_mc(mc) = toc(t1);

        %% METHOD 2: FFT + IFF 
        % Stage 1 (CLEAN / OMP): unwrap ambiguous range candidates, refine (R, V), and subtract each target
        t2 = tic;
        rough_R = zeros(1, num_targets);
        rough_V = zeros(1, num_targets);
        amp_hat = zeros(1, num_targets);
        residual = reshape(local_mix, N_samples, N_chirps);

        for i = 1:num_targets
            Rw = residual .* range_win .* doppler_win;
            RDM_r = abs(fftshift(fft(fft(Rw, n_fft_range, 1), n_fft_doppler, 2), 2));
            [~, idx_r] = max(RDM_r(:));
            [r_bin_r, c_bin_r] = ind2sub(size(RDM_r), idx_r);

            R_alias = fft_range_axis(r_bin_r);
            v_rdm   = -rdm_velocity_axis(c_bin_r);     

            % Generate all unambiguous range hypotheses that fold to R_alias modulo R_nyquist
            cand_R = R_alias + (0:max_k) * R_nyquist;
            cand_R = cand_R(cand_R <= max_search_range);
            cand_V = v_rdm + v_offsets;
            W = exp(-1j*2*pi*(2*cand_V(:)/lambda) * slow_t);   % numV x N_chirps

            best_metric = -inf;
            best_r = cand_R(1); best_v = cand_V(1);
            best_u = []; best_w = []; best_a = 0;
            for ir = 1:numel(cand_R)
                u = fast_time_template(cand_R(ir), N_samples, Fs, S, c);
                P = u' * residual;                        % fast-time matched output per chirp
                nrm = sum(abs(u).^2) * N_chirps;
                scores = abs(conj(W) * P.') / sqrt(nrm);  % coherent joint range-velocity score
                [m_val, iv_best] = max(scores);
                if m_val > best_metric
                    best_metric = m_val;
                    best_r = cand_R(ir);
                    best_v = cand_V(iv_best);
                    best_u = u;
                    best_w = W(iv_best, :);
                    best_a = (P * best_w') / nrm;         % least-squares complex amplitude estimate
                end
            end

            [best_r, best_v, best_a, best_u, best_w] = refine_target(residual, best_r, best_v, ...
                N_samples, N_chirps, Fs, S, c, Tc, lambda);

            rough_R(i) = best_r;
            rough_V(i) = best_v;
            amp_hat(i) = best_a;
            % Cancel the estimated target before searching for the next one
            residual = residual - best_a * (best_u * best_w);
        end

        % Re-estimation passes: restore one target at a time so interference from other targets is reduced
        for ref_pass = 1:2
            for i = 1:num_targets
                T_i = fast_time_template(rough_R(i), N_samples, Fs, S, c) * ...
                      slow_time_template(rough_V(i), N_chirps, Tc, lambda);
                residual = residual + amp_hat(i) * T_i;
                [rough_R(i), rough_V(i), amp_hat(i), u_i, w_i] = refine_target(residual, rough_R(i), rough_V(i), ...
                    N_samples, N_chirps, Fs, S, c, Tc, lambda);
                residual = residual - amp_hat(i) * (u_i * w_i);
            end
        end

        [rough_R, sort_idx] = sort(rough_R);
        rough_V = rough_V(sort_idx);
        amp_hat = amp_hat(sort_idx);

        % Stage 2 (IFF): isolate each target and refine R and V using sample-to-sample phase differences
        detected_ranges = zeros(1, num_targets);
        detected_vels   = zeros(1, num_targets);
        K = 5;
        local_mix_mat = reshape(local_mix, N_samples, N_chirps);

        for target_idx = 1:num_targets
            rough_center   = rough_R(target_idx);
            rough_v_center = rough_V(target_idx);

            % Adjust phase noise width using each target's relative amplitude
            blind_snr_k = max(1, blind_est_snr * abs(amp_hat(target_idx)) / max(abs(amp_hat) + eps));
            sigma = max(1e-4, 0.4 / sqrt(blind_snr_k));

            % Subtract all other targets to isolate the current target
            iso = local_mix_mat;
            for other_idx = [1:target_idx-1, target_idx+1:num_targets]
                T_o = fast_time_template(rough_R(other_idx), N_samples, Fs, S, c) * ...
                      slow_time_template(rough_V(other_idx), N_chirps, Tc, lambda);
                iso = iso - amp_hat(other_idx) * T_o;
            end
            iso_vec = iso(:);

            % Instantaneous frequency estimate (in Hz) from consecutive sample phase steps
            zeta_local = angle(iso_vec(2:end) .* conj(iso_vec(1:end-1))) / (2*pi) * Fs;
            t_abs = t_total(1:end-1);
            a_t = S * mod(t_abs, Tc);

            options = optimset('TolX', 1e-8, 'Display', 'off');
            fd_fixed = 2 * rough_v_center / lambda;

            % Refine range first while holding Doppler fixed at the rough estimate
            obj_r = @(R) -iff_likelihood(zeta_local, ...
                mod((a_t - (S * mod(t_abs - (2*R/c), Tc)) + fd_fixed)/Fs + 0.5, 1) - 0.5, ...
                sigma, K);

            span_val = max(0.1, min(2.0, 0.4 / sqrt(blind_snr_k)));
            best_r_refined = fminbnd(obj_r, rough_center - span_val, rough_center + span_val, options);
            detected_ranges(target_idx) = best_r_refined;

           
            tau_locked = 2 * detected_ranges(target_idx) / c;
            a_rx_locked = S * mod(t_abs - tau_locked, Tc);
            a_rx_locked(t_abs < tau_locked) = 0;

            obj_v = @(v) -iff_likelihood(zeta_local, ...
                mod((a_t - a_rx_locked + (2*v/lambda))/Fs + 0.5, 1) - 0.5, ...
                sigma, K);

            best_v_refined = fminbnd(obj_v, rough_v_center - span_val, rough_v_center + span_val, options);
            detected_vels(target_idx) = best_v_refined;
        end
        time_iff_mc(mc) = toc(t2);

        %% ERROR CALCULATION
        err_fft_r_mc(mc) = mean((pure_fft_detected_ranges - target_Rs).^2);
        err_iff_r_mc(mc) = mean((detected_ranges - target_Rs).^2);
        err_fft_v_mc(mc) = mean((pure_fft_detected_vels - target_vs).^2);
        err_iff_v_mc(mc) = mean((detected_vels - target_vs).^2);

        local_err_fft_r{mc} = abs(pure_fft_detected_ranges - target_Rs);
        local_err_iff_r{mc} = abs(detected_ranges - target_Rs);
    end

    rmse_pure_fft_range_agg(snr_idx) = sqrt(mean(err_fft_r_mc));
    rmse_iff_range_agg(snr_idx)      = sqrt(mean(err_iff_r_mc));
    rmse_pure_fft_vel_agg(snr_idx)   = sqrt(mean(err_fft_v_mc));
    rmse_iff_vel_agg(snr_idx)        = sqrt(mean(err_iff_v_mc));

    snr_err_fft_r = horzcat(local_err_fft_r{:});
    snr_err_iff_r = horzcat(local_err_iff_r{:});
    if current_snr == 10
        cdf_err_fft_r_10db = snr_err_fft_r;
        cdf_err_iff_r_10db = snr_err_iff_r;
    end

    total_time_fft = total_time_fft + sum(time_fft_mc);
    total_time_iff = total_time_iff + sum(time_iff_mc);
end

%% RMSE PLOT (per scenario)
figure('Name', scenario_name, 'Color', 'black', 'Position', [100, 100, 1300, 550]);
subplot(1,2,1);
plot(snr_vec, rmse_pure_fft_range_agg, '-o', 'LineWidth', 2, 'MarkerFaceColor', 'auto'); hold on;
plot(snr_vec, rmse_iff_range_agg, '-s', 'LineWidth', 2, 'MarkerFaceColor', 'auto');
grid on; xlim([-35 20]); set(gca, 'YScale', 'log');
xlabel('SNR (dB)', 'Color', 'white'); ylabel('Aggregate Range RMSE (m) [Log Scale]', 'Color', 'white');
title(sprintf('Aggregate Range RMSE (5 Targets) - %s', scenario_name), 'Color', 'white');
legend('Pure Normal FFT', 'Proposed IFF Method', 'Location', 'northeast');
set(gca, 'Color', 'k', 'XColor', 'w', 'YColor', 'w');

subplot(1,2,2);
plot(snr_vec, rmse_pure_fft_vel_agg, '-o', 'LineWidth', 2, 'MarkerFaceColor', 'auto'); hold on;
plot(snr_vec, rmse_iff_vel_agg, '-s', 'LineWidth', 2, 'MarkerFaceColor', 'auto');
grid on; xlim([-35 20]); set(gca, 'YScale', 'log');
xlabel('SNR (dB)', 'Color', 'white'); ylabel('Aggregate Velocity RMSE (m/s) [Log Scale]', 'Color', 'white');
title(sprintf('Aggregate Velocity RMSE (5 Targets) - %s', scenario_name), 'Color', 'white');
legend('Pure Normal FFT', 'Proposed IFF Method', 'Location', 'northeast');
set(gca, 'Color', 'k', 'XColor', 'w', 'YColor', 'w');
set(gcf, 'InvertHardcopy', 'off');

%% CDF PLOT AT FIXED SNR = 10 dB 
figure('Name', [scenario_name ' CDF'], 'Color', 'black', 'Position', [150, 150, 800, 500]);
[x_fft, ~] = sort(cdf_err_fft_r_10db(:));
cdf_fft = (1:length(x_fft))' / length(x_fft);
[x_iff, ~] = sort(cdf_err_iff_r_10db(:));
cdf_iff = (1:length(x_iff))' / length(x_iff);
plot(x_fft, cdf_fft, 'm--', 'LineWidth', 2); hold on;
plot(x_iff, cdf_iff, 'c-', 'LineWidth', 2);
grid on;
xlabel('Absolute Range Error (m)', 'Color', 'white');
ylabel('Cumulative Probability (CDF)', 'Color', 'white');
title(sprintf('CDF of Range Errors at SNR = 10 dB - %s', scenario_name), 'Color', 'white');
legend('Pure Normal FFT', 'Proposed IFF Method', 'Location', 'southeast');
set(gca, 'Color', 'k', 'XColor', 'w', 'YColor', 'w');
set(gcf, 'InvertHardcopy', 'off');
elapsed_time = toc;
fprintf('\nTotal elapsed time: %.1f s\n', elapsed_time);

%% 6. LOCAL FUNCTIONS
function [R, V, a, u, w] = refine_target(X, R0, V0, N_samples, N_chirps, Fs, S, c, Tc, lambda)
    hwR = [0.12, 0.012, 0.0012];       % range search half-widths per zoom stage (m)
    hwV = [0.5, 0.05, 0.005];          % velocity search half-widths per zoom stage (m/s)
    R = R0; V = V0;
    w = slow_time_template(V, N_chirps, Tc, lambda);
    slow_idx = (0:N_chirps-1) * Tc;
    for st = 1:3
        Rg = R + hwR(st) * linspace(-1, 1, 25);
        best = -inf; Rb = R; Pb = []; ub = [];
        for ir = 1:numel(Rg)
            ut = fast_time_template(Rg(ir), N_samples, Fs, S, c);
            Pt = ut' * X;
            sc = abs(Pt * w') / sqrt(sum(abs(ut).^2) * N_chirps);
            if sc > best
                best = sc; Rb = Rg(ir); Pb = Pt; ub = ut;
            end
        end
        R = Rb;
        Vg = V + hwV(st) * linspace(-1, 1, 25);
        Wg = exp(-1j*2*pi*(2*Vg(:)/lambda) * slow_idx);
        scv = abs(conj(Wg) * Pb.') / sqrt(sum(abs(ub).^2) * N_chirps);
        [~, iv] = max(scv);
        V = Vg(iv);
        w = Wg(iv, :);
    end
    u = fast_time_template(R, N_samples, Fs, S, c);
    a = ((u' * X) * w') / (sum(abs(u).^2) * N_chirps);
end

function u = fast_time_template(R, N_samples, Fs, S, c)
    tau = 2*R/c;
    t_f = (0:N_samples-1)' / Fs;
    u = (t_f >= tau) .* exp(1j*2*pi*S*tau*t_f);
end

function w = slow_time_template(V, N_chirps, Tc, lambda)
    % Chirp-to-chirp Doppler phase (matches mix = tx .* conj(rx))
    w = exp(-1j*2*pi*(2*V/lambda)*(0:N_chirps-1)*Tc);
end

function L = iff_likelihood(zeta, g_norm, sigma, K)
    % Wrapped Gaussian log-likelihood over [-0.5, 0.5] cycles/sample to handle phase wrapping cleanly
    Fs = 60e6;
    zeta_norm = zeta / Fs;
    zeta_wrapped = mod(zeta_norm + 0.5, 1) - 0.5;
    diff = zeta_wrapped - g_norm;
    prob = zeros(size(diff));
    for k = -K:K
        prob = prob + exp(-(diff - k).^2 / (2 * sigma^2));
    end
    L = sum(log(prob + eps));
end
