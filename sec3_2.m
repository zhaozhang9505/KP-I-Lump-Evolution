clc; clear; close all;
tic

% Spatial grid
x_min = -10;
x_max = 70;
Lx = x_max - x_min;
Nx = 256*2;
dx = Lx / Nx;
x_nodes = (x_min:dx:x_max-dx).';

y_min = -5;
y_max = 5;
Ly = y_max - y_min;
Ny = 64;
dy = Ly / Ny;
y_nodes = (y_min:dy:y_max-dy).';

[x_grid, y_grid] = meshgrid(x_nodes, y_nodes);

% Fourier modes
kx_modes = (2*pi/Lx)*(-Nx/2:Nx/2-1).';
ky_modes = (2*pi/Ly)*(-Ny/2:Ny/2-1).';
[kx, ky] = meshgrid(kx_modes, ky_modes);
kx = fftshift(kx);
ky = fftshift(ky);

% Time grid
t0 = 0;
t_end = 5;
dt = 0.00025;
t = t0:dt:t_end;
Nt = numel(t);
track_times = t(:);
snapshot_dt = 0.5; % change to 0.05 or 0.2 as needed
snapshot_times = t0:snapshot_dt:t_end;

save_steps = round((snapshot_times - t0) / dt) + 1;
if max(abs(t0 + (save_steps - 1)*dt - snapshot_times)) > 1e-12
    error('snapshot_times must lie on the time grid. Adjust dt or snapshot_dt.')
end

save_mask = false(Nt, 1);
save_mask(save_steps) = true;

% Initial condition
% For the KP-I lump, the physical propagation speed is 3*v.
lump_speed = 10;
speed = lump_speed;
lump_initial = 4*(speed/3) .* (1 - (speed/3).*x_grid.^2 + (speed/3)^2.*y_grid.^2) ...
    ./ (1 + (speed/3).*x_grid.^2 + (speed/3)^2.*y_grid.^2).^2;

line_speed = 2;   % V_s
line_x0 = 10;     % x_s
line_width = sqrt(line_speed)/2;
line_initial = (line_speed/2) .* sech(line_width*(x_grid - line_x0)).^2;
u0 = lump_initial + line_initial;

% 2/3 dealiasing filter
kx_cutoff = (2/3) * max(abs(kx_modes));
ky_cutoff = (2/3) * max(abs(ky_modes));
dealias_filter = double(abs(kx) <= kx_cutoff & abs(ky) <= ky_cutoff);

% Linear propagator
kx_safe = kx;
kx_safe(kx == 0) = 1;
partial_x_inv_uyy = (1i*ky).^2 ./ (1i*kx_safe);
partial_x_inv_uyy(kx == 0) = 0;
linear_symbol = -(1i*kx).^3 + 3*partial_x_inv_uyy;
E = exp(linear_symbol * dt);
E_half = exp(linear_symbol * dt/2);

% Output directory for solution snapshots
output_dir = fullfile(pwd, 'split_rk4_lump_snapshots');
if ~exist(output_dir, 'dir')
    mkdir(output_dir);
else
    old_png = dir(fullfile(output_dir, '*.png'));
    for k = 1:numel(old_png)
        delete(fullfile(output_dir, old_png(k).name));
    end
end

% Allocate dt-level diagnostics
invariants = zeros(Nt, 2);
relative_errors = zeros(Nt, 2);
peak_x = nan(Nt, 1);
peak_y = nan(Nt, 1);
peak_amplitude = nan(Nt, 1);
line_x = nan(Nt, 1);
line_amplitude = nan(Nt, 1);

% Invariants on the periodic FFT grid use the composite trapezoidal rule
u_hat = fft2(u0);
I1_0 = trapz2d_periodic(u0, dx, dy);
I2_0 = trapz2d_periodic(u0.^2, dx, dy);
den1 = max(abs(I1_0), eps);
den2 = max(abs(I2_0), eps);

% Visualization setup for exported snapshots
A_min = -2;
A_max = 15;
solution_figure = figure('Color', 'w', 'Name', 'Split RK4 lump');
solution_axes = axes(solution_figure);
surface_plot = mesh(solution_axes, x_grid, y_grid, u0);
colormap(solution_axes, jet(256));
shading(solution_axes, 'interp');
axis(solution_axes, [x_min x_max y_min y_max A_min A_max]);
caxis(solution_axes, [A_min A_max]);
view(solution_axes, [352.50 28.40]);
x_label = xlabel(solution_axes, 'x', 'Interpreter', 'none');
y_label = ylabel(solution_axes, 'y', 'Interpreter', 'none');
z_label = zlabel(solution_axes, 'u', 'Interpreter', 'none');
set(solution_axes, 'FontSize', 20, 'FontName', 'Times New Roman', 'LabelFontSizeMultiplier', 25/20);
set([x_label, y_label, z_label], 'FontUnits', 'points', 'FontSize', 25, ...
    'FontName', 'Times New Roman', 'FontAngle', 'italic');
title_handle = title(solution_axes, sprintf('\\itt\\rm = %.2f', t0), ...
    'Interpreter', 'tex', 'FontSize', 28, 'FontName', 'Times New Roman');

% Record t = 0 diagnostics
invariants(1, :) = [I1_0, I2_0];
[peak_x(1), peak_y(1), peak_amplitude(1)] = peak_info(u0, x_nodes, y_nodes);
[line_x(1), line_amplitude(1)] = line_soliton_info(u0, x_nodes, y_nodes, t0, line_speed, line_x0);
exportgraphics(solution_figure, fullfile(output_dir, sprintf('kp_per_t_%0.2f.png', t0)), 'Resolution', 600);

fprintf('Progress = %8.3f %% , t = %.4f, I1 = %.16e, I2 = %.16e\n', 0, t0, I1_0, I2_0);

for n = 2:Nt
    u_hat_n = u_hat;
    t_n = t(n);

    N1 = nonlinear_hat(u_hat_n, kx, dealias_filter);
    stage_a = E_half .* (u_hat_n + 0.5*dt*N1);

    N2 = nonlinear_hat(stage_a, kx, dealias_filter);
    stage_b = E_half .* u_hat_n + 0.5*dt*N2;

    N3 = nonlinear_hat(stage_b, kx, dealias_filter);
    stage_c = E .* u_hat_n + dt*E_half.*N3;

    N4 = nonlinear_hat(stage_c, kx, dealias_filter);

    u_hat = E .* u_hat_n + dt*(E.*N1 + 2*E_half.*N2 + 2*E_half.*N3 + N4)/6;

    if ~all(isfinite(u_hat(:)))
        error('Numerical solution blew up. Try reducing dt.')
    end

    u_num = real(ifft2(u_hat));
    I1_n = trapz2d_periodic(u_num, dx, dy);
    I2_n = trapz2d_periodic(u_num.^2, dx, dy);
    invariants(n, :) = [I1_n, I2_n];
    relative_errors(n, 1) = abs(I1_n - I1_0) / den1;
    relative_errors(n, 2) = abs(I2_n - I2_0) / den2;
    [peak_x(n), peak_y(n), peak_amplitude(n)] = peak_info(u_num, x_nodes, y_nodes);
    [line_x(n), line_amplitude(n)] = line_soliton_info(u_num, x_nodes, y_nodes, t_n, line_speed, line_x0);

    if save_mask(n)
        set(surface_plot, 'ZData', u_num, 'CData', u_num);
        title_handle.String = sprintf('\\itt\\rm = %.2f', t_n);
        drawnow;
        exportgraphics(solution_figure, fullfile(output_dir, sprintf('kp_per_t_%0.2f.png', t_n)), 'Resolution', 600);
    end

    if mod(n-1, 50) == 0 || n == Nt
        fprintf('Progress = %8.3f %% , t = %.4f, I1 = %.16e, I2 = %.16e\n', ...
            (n-1)/(Nt-1)*100, t_n, I1_n, I2_n);
    end
end
toc

I1_end = invariants(end, 1);
I2_end = invariants(end, 2);

fprintf('Initial I1 = %.16e\n', I1_0);
fprintf('Initial I2 = %.16e\n', I2_0);
fprintf('Final   I1 = %.16e\n', I1_end);
fprintf('Final   I2 = %.16e\n', I2_end);

line_final_idx = find(isfinite(line_x), 1, 'last');
if ~isempty(line_final_idx)
    line_final_time = track_times(line_final_idx);
    line_final_x = line_x(line_final_idx);
    line_final_amplitude = line_amplitude(line_final_idx);
    line_reference_amplitude = line_speed/2;
    line_shift_from_unperturbed = line_final_x - (line_speed*line_final_time + line_x0);
    fprintf('Final tracked line soliton position: x_line(t = %.16e) = %.16e\n', ...
        line_final_time, line_final_x);
    fprintf('Final tracked line soliton amplitude: A_line(t = %.16e) = %.16e\n', ...
        line_final_time, line_final_amplitude);
    fprintf('Difference from line amplitude %.16e: A_line - %.16e = %.16e\n', ...
        line_reference_amplitude, line_reference_amplitude, ...
        line_final_amplitude - line_reference_amplitude);
    fprintf('Difference from %.16e*t %+.16e: x_line - (%.16e*t %+.16e) = %.16e\n', ...
        line_speed, line_x0, line_speed, line_x0, line_shift_from_unperturbed);
else
    fprintf('Final tracked line soliton position: no finite tracked value was found.\n');
end

fit_start_time = max(t0, t_end - 1);
valid_x = isfinite(track_times) & isfinite(peak_x) & track_times >= fit_start_time;
if nnz(valid_x) >= 2
    x_fit_coef = polyfit(track_times(valid_x), peak_x(valid_x), 1);
    x_fit = polyval(x_fit_coef, track_times);
    fprintf('Linear fit of peak x over t in [%.4f, %.4f]: x(t) = %.16e * t + %.16e\n', ...
        fit_start_time, t_end, x_fit_coef(1), x_fit_coef(2));
else
    x_fit_coef = [nan nan];
    x_fit = nan(size(track_times));
end

chain_b = 2*pi/Ly;
chain_velocity = x_fit_coef(1);
chain_a = nan;
chain_peak_amplitude = nan;
lump_peak_amplitude = nan;
if isfinite(chain_velocity) && chain_velocity > 0
    lump_peak_amplitude = 4*chain_velocity/3;
    fprintf('Lump prediction from fitted velocity: V = %.16e, u_max = %.16e\n', ...
        chain_velocity, lump_peak_amplitude);
end
chain_discriminant = chain_velocity^2 - 12*chain_b^2;
if isfinite(chain_velocity) && chain_discriminant >= 0
    chain_a_squared_candidates = [
        (chain_velocity - sqrt(chain_discriminant))/2;
        (chain_velocity + sqrt(chain_discriminant))/2
    ];
    chain_a_squared_candidates = chain_a_squared_candidates( ...
        isfinite(chain_a_squared_candidates) & ...
        chain_a_squared_candidates > 0 & ...
        chain_a_squared_candidates < chain_b);
    if ~isempty(chain_a_squared_candidates)
        chain_a_squared = min(chain_a_squared_candidates);
        chain_a = sqrt(chain_a_squared);
        chain_peak_amplitude = 2*chain_b*(chain_b + ...
            sqrt(max(chain_b^2 - chain_a^4, 0))) / chain_a^2;
        fprintf('Lump-chain prediction: b = %.16e, a = %.16e, u_max = %.16e\n', ...
            chain_b, chain_a, chain_peak_amplitude);
    end
end

% Invariant curves
invariant_figure = figure('Color', 'w', 'Name', 'Invariant curves');
yyaxis left
plot(track_times, invariants(:, 1), 'b-', 'LineWidth', 1.5)
left_label = ylabel('$$I_M$$', 'Interpreter', 'latex');
yyaxis right
plot(track_times, invariants(:, 2), 'r-', 'LineWidth', 1.5)
right_label = ylabel('$$I_P$$', 'Interpreter', 'latex');
x_label = xlabel('t', 'Interpreter', 'none');
grid on
set(gca, 'FontSize', 20, 'FontName', 'Times New Roman', 'LabelFontSizeMultiplier', 25/20);
set([left_label, right_label], 'FontUnits', 'points', 'FontSize', 25);
set(x_label, 'FontUnits', 'points', 'FontSize', 25, ...
    'FontName', 'Times New Roman', 'FontAngle', 'italic');
exportgraphics(invariant_figure, fullfile(output_dir, 'invariant_curves.png'), 'Resolution', 600);

% Relative error curves
error_figure = figure('Color', 'w', 'Name', 'Invariant errors');
yyaxis left
plot(track_times, relative_errors(:, 1), 'b-', 'LineWidth', 1.5)
left_label = ylabel('$$\delta I_M$$', 'Interpreter', 'latex');
left_error_values = relative_errors(:, 1);
left_error_values = left_error_values(isfinite(left_error_values));
if ~isempty(left_error_values)
    current_limits = ylim;
    left_error_upper = 5e-10;
    if left_error_upper <= current_limits(1)
        left_error_upper = current_limits(2);
    end
    ylim([current_limits(1), left_error_upper]);
end
yyaxis right
plot(track_times, relative_errors(:, 2), 'r-', 'LineWidth', 1.5)
right_label = ylabel('$$\delta I_P$$', 'Interpreter', 'latex');
x_label = xlabel('t', 'Interpreter', 'none');
grid on
set(gca, 'FontSize', 20, 'FontName', 'Times New Roman', 'LabelFontSizeMultiplier', 25/20);
set([left_label, right_label], 'FontUnits', 'points', 'FontSize', 25);
set(x_label, 'FontUnits', 'points', 'FontSize', 25, ...
    'FontName', 'Times New Roman', 'FontAngle', 'italic');
exportgraphics(error_figure, fullfile(output_dir, 'relative_errors.png'), 'Resolution', 600);

% Peak and line-soliton x-coordinate dynamics
x_coordinate_figure = figure('Color', 'w', 'Name', 'Peak and line-soliton x-coordinates');
plot(track_times, peak_x, 'b--', 'LineWidth', 1.5)
hold on
plot(track_times, x_fit, 'r-', 'LineWidth', 1.5)
plot(track_times, line_x, 'Color', [0 0.55 0], 'LineStyle', '--', 'LineWidth', 1.5)
plot(track_times, line_speed*track_times + line_x0, 'Color', [0.49 0.18 0.56], ...
    'LineStyle', '-', 'LineWidth', 2.0)
grid on
x_label = xlabel('t', 'Interpreter', 'none');
y_label = ylabel('$$x(t)$$', 'Interpreter', 'latex');
legend('peak x', sprintf('fit, last 1: x = %.6g t %+.6g', x_fit_coef(1), x_fit_coef(2)), ...
    'tracked line soliton', sprintf('line: x = %.6g t %+.6g', line_speed, line_x0), ...
    'Location', 'best', 'FontSize', 17, 'FontName', 'Times New Roman')
set(gca, 'FontSize', 20, 'FontName', 'Times New Roman', 'LabelFontSizeMultiplier', 25/20);
set(x_label, 'FontUnits', 'points', 'FontSize', 25, ...
    'FontName', 'Times New Roman', 'FontAngle', 'italic');
set(y_label, 'FontUnits', 'points', 'FontSize', 25, 'FontName', 'Times New Roman');
exportgraphics(x_coordinate_figure, fullfile(output_dir, 'tracked_peak_x_coordinate.png'), 'Resolution', 600);

% Peak y-coordinate dynamics
y_coordinate_figure = figure('Color', 'w', 'Name', 'Peak y-coordinate');
plot(track_times, peak_y, 'm-', 'LineWidth', 1.5)
grid on
x_label = xlabel('t', 'Interpreter', 'none');
y_label = ylabel('y coordinate', 'Interpreter', 'none');
set(gca, 'FontSize', 20, 'FontName', 'Times New Roman', 'LabelFontSizeMultiplier', 25/20);
set(x_label, 'FontUnits', 'points', 'FontSize', 25, ...
    'FontName', 'Times New Roman', 'FontAngle', 'italic');
set(y_label, 'FontUnits', 'points', 'FontSize', 25, 'FontName', 'Times New Roman');
exportgraphics(y_coordinate_figure, fullfile(output_dir, 'tracked_peak_y_coordinate.png'), 'Resolution', 600);
%% 

% Peak-amplitude dynamics
amplitude_figure = figure('Color', 'w', 'Name', 'Peak amplitude');
amplitude_plot = plot(track_times, peak_amplitude, 'k-', 'LineWidth', 1.5);
hold on
line_amplitude_plot = plot(track_times, line_amplitude, 'b-.', 'LineWidth', 1.5);
amplitude_limit_values = [peak_amplitude; line_amplitude];
legend_handles = [amplitude_plot, line_amplitude_plot];
legend_entries = {'peak amplitude', 'line-soliton amplitude'};
if isfinite(chain_peak_amplitude)
    prediction_plot = plot(track_times, chain_peak_amplitude*ones(size(track_times)), ...
        'r--', 'LineWidth', 1.5);
    amplitude_limit_values = [amplitude_limit_values; chain_peak_amplitude];
    legend_handles = [legend_handles, prediction_plot];
    legend_entries{end+1} = 'lump-chain prediction';
end
if isfinite(lump_peak_amplitude)
    lump_prediction_plot = plot(track_times, lump_peak_amplitude*ones(size(track_times)), ...
        'g--', 'LineWidth', 1.5);
    amplitude_limit_values = [amplitude_limit_values; lump_peak_amplitude];
    legend_handles = [legend_handles, lump_prediction_plot];
    legend_entries{end+1} = 'lump prediction';
end
legend(legend_handles, legend_entries, 'Location', 'best', ...
    'FontSize', 17, 'FontName', 'Times New Roman');
ylim(padded_limits_absolute(amplitude_limit_values, 1));
grid on
x_label = xlabel('t', 'Interpreter', 'none');
y_label = ylabel('amplitude', 'Interpreter', 'none');
set(gca, 'FontSize', 20, 'FontName', 'Times New Roman', 'LabelFontSizeMultiplier', 25/20);
set(x_label, 'FontUnits', 'points', 'FontSize', 25, ...
    'FontName', 'Times New Roman', 'FontAngle', 'italic');
set(y_label, 'FontUnits', 'points', 'FontSize', 25, 'FontName', 'Times New Roman');
exportgraphics(amplitude_figure, fullfile(output_dir, 'tracked_peak_amplitude.png'), 'Resolution', 600);

function N_hat = nonlinear_hat(u_hat, kx, dealias_filter)
u_num = real(ifft2(u_hat));
u_x = real(ifft2(1i*kx .* u_hat));
N_hat = fft2(-6 * u_num .* u_x);
N_hat = dealias_filter .* N_hat;
end

function [x_peak, y_peak, amplitude] = peak_info(u_num, x_nodes, y_nodes)
y_mask = y_nodes <= 0;
u_lower = u_num(y_mask, :);
[amplitude, linear_idx] = max(u_lower(:));
[row_local, col_idx] = ind2sub(size(u_lower), linear_idx);
y_candidates = y_nodes(y_mask);
x_peak = x_nodes(col_idx);
y_peak = y_candidates(row_local);
end

function [x_line, amplitude] = line_soliton_info(u_num, x_nodes, y_nodes, t_now, line_speed, line_x0)
target_x = line_speed*t_now + line_x0;
window_mask = x_nodes >= target_x - 10 & x_nodes <= target_x + 10;
if ~any(window_mask)
    x_line = nan;
    amplitude = nan;
    return;
end

[~, lower_row] = min(abs(y_nodes - min(y_nodes)));
profile = u_num(lower_row, :);
window_indices = find(window_mask);
window_values = profile(window_indices);
amplitude_threshold = 0.5;

candidate_local = find(window_values(2:end-1) >= window_values(1:end-2) & ...
    window_values(2:end-1) >= window_values(3:end)) + 1;
candidate_local = candidate_local(window_values(candidate_local) > amplitude_threshold);
if isempty(candidate_local)
    [best_value, best_local] = max(window_values);
    if best_value <= amplitude_threshold
        x_line = nan;
        amplitude = nan;
        return;
    end
else
    best_local = candidate_local(1);
end

col_idx = window_indices(best_local);
x_line = x_nodes(col_idx);
amplitude = profile(col_idx);
end

function I = trapz2d_periodic(F, dx, dy)
% Composite trapezoidal rule on the periodic FFT grid.
% Since the duplicated endpoint is omitted, the rule reduces to a weighted sum.
I = sum(F, 'all') * dx * dy;
end

function limits = padded_limits(values, margin_fraction)
values = values(isfinite(values));
if isempty(values)
    limits = [0 1];
    return;
end
scale = max(abs(values));
if scale == 0
    scale = 1;
end
pad = margin_fraction * scale;
limits = [min(values) - pad, max(values) + pad];
if limits(1) == limits(2)
    limits = limits + [-1 1];
end
end

function limits = padded_limits_absolute(values, margin)
values = values(isfinite(values));
if isempty(values)
    limits = [-margin margin];
    return;
end
limits = [min(values) - margin, max(values) + margin];
if limits(1) == limits(2)
    limits = limits + [-margin margin];
end
end
