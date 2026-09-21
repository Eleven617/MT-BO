clear; clc; close all;

f_true = @(x) x .* sin(x);

X_test = linspace(0, 10, 500)';
y_true = f_true(X_test);

X_train = [0.5; 2.2; 4.0; 6.6; 9.2];
y_train = f_true(X_train);

length_scale = 1.0;
sigma_f = 2.5;

matern52_kernel = @(X1, X2) sigma_f^2 * ...
    (1 + sqrt(5) * pdist2(X1, X2) / length_scale + ...
    5 * pdist2(X1, X2).^2 / (3 * length_scale^2)) .* ...
    exp(-sqrt(5) * pdist2(X1, X2) / length_scale);

K = matern52_kernel(X_train, X_train);
Ks = matern52_kernel(X_test, X_train);
Kss = matern52_kernel(X_test, X_test);

noise = 1e-6;
K_inv = inv(K + noise * eye(size(K)));

mu = Ks * K_inv * y_train;
variance = diag(Kss - Ks * K_inv * Ks');
sigma = sqrt(max(0, variance));

lower_bound = mu - sigma;
upper_bound = mu + sigma;

figure('Color', 'w');
set(gcf, 'Position', [300, 500, 620, 400]);
hold on; box on;

fill_X = [X_test; flipud(X_test)];
fill_y = [upper_bound; flipud(lower_bound)];
color_uncertainty = [0.88, 0.94, 0.99];
h_bounds = fill(fill_X, fill_y, color_uncertainty, 'EdgeColor', 'none');

h_true = plot(X_test, y_true, 'k-', 'LineWidth', 2.3);
color_gp_mean = [0.0, 0.447, 0.741];
h_mean = plot(X_test, mu, '--', 'Color', color_gp_mean, 'LineWidth', 2.3);

h_obs = plot(X_train, y_train, 'o', ...
    'MarkerSize', 8.0, ...
    'MarkerFaceColor', 'w', ...
    'MarkerEdgeColor', 'k', ...
    'LineWidth', 1.4);

xlim([0, 10]);
ylim([-6, 10]);
grid on;

set(gca, 'GridColor', [0.85, 0.85, 0.85], 'GridAlpha', 0.6);
set(gca, 'FontName', 'Times New Roman', 'FontSize', 12, 'LineWidth', 1.0);
set(gca, 'TickDir', 'in', 'Layer', 'top');
set(gca, 'Box', 'on', 'XColor', 'k', 'YColor', 'k', 'LineWidth', 1.3);
xlabel('');
ylabel('');

legend([h_true, h_obs, h_mean, h_bounds], ...
    {'Real objective $f(x)$', ...
    'Observations', ...
    'GP mean $\mu(x)$', ...
    'Confidence bounds $\mu(x) \pm \sigma(x)$'}, ...
    'Location', 'northwest', ...
    'Interpreter', 'latex', ...
    'FontSize', 11);

hold off;
exportgraphics(gcf, 'Figure_1_GP_Matern.pdf', 'ContentType', 'vector');

