clear; clc; close all;

f_true = @(x) x .* sin(x);

X_test = linspace(0, 10, 500)';
X_train = [0.5; 2.2; 4.0; 6.6; 9.2];
y_train = f_true(X_train);
y_best = min(y_train);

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

z = (y_best - mu) ./ sigma;
ei = (y_best - mu) .* normcdf(z) + sigma .* normpdf(z);
ei(sigma < 1e-4) = 0;

[max_ei, idx] = max(ei);
X_next = X_test(idx);

figure('Color', 'w');
set(gcf, 'Position', [300, 100, 620, 400]);
hold on; box on;

color_ei = [0.0, 0.447, 0.741];
h_ei = plot(X_test, ei, '-', 'Color', color_ei, 'LineWidth', 2.3);

h_next = plot(X_next, max_ei, 'o', ...
    'MarkerSize', 8.0, ...
    'MarkerFaceColor', 'w', ...
    'MarkerEdgeColor', 'k', ...
    'LineWidth', 1.4);

line([X_next, X_next], [0, max_ei], ...
    'Color', [0.4, 0.4, 0.4], ...
    'LineStyle', '--', ...
    'LineWidth', 1.0, ...
    'HandleVisibility', 'off');

xlim([0, 10]);
ylim([0, max(ei) * 1.45]);
grid on;

set(gca, 'GridColor', [0.85, 0.85, 0.85], 'GridAlpha', 0.6);
set(gca, 'FontName', 'Times New Roman', 'FontSize', 12, 'LineWidth', 1.0);
set(gca, 'TickDir', 'in', 'Layer', 'top');
set(gca, 'Box', 'on', 'XColor', 'k', 'YColor', 'k', 'LineWidth', 1.3);
xlabel('');
ylabel('');

legend([h_ei, h_next], ...
    {'EI function', 'next infill sample $\textbf{\textit{x}}^{(n+1)}$'}, ...
    'Location', 'northwest', ...
    'Interpreter', 'latex', ...
    'FontSize', 11);

hold off;
exportgraphics(gcf, 'Figure_2_EI_Matern.pdf', 'ContentType', 'vector');
