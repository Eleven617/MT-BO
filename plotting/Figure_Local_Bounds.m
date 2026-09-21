clear; clc; close all;

script_dir = fileparts(mfilename('fullpath'));
demo = MTBO_Figure3_Data(10);

red = [0.90, 0.05, 0.05];
gray = [0.82, 0.82, 0.82];

fig = figure('Units', 'pixels', 'Position', [100, 100, 880, 760], ...
    'Color', 'w', 'Visible', 'off');
ax = axes(fig);
hold(ax, 'on');
box(ax, 'on');
grid(ax, 'on');

plot(ax, demo.sample_x(:, 1), demo.sample_x(:, 2), 'o', ...
    'MarkerSize', 4.6, 'MarkerFaceColor', [0.92, 0.92, 0.92], ...
    'MarkerEdgeColor', gray);

for i = 1:demo.q
    local_model = demo.local(i);
    lower = local_model.lower;
    upper = local_model.upper;

    fill(ax, [lower(1), upper(1), upper(1), lower(1)], ...
        [lower(2), lower(2), upper(2), upper(2)], red, ...
        'FaceAlpha', 0.03, 'EdgeColor', red, 'LineWidth', 1.8, ...
        'LineStyle', '--');
    plot(ax, local_model.x(:, 1), local_model.x(:, 2), 'o', ...
        'MarkerSize', 6.8, 'MarkerFaceColor', 'w', ...
        'MarkerEdgeColor', red, 'LineWidth', 1.3);
    plot(ax, local_model.target_x(1), local_model.target_x(2), 'p', ...
        'MarkerSize', 14, 'MarkerFaceColor', red, 'MarkerEdgeColor', 'k', ...
        'LineWidth', 1.2);
end

set(ax, 'TickLabelInterpreter', 'latex', 'FontSize', 15, 'LineWidth', 1.2, ...
    'Position', [0.11, 0.12, 0.82, 0.82]);
xlabel(ax, '$x_1$', 'Interpreter', 'latex', 'FontSize', 34);
ylabel(ax, '$x_2$', 'Interpreter', 'latex', 'FontSize', 34);
axis(ax, [0, 10, 0, 10]);
axis(ax, 'square');

exportgraphics(fig, fullfile(script_dir, 'Figure_Local_Bounds.pdf'), ...
    'ContentType', 'vector', 'BackgroundColor', 'white');
close(fig);
