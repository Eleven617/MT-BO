clear; clc; close all;

script_dir = fileparts(mfilename('fullpath'));
demo = MTBO_Figure3_Data(10);

red = [0.90, 0.05, 0.05];
global_lower = demo.global_lower;
global_upper = demo.global_upper;
view_azimuth = -45;
view_elevation = 28;

for i = 1:demo.q
    local_model = demo.local(i);
    panel_ei_values = [local_model.ei(:); local_model.query_ei];
    panel_z_upper = max(1e-6, 1.15 * max(panel_ei_values));
    marker_offset = 0.012 * panel_z_upper;
    fig = figure('Units', 'pixels', 'Position', [100, 100, 850, 850], ...
        'Color', 'w', 'Visible', 'off');
    ax = axes(fig);
    
    hold(ax, 'on');

    surf(ax, [global_lower(1), global_upper(1); global_lower(1), global_upper(1)], ...
        [global_lower(2), global_lower(2); global_upper(2), global_upper(2)], ...
        zeros(2), 'FaceColor', [0.98, 0.98, 0.98], 'EdgeColor', 'none');

    local_lower = local_model.lower;
    local_upper = local_model.upper;
    region_x = [local_lower(1), local_upper(1), local_upper(1), local_lower(1), local_lower(1)];
    region_y = [local_lower(2), local_lower(2), local_upper(2), local_upper(2), local_lower(2)];
    surf(ax, local_model.x1_grid, local_model.x2_grid, local_model.ei, ...
        'EdgeColor', 'none', 'FaceAlpha', 1.0);
    colormap(ax, viridis_like(256));
    plot3(ax, region_x, region_y, zeros(size(region_x)), '-', ...
        'Color', red, 'LineStyle', '--', 'LineWidth', 1.5);

    plot3(ax, local_model.x(:, 1), local_model.x(:, 2), ...
        local_model.local_ei + marker_offset, 'o', ...
        'MarkerSize', 6.8, 'MarkerFaceColor', 'w', ...
        'MarkerEdgeColor', red, 'LineWidth', 1.3);
    plot3(ax, local_model.target_x(1), local_model.target_x(2), ...
        local_model.target_ei + marker_offset, 'p', ...
        'MarkerSize', 14, 'MarkerFaceColor', red, ...
        'MarkerEdgeColor', 'k', 'LineWidth', 1.2);
    plot3(ax, local_model.query_x(1), local_model.query_x(2), ...
        local_model.query_ei + marker_offset, 'o', ...
        'MarkerSize', 8, 'MarkerFaceColor', 'k', ...
        'MarkerEdgeColor', 'w', 'LineWidth', 1.0);

    xlim(ax, [global_lower(1), global_upper(1)]);
    ylim(ax, [global_lower(2), global_upper(2)]);
    zlim(ax, [0, panel_z_upper + 2 * marker_offset]);
    set(ax, 'FontSize', 13, 'LineWidth', 1.0, ...
        'TickLabelInterpreter', 'latex', 'Position', [0.07, 0.11, 0.88, 0.81]);
    xlabel(ax, '$x_1$', 'Interpreter', 'latex', 'FontSize', 30);
    ylabel(ax, '$x_2$', 'Interpreter', 'latex', 'FontSize', 30);
    zlabel(ax, '$\mathrm{EI}$', 'Interpreter', 'latex', 'FontSize', 30);
    grid(ax, 'on');
    box(ax, 'on');
    axis(ax, 'vis3d');
    view(ax, view_azimuth, view_elevation);
    camva(ax, 11);

    output_name = sprintf('MT_EI_Subplot_%d.pdf', i);
    exportgraphics(fig, fullfile(script_dir, output_name), ...
        'ContentType', 'image', 'Resolution', 300, 'BackgroundColor', 'white');
    close(fig);
end

function cmap = viridis_like(n)
anchors = [
    0.2670, 0.0049, 0.3294
    0.2297, 0.3224, 0.5457
    0.1276, 0.5669, 0.5506
    0.3692, 0.7889, 0.3829
    0.9932, 0.9062, 0.1439
];
t = linspace(0, 1, size(anchors, 1));
tq = linspace(0, 1, n);
cmap = [interp1(t, anchors(:, 1), tq)', interp1(t, anchors(:, 2), tq)', ...
        interp1(t, anchors(:, 3), tq)'];
end
