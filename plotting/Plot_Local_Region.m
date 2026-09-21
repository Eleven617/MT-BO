function Plot_Local_Region()
script_dir = fileparts(mfilename('fullpath'));
if isempty(script_dir)
    script_dir = pwd;
end

num_samples = 160;
num_local_samples = 10;
sample_index = (0:num_samples - 1)';
sample_x = [((sample_index + 0.5) / num_samples) * 10, ...
            arrayfun(@(index) van_der_corput(index, 2), sample_index + 1) * 10];
sample_y = ackley_objective(sample_x);

[~, target_index] = min(sample_y);
target_x = sample_x(target_index, :);

distance_to_target = pairwise_distance(sample_x, target_x);
[~, sorted_indices] = sort(distance_to_target, 'ascend');
local_indices = sorted_indices(1:num_local_samples);
local_x = sample_x(local_indices, :);

neighbor_indices = local_indices(local_indices ~= target_index);
neighbor_x = sample_x(neighbor_indices, :);

region_lower = min(local_x, [], 1);
region_upper = max(local_x, [], 1);
region_polygon = [
    region_lower;
    region_upper(1), region_lower(2);
    region_upper;
    region_lower(1), region_upper(2);
    region_lower
];

link_segments = nan(3 * size(neighbor_x, 1), 2);
for ii = 1:size(neighbor_x, 1)
    row = 3 * (ii - 1) + 1;
    link_segments(row, :) = target_x;
    link_segments(row + 1, :) = neighbor_x(ii, :);
end

write_data(fullfile(script_dir, 'Plot_Local_Region_All.dat'), sample_x);
write_data(fullfile(script_dir, 'Plot_Local_Region_Neighbors.dat'), neighbor_x);
write_data(fullfile(script_dir, 'Plot_Local_Region_Target.dat'), target_x);
write_data(fullfile(script_dir, 'Plot_Local_Region_Bounds.dat'), region_polygon);
write_data(fullfile(script_dir, 'Plot_Local_Region_Links.dat'), link_segments);

% Draw the same marker styles used for Figure 3.
red = [0.90, 0.05, 0.05];
gray = [0.82, 0.82, 0.82];
sample_fill = [0.92, 0.92, 0.92];
plot_limits = [0.4, 4.1, 5.6, 9.7];

% Hide only the three grey samples touching the displayed coordinate frame.
% This display mask does not change target selection or the local region.
frame_samples = [1.90625, 9.6875; 0.53125, 5.625; 4.28125, 6.328125];
visible_sample = ~ismember(sample_x, frame_samples, 'rows');
write_data(fullfile(script_dir, 'Plot_Local_Region_Visible.dat'), sample_x(visible_sample, :));

fig = figure('Units', 'pixels', 'Position', [100, 100, 880, 760], ...
    'Color', 'w', 'Visible', 'off');
ax = axes(fig);
hold(ax, 'on');
box(ax, 'on');

% One local region is shown, centered on the target point.
fill(ax, region_polygon(:, 1), region_polygon(:, 2), red, ...
    'FaceAlpha', 0.03, 'EdgeColor', red, 'LineWidth', 1.8, ...
    'LineStyle', '--', 'HandleVisibility', 'off');

handle_region = plot(ax, nan, nan, '--', 'Color', red, 'LineWidth', 1.8);

plot(ax, link_segments(:, 1), link_segments(:, 2), '--', ...
    'Color', [1.0, 0.35, 0.35], 'LineWidth', 1.1, ...
    'HandleVisibility', 'off');

handle_samples = plot(ax, sample_x(visible_sample, 1), sample_x(visible_sample, 2), 'o', ...
    'MarkerSize', 4.6, 'MarkerFaceColor', sample_fill, ...
    'MarkerEdgeColor', gray);

handle_neighbors = plot(ax, neighbor_x(:, 1), neighbor_x(:, 2), 'o', ...
    'MarkerSize', 6.8, 'MarkerFaceColor', 'w', ...
    'MarkerEdgeColor', red, 'LineWidth', 1.3);

handle_target = plot(ax, target_x(1), target_x(2), 'p', ...
    'MarkerSize', 14, 'MarkerFaceColor', red, ...
    'MarkerEdgeColor', 'k', 'LineWidth', 1.2);

set(ax, 'TickLabelInterpreter', 'latex', 'FontSize', 15, ...
    'LineWidth', 1.2, 'Position', [0.11, 0.12, 0.82, 0.82]);
xlabel(ax, '$x_1$', 'Interpreter', 'latex', 'FontSize', 28);
ylabel(ax, '$x_2$', 'Interpreter', 'latex', 'FontSize', 28);
axis(ax, plot_limits);
axis(ax, 'square');
lgd = legend(ax, [handle_region, handle_neighbors, handle_samples, handle_target], ...
    {'local region', 'selected neighbours', 'evaluated samples', 'target point'}, ...
    'Location', 'southoutside', ...
    'NumColumns', 2, 'Box', 'off', 'Interpreter', 'latex', 'FontSize', 10);
lgd.ItemTokenSize = [42, 18];

exportgraphics(fig, fullfile(script_dir, 'Plot_Local_Region_preview.pdf'), ...
    'ContentType', 'vector', 'BackgroundColor', 'white');
close(fig);
end

function distance = pairwise_distance(points, reference_point)
difference = points - reference_point;
distance = sqrt(sum(difference .^ 2, 2));
end

function value = ackley_objective(x)
centered_x = x - [2.5, 7.5];
value = -20 .* exp(-0.2 .* sqrt(0.5 .* sum(centered_x .^ 2, 2))) ...
        - exp(0.5 .* (cos(2 * pi .* centered_x(:, 1)) + ...
        cos(2 * pi .* centered_x(:, 2)))) + 20 + exp(1);
end

function value = van_der_corput(index, base)
value = 0;
denominator = 1;
while index > 0
    remainder = mod(index, base);
    index = floor(index / base);
    denominator = denominator * base;
    value = value + remainder / denominator;
end
end

function write_data(file_name, values)
writematrix(values, file_name, 'Delimiter', 'tab');
end
