function demo = MTBO_Figure3_Data(num_local_samples)
if nargin < 1
    num_local_samples = 10;
end

num_samples = 160;
q = 4;
surface_grid_size = 50;
global_lower = [0, 0];
global_upper = [10, 10];

sample_index = (0:num_samples - 1)';
sample_x = [((sample_index + 0.5) / num_samples) * 10, ...
            arrayfun(@(index) van_der_corput(index, 2), sample_index + 1) * 10];
sample_y = ackley_objective(sample_x);

target_locations = [7.5, 7.5; 7.5, 2.5; 2.5, 2.5];
target_indices = zeros(q, 1);
target_indices(1) = 53;
for i = 2:q
    distances = pairwise_distance(sample_x, target_locations(i - 1, :));
    [~, sorted_indices] = sort(distances, 'ascend');
    target_indices(i) = sorted_indices(find(~ismember(sorted_indices, ...
        target_indices(1:i - 1)), 1, 'first'));
end

demo.sample_x = sample_x;
demo.sample_y = sample_y;
demo.target_indices = target_indices;
demo.q = q;
demo.num_local_samples = num_local_samples;
demo.surface_grid_size = surface_grid_size;
demo.global_lower = global_lower;
demo.global_upper = global_upper;

for i = 1:q
    target_index = target_indices(i);
    target_x = sample_x(target_index, :);
    target_y = sample_y(target_index);

    distances = pairwise_distance(sample_x, target_x);
    [~, sorted_indices] = sort(distances, 'ascend');
    local_indices = sorted_indices(1:num_local_samples);
    local_x = sample_x(local_indices, :);
    local_y = sample_y(local_indices);
    local_lower = min(local_x, [], 1);
    local_upper = max(local_x, [], 1);

    x1_line = linspace(local_lower(1), local_upper(1), surface_grid_size);
    x2_line = linspace(local_lower(2), local_upper(2), surface_grid_size);
    [x1_grid, x2_grid] = meshgrid(x1_line, x2_line);
    local_query_x = [x1_grid(:), x2_grid(:)];

    [ei, mean_y, std_y, length_scale] = local_expected_improvement( ...
        local_query_x, local_x, local_y, target_y);

    closest_distance = min(pairwise_distance(local_query_x, local_x), [], 2);
    ei(closest_distance <= 1e-10) = 0;

    [query_ei, query_index] = max(ei);

    local_model = struct();
    local_model.target_index = target_index;
    local_model.target_x = target_x;
    local_model.target_y = target_y;
    local_model.indices = local_indices;
    local_model.x = local_x;
    local_model.y = local_y;
    local_model.lower = local_lower;
    local_model.upper = local_upper;
    local_model.x1_grid = x1_grid;
    local_model.x2_grid = x2_grid;
    local_model.ei = reshape(ei, surface_grid_size, surface_grid_size);
    local_model.mean_y = reshape(mean_y, surface_grid_size, surface_grid_size);
    local_model.std_y = reshape(std_y, surface_grid_size, surface_grid_size);
    local_model.local_ei = zeros(num_local_samples, 1);
    local_model.target_ei = 0;
    local_model.query_x = local_query_x(query_index, :);
    local_model.query_ei = query_ei;
    local_model.length_scale = length_scale;
    demo.local(i) = local_model;
end
end

function [ei, mean_y, std_y, length_scale] = local_expected_improvement(query_x, local_x, local_y, target_y, length_scale)
jitter = 1e-8;
mean_train_y = mean(local_y);
std_train_y = std(local_y);
if std_train_y < 1e-12
    std_train_y = 1;
end
normalized_y = (local_y - mean_train_y) ./ std_train_y;

if nargin < 5 || isempty(length_scale)
    length_scale = fit_matern52_length_scale(local_x, normalized_y, jitter);
end
train_kernel = matern52_kernel(local_x, local_x, length_scale) + jitter * eye(size(local_x, 1));
chol_factor = chol(train_kernel, 'lower');
weights = chol_factor' \ (chol_factor \ normalized_y);

cross_kernel = matern52_kernel(query_x, local_x, length_scale);
mean_normalized_y = cross_kernel * weights;
projection = chol_factor \ cross_kernel';
variance_normalized_y = max(1 - sum(projection .* projection, 1)', 0);

mean_y = mean_normalized_y * std_train_y + mean_train_y;
std_y = max(sqrt(variance_normalized_y) * std_train_y, 1e-12);

improvement = target_y - mean_y;
z = improvement ./ std_y;
ei = improvement .* normal_cdf(z) + std_y .* normal_pdf(z);
ei = max(ei, 0);
end

function length_scale = fit_matern52_length_scale(train_x, normalized_y, jitter)
local_span = max(max(train_x, [], 1) - min(train_x, [], 1));
  lower_bound = max(0.05, 0.05 * local_span);
upper_bound = max(0.20, 2.00 * local_span);
if upper_bound <= lower_bound
    upper_bound = 2 * lower_bound;
end

options = optimset('Display', 'off', 'TolX', 1e-4);
length_scale = fminbnd(@negative_log_marginal_likelihood, lower_bound, upper_bound, options);

    function value = negative_log_marginal_likelihood(candidate_length_scale)
        kernel = matern52_kernel(train_x, train_x, candidate_length_scale) + ...
            jitter * eye(size(train_x, 1));
        [chol_factor, status] = chol(kernel, 'lower');
        if status ~= 0
            value = inf;
            return;
        end
        weights = chol_factor' \ (chol_factor \ normalized_y);
        value = 0.5 * (normalized_y' * weights) + sum(log(diag(chol_factor))) + ...
            0.5 * numel(normalized_y) * log(2 * pi);
    end
end

function kernel = matern52_kernel(a, b, length_scale)
scaled_a = a ./ length_scale;
scaled_b = b ./ length_scale;
distance = pairwise_distance(scaled_a, scaled_b);
root_five_distance = sqrt(5) * distance;
kernel = (1 + root_five_distance + root_five_distance .^ 2 / 3) .* exp(-root_five_distance);
end

function distance = pairwise_distance(a, b)
distance = zeros(size(a, 1), size(b, 1));
for row = 1:size(a, 1)
    difference = b - a(row, :);
    distance(row, :) = sqrt(sum(difference .^ 2, 2));
end
end

function value = ackley_objective(x)
centered_x = x - [2.5, 7.5];
value = -20 .* exp(-0.2 .* sqrt(0.5 .* sum(centered_x .^ 2, 2))) ...
        - exp(0.5 .* (cos(2 * pi * centered_x(:, 1)) + cos(2 * pi * centered_x(:, 2)))) ...
        + 20 + exp(1);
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

function value = normal_pdf(x)
value = exp(-0.5 .* x .^ 2) ./ sqrt(2 * pi);
end

function value = normal_cdf(x)
value = 0.5 .* (1 + erf(x ./ sqrt(2)));
end
