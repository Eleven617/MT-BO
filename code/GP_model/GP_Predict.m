function [u,s,Corr,Cov] = GP_Predict(test_x,model)
% parameters of Kriging model
theta = model.theta;
mu = model.mu;
sigma2 = model.sigma2;
L = model.L;
sample_x = model.sample_x;
sample_y = model.sample_y;
lower_bound = model.lower_bound;
upper_bound = model.upper_bound;
% normalize data
norm_sample_x = model.normalized_sample_x;
norm_test_x = (test_x - lower_bound)./(upper_bound- lower_bound);
% initialize the prediction and variance
one = ones(size(sample_x,1),1);
% point-wise calculation
temp1 = sum(norm_test_x.^2.*theta,2)*ones(1,size(norm_sample_x,1));
temp2 = sum(norm_sample_x.^2.*theta,2)*ones(1,size(norm_test_x,1));
R = exp(-(temp1 + temp2'-2.*(norm_test_x.*theta)*norm_sample_x'))';
u = mu + R' *(L'\(L\(sample_y - mu)));
mse = sigma2*(1 + (1-one'*(L'\(L\R)))'.^2/(one'*(L'\(L\one))) - sum((L\R).^2,1)');
s = sqrt(max(mse,0));
% the correlation matrix
if nargout > 2
    temp1 = sum(norm_test_x.^2.*theta,2)*ones(1,size(test_x,1));
    temp2 = norm_test_x.*sqrt(theta);
    Corr = exp(-(temp1 + temp1'-2.*(temp2*temp2'))) + eye(size(test_x,1)).*(10+size(test_x,1))*eps;
    Cov = Corr.*(s*s');
end


