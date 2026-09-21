function y = Infill_FqEI(input_x,model,fmin,q)
% reshape the input
pop_size = size(input_x,1);
new_x = reshape(input_x',size(model.sample_x,2),[])';
lower_bound = model.lower_bound;
upper_bound = model.upper_bound;
x = (new_x - lower_bound)./(upper_bound- lower_bound);
theta = model.theta;
[u,s] = GP_Predict(new_x,model);
EI = (fmin-u).*normcdf((fmin-u)./s)+s.*normpdf((fmin-u)./s);
y = zeros(pop_size,1);
for ii = 1:pop_size
    batch_EI = EI((ii-1)*q+1:ii*q,:);
    temp1 = sum(x((ii-1)*q+1:ii*q,:).^2.*theta,2)*ones(1,q);
    temp2 = x((ii-1)*q+1:ii*q,:).*sqrt(theta);
    batch_Corr = exp(-(temp1 + temp1'-2.*(temp2*temp2'))) + eye(q).*(10+q)*eps;
    y(ii) = sum(batch_EI) - sum((sum(batch_Corr.*min(batch_EI*ones(1,q),ones(q,1)*batch_EI'),2) - batch_EI)/q);
end




