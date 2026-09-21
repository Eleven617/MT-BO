function y = Infill_EI(x,model,fmin)
[u,s] = GP_Predict(x,model);
y = (fmin-u).*normcdf((fmin-u)./s)+s.*normpdf((fmin-u)./s);
end



