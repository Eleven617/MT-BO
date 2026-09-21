function y = StyblinskiTang(x)
y = 0.5*sum(x.^4 - 16*x.^2 + 5*x,2);
end
