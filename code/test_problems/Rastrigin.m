function f = Rastrigin(x)
d = size(x,2);
f = 10*d + sum(x.^2 - 10*cos(2*pi*x),2);
end
