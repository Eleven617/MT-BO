function y = Michalewicz(x)
d = size(x,2);
y = -sum(sin(x).*sin((1:d).*x.^2/pi).^20,2);
end
