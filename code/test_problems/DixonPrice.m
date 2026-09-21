function y = DixonPrice(x)
d = size(x,2);
y = (x(:,1)-1).^2 + sum((2:d).*(2*x(:,2:d).^2 - x(:,1:d-1)).^2,2);
end
