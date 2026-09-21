function y = Levy(x)
d = size(x,2);
w = 1 + (x-1)/4;
y = sin(pi*w(:,1)).^2 + sum((w(:,1:d-1)-1).^2.*(1+10*sin(pi*w(:,1:d-1)+1).^2),2) + (w(:,d)-1).^2.*(1+sin(2*pi*w(:,d)).^2);
end
