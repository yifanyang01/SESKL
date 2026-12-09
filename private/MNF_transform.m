function X_mnf = MNF_transform(Data, num_PC)

[row, col, bands] = size(Data);

X = reshape(Data, row * col, bands);

noise = diff(X);

noise_cov = cov(noise);
signal_cov = cov(X);

[V, D] = eig(signal_cov, noise_cov);

[~, idx] = sort(diag(D), 'descend');
V = V(:, idx);

%% Original implementation (enabled by default)
% Comment out this line before enabling the modified implementation.
X_mnf = X * V(:, 1:num_PC);

%% Modified implementation: deterministic sign convention (disabled)
% To enable:
% 1. Comment out the original projection line above.
% 2. Uncomment all code lines in the following block.
%
% V_selected = V(:, 1:num_PC);
%
% % Orient each projection vector so that its largest-magnitude
% % entry is positive. For ties, max selects the first entry.
% [~, imax] = max(abs(V_selected), [], 1);
% ind = sub2ind(size(V_selected), imax, 1:size(V_selected, 2));
% sgn = sign(V_selected(ind));
% sgn(sgn == 0) = 1;
% V_selected = bsxfun(@times, V_selected, sgn);
%
% X_mnf = X * V_selected;

end