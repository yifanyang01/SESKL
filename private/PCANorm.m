function XPCANorm = PCANorm(X, num_component)

% X size: num_sample * num_feature

X_norm = bsxfun(@minus, X, mean(X));

Sigma = X_norm' * X_norm / size(X_norm, 1);

[U, S, V] = svd(Sigma);

%% Original implementation (enabled by default)
% Comment out this line before enabling the modified implementation.
XPCANorm = X_norm * U(:, 1:num_component);

%% Modified implementation: deterministic sign convention (disabled)
% To enable:
% 1. Comment out the original projection line above.
% 2. Uncomment all code lines in the following block.
%
% U_selected = U(:, 1:num_component);
%
% % Orient each projection vector so that its largest-magnitude
% % entry is positive. For ties, max selects the first entry.
% [~, imax] = max(abs(U_selected), [], 1);
% ind = sub2ind(size(U_selected), imax, 1:size(U_selected, 2));
% sgn = sign(U_selected(ind));
% sgn(sgn == 0) = 1;
% U_selected = bsxfun(@times, U_selected, sgn);
%
% XPCANorm = X_norm * U_selected;

%% Original optional normalization (disabled)
% XPCANorm = bsxfun(@rdivide, ...
%     bsxfun(@minus, XPCANorm, mean(XPCANorm, 1)), ...
%     std(XPCANorm, 0, 1));
%
% minZ = min(XPCANorm);
% maxZ = max(XPCANorm);
% XPCANorm = bsxfun(@minus, XPCANorm, minZ);
% XPCANorm = bsxfun(@rdivide, XPCANorm, maxZ - minZ);

end